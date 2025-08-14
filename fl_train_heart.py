import torch
import torchmetrics
import flwr
from collections import OrderedDict
from util import HeartDiseaseDataset, HeartDiseasePredictor, RAND_GEN
import os
import csv
import argparse


def create_eval_metrics():
    return torchmetrics.MetricCollection({
        'accuracy': torchmetrics.Accuracy(task='binary'),
        'precision': torchmetrics.Precision(task='binary'),
        'recall': torchmetrics.Recall(task='binary'),
        'f1': torchmetrics.F1Score(task='binary'),
        'auc': torchmetrics.AUROC(task='binary')
    })

def train_agg(metrics):
    return {'train_loss': sum(n*m['train_loss'] for n, m in metrics)/sum(n for n,_ in metrics)}

def val_agg(metrics):
    return {
        'accuracy': sum(n*m['accuracy'] for n, m in metrics)/sum(n for n,_ in metrics),
        'precision': sum(n*m['precision'] for n, m in metrics)/sum(n for n,_ in metrics),
        'recall': sum(n*m['recall'] for n, m in metrics)/sum(n for n,_ in metrics),
        'f1': sum(n*m['f1'] for n, m in metrics)/sum(n for n,_ in metrics),
        'auc': sum(n*m['auc'] for n, m in metrics)/sum(n for n,_ in metrics),
        }

def _get_params(model):
    return [param.cpu().numpy() for _, param in model.state_dict().items()]

def get_init_params():
    model = HeartDiseasePredictor()
    params = _get_params(model)
    return flwr.common.ndarrays_to_parameters(params)


class FlowerClient(flwr.client.Client):
    def __init__(self, client_id, train_loader, val_loader):
        self.client_id = client_id
        self.model = HeartDiseasePredictor()
        self.model.load_state_dict(torch.load(INIT_PARAMS_PATH))
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.val_metrics = create_eval_metrics()
        self.loss_fn = torch.nn.CrossEntropyLoss()
        self.optim = torch.optim.Adam(self.model.parameters(), lr=LEARNING_RATE)


    def get_parameters(self, ins):
        parameters = _get_params(self.model)
        return flwr.common.GetParametersRes(
            status=flwr.common.Status(code=flwr.common.Code.OK, message='Success'),
            parameters=flwr.common.ndarrays_to_parameters(parameters)
        )

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k,v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)


    def train(self):
        self.model.train()
        running_loss = 0.0
        for inputs, targets in self.train_loader:
            self.optim.zero_grad()
            outputs = self.model(inputs)
            loss = self.loss_fn(outputs, targets)
            loss.backward()
            self.optim.step()
            running_loss += loss.item()
        avg_train_loss = running_loss / (len(self.train_loader.dataset))
        return avg_train_loss
    
    
    def val(self):
        self.model.eval()
        running_loss = 0.0
        self.val_metrics.reset()
        for inputs, targets in self.val_loader:
            outputs = self.model(inputs)
            running_loss += self.loss_fn(outputs, targets).item()
            self.val_metrics.update(outputs, targets)
        avg_val_loss = running_loss / len(self.val_loader.dataset)
        epoch_val_metrics = {k:v.item() for k,v in self.val_metrics.compute().items()}
        return avg_val_loss, epoch_val_metrics


    def fit(self, ins):
        parameters = flwr.common.parameters_to_ndarrays(ins.parameters)
        self.set_parameters(parameters)

        loss = self.train()
        updated_params = _get_params(self.model)

        return flwr.common.FitRes(
            status=flwr.common.Status(code=flwr.common.Code.OK, message='Success'),
            parameters=flwr.common.ndarrays_to_parameters(updated_params),
            num_examples=len(self.train_loader),
            metrics={'train_loss': loss}
        )    

    def evaluate(self, ins):
        parameters = flwr.common.parameters_to_ndarrays(ins.parameters)
        self.set_parameters(parameters)

        loss, metrics = self.val()
        return flwr.common.EvaluateRes(
            status=flwr.common.Status(code=flwr.common.Code.OK, message='Success'),
            loss=loss,
            num_examples=len(self.train_loader),
            metrics=metrics
        )
    

def client_fn(context):
    client_id = int(context.node_config['partition-id'])
    client_train_loaders, client_val_loaders = load_datasets(train_path, val_path)
    return FlowerClient(client_id, 
        client_train_loaders[client_id], 
        client_val_loaders[client_id]).to_client()


def server_fn(context):
    config = flwr.server.ServerConfig(num_rounds=NUM_ROUNDS)
    strategy = flwr.server.strategy.FedAvg(
        fraction_fit=1.,
        fraction_evaluate=1.,
        fit_metrics_aggregation_fn=train_agg,
        evaluate_metrics_aggregation_fn=val_agg,
    )
    return flwr.server.ServerAppComponents(strategy=strategy, config=config)

def eval_central(server_round, parameters, config):
    if server_round == NUM_ROUNDS:
        model = HeartDiseasePredictor()
        params_dict = zip(model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k,v in params_dict})
        model.load_state_dict(state_dict, strict=True)
        torch.save(model.state_dict(), f"{params_dir}/fl_heart_{num_clients}_run_{run_num+1}.pth")
    return 0, {}

def load_datasets(train_path, val_path):

    train_dataset = HeartDiseaseDataset(train_path)
    train_idx = torch.randperm(generator=RAND_GEN, n=len(train_dataset)).tolist()
    client_trainsets = [torch.utils.data.Subset(
        train_dataset, 
        train_idx[client_id*len(train_dataset)//num_clients:(client_id+1)*len(train_dataset)//num_clients]) 
        for client_id in range(num_clients)]
    client_train_loaders = [
        torch.utils.data.DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True) for trainset in client_trainsets]

    val_dataset = HeartDiseaseDataset(val_path)
    val_idx = torch.randperm(generator=RAND_GEN, n=len(val_dataset)).tolist()
    client_valsets = [torch.utils.data.Subset(
        val_dataset, 
        val_idx[client_id*len(val_dataset)//num_clients:(client_id+1)*len(val_dataset)//num_clients]) 
        for client_id in range(num_clients)]
    client_val_loaders = [
        torch.utils.data.DataLoader(valset, batch_size=BATCH_SIZE, shuffle=False) for valset in client_valsets]

    return client_train_loaders, client_val_loaders

def save_history_to_csv(history, run_num, output_path):
    metrics = {
        'run':[(0,run_num+1) for _ in range(NUM_ROUNDS)],
        'round':[(0,round+1) for round in range(NUM_ROUNDS)],
        }
    metrics.update(history.metrics_distributed_fit)
    metrics['val_loss'] = history.losses_distributed
    metrics.update(history.metrics_distributed)
    metrics = {k:[m[1] for m in v] for k,v in metrics.items()}
    if run_num==0:
        with open(output_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(metrics.keys())
            for round in range(NUM_ROUNDS):
                row = [v[round] for v in metrics.values()]
                writer.writerow(row)
    else:
        with open(output_path, 'a', newline='') as f:
            writer = csv.writer(f)
            for round in range(NUM_ROUNDS):
                row = [v[round] for v in metrics.values()]
                writer.writerow(row)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-n', '--num_runs', required=False, type=int)
    #parser.add_argument('-c', '--num_clients', required=False, type=int)
    parser.add_argument('-r', '--num_rounds', required=False, type=int)
    args = parser.parse_args()

    NUM_ROUNDS = args.num_rounds if args.num_rounds else 30
    NUM_RUNS = args.num_runs if args.num_runs else 5
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    INIT_PARAMS_PATH = 'models/initial_heart_params.pth'
    train_path = 'datasets/balanced_heart_data_train.csv'
    val_path = 'datasets/balanced_heart_data_val.csv'
    metrics_dir = 'metrics'
    params_dir = 'models'
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(params_dir, exist_ok=True)

    for num_clients in (2, 5, 10):
        for run_num in range(NUM_RUNS):
            history = flwr.simulation.start_simulation(
                client_fn=client_fn,
                num_clients=num_clients,
                config = flwr.server.ServerConfig(num_rounds=NUM_ROUNDS),
                strategy = flwr.server.strategy.FedAvg(
                    fraction_fit=1.,
                    fraction_evaluate=1.,
                    fit_metrics_aggregation_fn=train_agg,
                    evaluate_metrics_aggregation_fn=val_agg,
                    evaluate_fn=eval_central,
                ),
                client_resources = {'num_cpus': 1.,}
            )
            save_history_to_csv(history, run_num, f"{metrics_dir}/fl_train_heart_{num_clients}.csv")