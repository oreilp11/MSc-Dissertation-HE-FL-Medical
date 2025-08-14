import torch
import torchmetrics
import flwr
from collections import OrderedDict
from util import HeartDiseaseDataset, HeartDiseasePredictor, RAND_GEN
import os
import pandas as pd
import numpy as np
import argparse
import tenseal


def create_ckks_context(poly_mod_degree, global_scale, coeff_mod_sizes):
    context = tenseal.context(
        tenseal.SCHEME_TYPE.CKKS,
        poly_modulus_degree=poly_mod_degree,
        coeff_mod_bit_sizes=coeff_mod_sizes
    )
    context.global_scale = global_scale
    context.generate_galois_keys()
    return context

def encrypt_parameters(flat_tensor, context):
    chunks = [flat_tensor[i:i+SLOT_COUNT] for i in range(0, len(flat_tensor), SLOT_COUNT)]
    encrypted_chunks = [tenseal.ckks_vector(context, chunk) for chunk in chunks]
    return encrypted_chunks

def decrypt_chunks(encrypted_chunks, shape):
    decrypted = []
    for enc_chunk in encrypted_chunks:
        decrypted.extend(enc_chunk.decrypt())
    return torch.tensor(decrypted).reshape(shape)

def state_dict_from_flat_tensor(state_dict, flat_tensor):
    new_state = OrderedDict()
    idx = 0
    for name, param in state_dict.items():
        numel = param.numel()
        new_state[name] = flat_tensor[idx:idx+numel].view(param.shape)
        new_state[name] *= 1/NUM_CLIENTS if CLIENT_SIDE_AVG else 1
        idx += numel
    return new_state

def ckksvector_to_parameters(vectors):
    vector_bytes = [vector.serialize() for vector in vectors]
    return flwr.common.Parameters(vector_bytes, 'tenseal.CKKSVector')

def parameters_to_ckksvector(parameters, context): 
    return [tenseal.ckks_vector_from(context, vector) for vector in parameters.tensors]

def aggregate_encrypted_params(paramlist):
    n = len(paramlist)
    m = len(paramlist[0])
    start = paramlist[0]
    for i in range(m):
        for j in range(1, n):
            start[i] = start[i] + paramlist[j][i]
    if CLIENT_SIDE_AVG:
        return start
    else:
        return [1/n*start[i] for i in range(m)]


def create_eval_metrics():
    return torchmetrics.MetricCollection({
        'accuracy': torchmetrics.Accuracy(task='binary'),
        'precision': torchmetrics.Precision(task='binary'),
        'recall': torchmetrics.Recall(task='binary'),
        'f1': torchmetrics.F1Score(task='binary'),
        'auc': torchmetrics.AUROC(task='binary')
    })

def train_agg(metrics):
    train_loss = sum(n*m['train_loss'] for n, m in metrics)/sum(n for n,_ in metrics)
    GLOBAL_METRICS['train_loss'].append(train_loss)
    return {'train_loss': train_loss}

def val_agg(metrics):
    val_loss = sum(n*m['val_loss'] for n, m in metrics)/sum(n for n,_ in metrics)
    accuracy = sum(n*m['accuracy'] for n, m in metrics)/sum(n for n,_ in metrics)
    precision = sum(n*m['precision'] for n, m in metrics)/sum(n for n,_ in metrics)
    recall = sum(n*m['recall'] for n, m in metrics)/sum(n for n,_ in metrics)
    f1 = sum(n*m['f1'] for n, m in metrics)/sum(n for n,_ in metrics)
    auc = sum(n*m['auc'] for n, m in metrics)/sum(n for n,_ in metrics)
    
    GLOBAL_METRICS['val_loss'].append(val_loss)
    GLOBAL_METRICS['accuracy'].append(accuracy)
    GLOBAL_METRICS['precision'].append(precision)
    GLOBAL_METRICS['recall'].append(recall)
    GLOBAL_METRICS['f1'].append(f1)
    GLOBAL_METRICS['auc'].append(auc)
    
    return {'val_loss': val_loss, 'accuracy': accuracy,
        'precision': precision, 'recall': recall, 'f1': f1, 'auc': auc}

def _get_params(model):
    return [param.cpu().numpy() for _, param in model.state_dict().items()]

def _get_flat_params(model):
    return torch.cat([param.cpu().flatten() for _, param in model.state_dict().items()])

def get_init_params():
    model = HeartDiseasePredictor()
    params = _get_params(model)
    return flwr.common.ndarrays_to_parameters(params)


class FlowerClient(flwr.client.Client):
    def __init__(self, client_id, train_loader, val_loader):
        self.client_id = client_id
        self.model = HeartDiseasePredictor()
        self.model.load_state_dict(torch.load(INIT_PARAMS_PATH))
        self.model_shape = _get_flat_params(self.model).shape
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.val_metrics = create_eval_metrics()
        self.loss_fn = torch.nn.CrossEntropyLoss()
        self.optim = torch.optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        self.ckks_context = tenseal.context_from(CKKS_CONTEXT)

    def get_parameters(self, ins):
        parameters = _get_flat_params(self.model)
        encrypted_params = encrypt_parameters(parameters, self.ckks_context)
        return flwr.common.GetParametersRes(
            status=flwr.common.Status(code=flwr.common.Code.OK, message='Success'),
            parameters=ckksvector_to_parameters(encrypted_params)
        )

    def decrypt_set_parameters(self, encrypted_parameters):
        state_dict = state_dict_from_flat_tensor(self.model.state_dict(), decrypt_chunks(encrypted_parameters, self.model_shape))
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
        epoch_val_metrics['val_loss'] = avg_val_loss
        return avg_val_loss, epoch_val_metrics


    def fit(self, ins):
        encrypted_parameters = parameters_to_ckksvector(ins.parameters, self.ckks_context)
        self.decrypt_set_parameters(encrypted_parameters)
        loss = self.train()
        updated_params = _get_flat_params(self.model)
        encrypted_parameters = encrypt_parameters(updated_params, self.ckks_context)

        return flwr.common.FitRes(
            status=flwr.common.Status(code=flwr.common.Code.OK, message='Success'),
            parameters=ckksvector_to_parameters(encrypted_parameters),
            num_examples=len(self.train_loader),
            metrics={'train_loss': loss}
        )    

    def evaluate(self, ins):
        parameters = parameters_to_ckksvector(ins.parameters, self.ckks_context)
        self.decrypt_set_parameters(parameters)

        loss, metrics = self.val()
        return flwr.common.EvaluateRes(
            status=flwr.common.Status(code=flwr.common.Code.OK, message='Success'),
            loss=loss,
            num_examples=len(self.train_loader),
            metrics=metrics
        )

class EncryptedFedAvg(flwr.server.strategy.FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ckks_context = tenseal.context_from(CKKS_CONTEXT)
        self.state_dict = HeartDiseasePredictor().state_dict()
        self.model_shape = torch.cat([param.flatten() for _, param in self.state_dict.items()]).shape

    def aggregate_fit(self, server_round, results, failures):
        weights_results = [parameters_to_ckksvector(fit_res.parameters, self.ckks_context) for _, fit_res in results]
        parameters_aggregated = aggregate_encrypted_params(weights_results)

        if server_round==NUM_ROUNDS:
            encrypted_params = [param for param in parameters_aggregated] 
            updated_state_dict = state_dict_from_flat_tensor(self.state_dict, decrypt_chunks(encrypted_params, self.model_shape))
            torch.save(updated_state_dict, f"{params_dir}/{prefix}_{NUM_CLIENTS}_run_{run_num+1}.pth")

        metrics = self.fit_metrics_aggregation_fn([(fit_res.num_examples, fit_res.metrics) for _, fit_res in results])

        return ckksvector_to_parameters(parameters_aggregated), metrics
    

def client_fn(context):
    client_id = int(context.node_config['partition-id'])
    client_train_loaders, client_val_loaders = load_datasets(train_path, val_path)
    return FlowerClient(client_id, 
        client_train_loaders[client_id], 
        client_val_loaders[client_id]).to_client()

def server_fn(context):
    config = flwr.server.ServerConfig(num_rounds=NUM_ROUNDS)
    strategy = EncryptedFedAvg(
        fraction_fit=1.,
        fraction_evaluate=1.,
        fit_metrics_aggregation_fn=train_agg,
        evaluate_metrics_aggregation_fn=val_agg,
    )
    return flwr.server.ServerAppComponents(strategy=strategy, config=config)


def load_datasets(train_path, val_path):

    train_dataset = HeartDiseaseDataset(train_path)
    train_idx = torch.randperm(generator=RAND_GEN, n=len(train_dataset)).tolist()
    client_trainsets = [torch.utils.data.Subset(
        train_dataset, 
        train_idx[client_id*len(train_dataset)//NUM_CLIENTS:(client_id+1)*len(train_dataset)//NUM_CLIENTS]) 
        for client_id in range(NUM_CLIENTS)]
    client_train_loaders = [
        torch.utils.data.DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True) for trainset in client_trainsets]

    val_dataset = HeartDiseaseDataset(val_path)
    val_idx = torch.randperm(generator=RAND_GEN, n=len(val_dataset)).tolist()
    client_valsets = [torch.utils.data.Subset(
        val_dataset, 
        val_idx[client_id*len(val_dataset)//NUM_CLIENTS:(client_id+1)*len(val_dataset)//NUM_CLIENTS]) 
        for client_id in range(NUM_CLIENTS)]
    client_val_loaders = [
        torch.utils.data.DataLoader(valset, batch_size=BATCH_SIZE, shuffle=False) for valset in client_valsets]

    return client_train_loaders, client_val_loaders

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-n', '--num_runs', required=False, type=int)
    parser.add_argument('-c', '--num_clients', required=False, type=int)
    parser.add_argument('-r', '--num_rounds', required=False, type=int)
    parser.add_argument('-P', '--prefix', required=False, type=str)
    parser.add_argument('-N', '--polymod', required=False, type=int)
    parser.add_argument('-S', '--scale', required=False, type=int)
    parser.add_argument('-C', '--client_side_avg', required=False, action='store_true')
    args = parser.parse_args()

    NUM_ROUNDS = args.num_rounds if args.num_rounds else 30
    NUM_RUNS = args.num_runs if args.num_runs else 5
    prefix = args.prefix if args.prefix else "hefl"
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    INIT_PARAMS_PATH = 'models/initial_params.pth'
    train_path = 'datasets/balanced_heart_data_train.csv'
    val_path = 'datasets/balanced_heart_data_val.csv'
    metrics_dir = 'metrics_train'
    params_dir = 'models'
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(params_dir, exist_ok=True)

    POLY_MODULUS_DEGREE = args.polymod if args.polymod else 8192
    SLOT_COUNT = POLY_MODULUS_DEGREE//2
    scale_degree = args.scale if args.scale else 40
    GLOBAL_SCALE = 2**scale_degree
    CLIENT_SIDE_AVG = args.client_side_avg
    COEFF_MOD_BIT_SIZES = [50, 50] if CLIENT_SIDE_AVG else [50, scale_degree+1, 50]
    print(f'N={POLY_MODULUS_DEGREE}, Q={COEFF_MOD_BIT_SIZES}, Sigma=2^{scale_degree}')
    CKKS_CONTEXT = create_ckks_context(POLY_MODULUS_DEGREE, GLOBAL_SCALE, COEFF_MOD_BIT_SIZES).serialize(save_secret_key=True)    
    
    for NUM_CLIENTS in (2, 5, 10):
        GLOBAL_METRICS = {
            'run':np.array([[i+1]*NUM_ROUNDS for i in range(NUM_RUNS)]).flatten().tolist(),
            'round':np.array([[i+1 for i in range(NUM_ROUNDS)]*NUM_RUNS]).flatten().tolist(),
            'train_loss':[],
            'val_loss':[],
            'accuracy':[],
            'precision':[],
            'recall':[],
            'f1':[],
            'auc':[]}
        for run_num in range(NUM_RUNS):

            client_app = flwr.client.ClientApp(client_fn=client_fn)
            server_app = flwr.server.ServerApp(server_fn=server_fn)
            history = flwr.simulation.run_simulation(
                server_app=server_app,
                client_app=client_app,
                num_supernodes=NUM_CLIENTS,
                backend_config={"client_resources": {"num_cpus": 1.0}},
            )

        pd.DataFrame(GLOBAL_METRICS).to_csv(f"{metrics_dir}/{prefix}_train_{NUM_CLIENTS}.csv", index=False)