import os
import argparse
from collections import OrderedDict

import tenseal
import flwr
import torch
import pandas as pd
from util import HeartDiseaseDataset, HeartDiseasePredictor, RAND_GEN, generate_ckks_context, \
    generate_metric_collection, initialise_global_metrics_dict


def encrypt_weights(flat_tensor: torch.Tensor, context: tenseal.Context) -> list[tenseal.CKKSVector]:
    """
    """
    chunks = [flat_tensor[i:i+SLOT_COUNT] for i in range(0, len(flat_tensor), SLOT_COUNT)]
    encrypted_chunks = [tenseal.ckks_vector(context, chunk) for chunk in chunks]
    return encrypted_chunks


def decrypt_weights(encrypted_chunks: list[tenseal.CKKSVector], weights_flat_shape, 
                    is_clientside_fedavg=False, num_successful_clients=0) -> torch.Tensor:
    """
    """
    if is_clientside_fedavg and num_successful_clients<=0:
        raise ValueError
    
    decrypted_weights = []
    for encrypted_vector in encrypted_chunks:
        decrypted_weights.extend(encrypted_vector.decrypt())
    
    flat_weights = torch.tensor(decrypted_weights).reshape(weights_flat_shape)
    if is_clientside_fedavg:
        flat_weights /= num_successful_clients
    return flat_weights


def update_state_dict_from_flat_weights(state_dict: dict, flat_tensor: torch.Tensor):
    """
    """
    new_state = OrderedDict()
    idx = 0
    for name, weight_tensor in state_dict.items():
        weight_count = weight_tensor.numel()
        new_state[name] = flat_tensor[idx:idx+weight_count].view(weight_tensor.shape)
        idx += weight_count
    return new_state


def ckksvector_to_parameters(vectors: list[tenseal.CKKSVector]) -> flwr.common.Parameters:
    """
    """
    vector_bytes = [vector.serialize() for vector in vectors]
    return flwr.common.Parameters(vector_bytes, 'tenseal.CKKSVector')


def parameters_to_ckksvector(parameters: flwr.common.Parameters, context: tenseal.Context) -> list[tenseal.CKKSVector]:
    """
    """
    return [tenseal.ckks_vector_from(context, vector) for vector in parameters.tensors]


def aggregate_weights_serverside(model_updates: list[list[tenseal.CKKSVector]]) -> list[tenseal.CKKSVector]:
    """
    """
    num_successful_models = len(model_updates)
    num_weights_in_update = len(model_updates[0])
    summed_weights = model_updates[0]
    for i in range(num_weights_in_update):
        for j in range(1, num_successful_models):
            summed_weights[i] = summed_weights[i] + model_updates[j][i]
    
    print('[SERVER] Serverside Fedavg')
    for i in range(num_weights_in_update):
        summed_weights[i] *= 1/num_successful_models

    return summed_weights
    

def aggregate_weights_clientside(model_updates: list[list[tenseal.CKKSVector]]) -> list[tenseal.CKKSVector]:
    """
    """
    num_successful_models = len(model_updates)
    num_weights_in_update = len(model_updates[0])
    summed_weights = model_updates[0]
    for i in range(num_weights_in_update):
        for j in range(1, num_successful_models):
            summed_weights[i] = summed_weights[i] + model_updates[j][i]
    return summed_weights


def _aggregate_metric(metrics, metric_name:str) -> float:
    """
    """
    return sum(n*m[metric_name] for n, m in metrics)/sum(n for n, _ in metrics)


def aggregate_train_metrics(metrics) -> dict[str, float]:
    """
    """
    train_loss = _aggregate_metric(metrics, 'train_loss')
    GLOBAL_METRICS['train_loss'].append(train_loss)
    return {'train_loss': train_loss}


def aggregate_val_metrics(metrics) -> dict[str, float]:
    """
    """
    val_loss = _aggregate_metric(metrics, 'val_loss')
    accuracy = _aggregate_metric(metrics, 'accuracy')
    precision = _aggregate_metric(metrics, 'precision')
    recall = _aggregate_metric(metrics, 'recall')
    f1 = _aggregate_metric(metrics, 'f1')
    auc = _aggregate_metric(metrics, 'auc')

    GLOBAL_METRICS['val_loss'].append(val_loss)
    GLOBAL_METRICS['accuracy'].append(accuracy)
    GLOBAL_METRICS['precision'].append(precision)
    GLOBAL_METRICS['recall'].append(recall)
    GLOBAL_METRICS['f1'].append(f1)
    GLOBAL_METRICS['auc'].append(auc)

    return {'val_loss': val_loss, 'accuracy': accuracy,
            'precision': precision, 'recall': recall, 'f1': f1, 'auc': auc}


def _get_flat_tensor_weights(model: HeartDiseasePredictor):
    """
    """
    return torch.cat([weight.cpu().flatten() for _, weight in model.state_dict().items()])


class FlowerClient(flwr.client.Client):
    def __init__(self, client_id, train_loader, val_loader, clientside_fedavg):
        self.client_id = client_id
        self.num_clients = NUM_CLIENTS
        self.model = HeartDiseasePredictor()
        self.model.load_state_dict(torch.load(INIT_PARAMS_PATH))
        self.flat_weights_shape = _get_flat_tensor_weights(self.model).shape
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.val_metrics = generate_metric_collection()
        self.loss_fn = torch.nn.CrossEntropyLoss()
        self.optim = torch.optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        self.ckks_context = tenseal.context_from(CLIENT_CONTEXT)
        self.is_clientside_fedavg = clientside_fedavg

    def get_parameters(self, ins):
        weights = _get_flat_tensor_weights(self.model)
        encrypted_weights = encrypt_weights(weights, self.ckks_context)
        return flwr.common.GetParametersRes(
            status=flwr.common.Status(code=flwr.common.Code.OK, message='Success'),
            parameters=ckksvector_to_parameters(encrypted_weights)
        )

    def decrypt_set_weights(self, encrypted_weights, is_clientside_fedavg, num_successful_clients):
        flat_weights = decrypt_weights(encrypted_weights, self.flat_weights_shape, is_clientside_fedavg, num_successful_clients)
        state_dict = update_state_dict_from_flat_weights(self.model.state_dict(), flat_weights)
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
        epoch_val_metrics = {k: v.item() for k, v in self.val_metrics.compute().items()}
        epoch_val_metrics['val_loss'] = avg_val_loss
        return avg_val_loss, epoch_val_metrics

    def fit(self, ins):
        encrypted_weights = parameters_to_ckksvector(ins.parameters, self.ckks_context)
        self.decrypt_set_weights(encrypted_weights, self.is_clientside_fedavg, self.num_clients)
        loss = self.train()
        updated_weights = _get_flat_tensor_weights(self.model)
        encrypted_weights = encrypt_weights(updated_weights, self.ckks_context)

        return flwr.common.FitRes(
            status=flwr.common.Status(code=flwr.common.Code.OK, message='Success'),
            parameters=ckksvector_to_parameters(encrypted_weights),
            num_examples=len(self.train_loader),
            metrics={'train_loss': loss}
        )

    def evaluate(self, ins):
        encrypted_weights = parameters_to_ckksvector(ins.parameters, self.ckks_context)
        self.decrypt_set_weights(encrypted_weights, self.is_clientside_fedavg, self.num_clients)

        loss, metrics = self.val()
        return flwr.common.EvaluateRes(
            status=flwr.common.Status(code=flwr.common.Code.OK, message='Success'),
            loss=loss,
            num_examples=len(self.train_loader),
            metrics=metrics
        )


class EncryptedServerSideFedAvg(flwr.server.strategy.FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ckks_context = tenseal.context_from(SERVER_CONTEXT)
        self.state_dict = HeartDiseasePredictor().state_dict()
        self.model_shape = torch.cat([param.flatten() for _, param in self.state_dict.items()]).shape

    def aggregate_fit(self, server_round, results, failures):
        model_updates = [parameters_to_ckksvector(fit_res.parameters, self.ckks_context) for _, fit_res in results]
        aggregated_weights = aggregate_weights_serverside(model_updates)

        metrics = self.fit_metrics_aggregation_fn([(fit_res.num_examples, fit_res.metrics) for _, fit_res in results])

        return ckksvector_to_parameters(aggregated_weights), metrics
    

class EncryptedClientSideFedAvg(flwr.server.strategy.FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ckks_context = tenseal.context_from(SERVER_CONTEXT)
        self.state_dict = HeartDiseasePredictor().state_dict()
        self.model_shape = torch.cat([param.flatten() for _, param in self.state_dict.items()]).shape

    def aggregate_fit(self, server_round, results, failures):
        model_updates = [parameters_to_ckksvector(fit_res.parameters, self.ckks_context) for _, fit_res in results]
        summed_weigths = aggregate_weights_clientside(model_updates)

        metrics = self.fit_metrics_aggregation_fn([(fit_res.num_examples, fit_res.metrics) for _, fit_res in results])

        return ckksvector_to_parameters(summed_weigths), metrics


def severside_fedavg_client_fn(context):
    client_id = int(context.node_config['partition-id'])
    train_loaders, val_loaders = load_datasets(
        train_path, val_path, NUM_CLIENTS, BATCH_SIZE)
    return FlowerClient(
        client_id,
        train_loaders[client_id],
        val_loaders[client_id],
        clientside_fedavg = False)


def clientside_fedavg_client_fn(context):
    client_id = int(context.node_config['partition-id'])
    train_loaders, val_loaders = load_datasets(
        train_path, val_path, NUM_CLIENTS, BATCH_SIZE)
    return FlowerClient(
        client_id,
        train_loaders[client_id],
        val_loaders[client_id],
        clientside_fedavg = True)


def serverside_fedavg_server_fn(context):
    config = flwr.server.ServerConfig(num_rounds=NUM_ROUNDS)
    strategy = EncryptedServerSideFedAvg(
        fraction_fit=1.,
        fraction_evaluate=1.,
        fit_metrics_aggregation_fn=aggregate_train_metrics,
        evaluate_metrics_aggregation_fn=aggregate_val_metrics,
    )
    return flwr.server.ServerAppComponents(strategy=strategy, config=config)


def clientside_fedavg_server_fn(context):
    config = flwr.server.ServerConfig(num_rounds=NUM_ROUNDS)
    strategy = EncryptedClientSideFedAvg(
        fraction_fit=1.,
        fraction_evaluate=1.,
        fit_metrics_aggregation_fn=aggregate_train_metrics,
        evaluate_metrics_aggregation_fn=aggregate_val_metrics,
    )
    return flwr.server.ServerAppComponents(strategy=strategy, config=config)


def load_datasets(train_path, val_path, num_clients, batch_size):

    train_dataset = HeartDiseaseDataset(train_path)
    train_idx = torch.randperm(generator=RAND_GEN, n=len(train_dataset)).tolist()
    client_trainsets = [torch.utils.data.Subset(
        train_dataset,
        train_idx[client_id*len(train_dataset)//num_clients:(client_id+1)*len(train_dataset)//num_clients])
        for client_id in range(num_clients)]
    client_train_loaders = [
        torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True) for trainset in client_trainsets]

    val_dataset = HeartDiseaseDataset(val_path)
    val_idx = torch.randperm(generator=RAND_GEN, n=len(val_dataset)).tolist()
    client_valsets = [torch.utils.data.Subset(
        val_dataset,
        val_idx[client_id*len(val_dataset)//num_clients:(client_id+1)*len(val_dataset)//num_clients])
        for client_id in range(num_clients)]
    client_val_loaders = [torch.utils.data.DataLoader(valset, batch_size=batch_size, shuffle=False) for valset in client_valsets]

    return client_train_loaders, client_val_loaders


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-n', '--num-runs', required=False, type=int)
    parser.add_argument('-r', '--num-rounds', required=False, type=int)
    parser.add_argument('-P', '--prefix', required=False, type=str)
    parser.add_argument('-N', '--polymod', required=False, type=int)
    parser.add_argument('-S', '--scale', required=False, type=int)
    parser.add_argument('-s', '--scale-bits-delta', required=False, type=int)
    parser.add_argument('-q', '--coeff-mod-bits', required=False, type=int)
    parser.add_argument('-C', '--client-side-avg', action='store_true')
    args = parser.parse_args()

    NUM_ROUNDS = args.num_rounds if args.num_rounds else 30
    NUM_RUNS = args.num_runs if args.num_runs else 5
    prefix = args.prefix if args.prefix else "hefl"
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    INIT_PARAMS_PATH = 'model_weights/initial_params.pth'
    train_path = 'datasets/balanced_heart_data_train.csv'
    val_path = 'datasets/balanced_heart_data_val.csv'
    metrics_dir = 'metrics_train'
    params_dir = 'models'
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(params_dir, exist_ok=True)

    POLY_MODULUS_DEGREE = args.polymod if args.polymod else 8192
    SLOT_COUNT = POLY_MODULUS_DEGREE//2
    scale_degree = args.scale if args.scale else 40
    scale_bits_delta = args.scale_bits_delta if args.scale_bits_delta else 0
    q = args.coeff_mod_bits if args.coeff_mod_bits else 48
    GLOBAL_SCALE = 2**scale_degree
    CLIENT_SIDE_AVG = args.client_side_avg
    COEFF_MOD_BIT_SIZES = [q, q] if CLIENT_SIDE_AVG else [
        q, scale_degree+scale_bits_delta, q]
    print(f'N={POLY_MODULUS_DEGREE}, Q={COEFF_MOD_BIT_SIZES}, Sigma=2^{scale_degree}')
    CKKS_CONTEXT = generate_ckks_context(POLY_MODULUS_DEGREE, COEFF_MOD_BIT_SIZES, GLOBAL_SCALE)
    CLIENT_CONTEXT = CKKS_CONTEXT.serialize(save_secret_key=True)
    SERVER_CONTEXT = CKKS_CONTEXT.serialize(save_secret_key=False)

    for NUM_CLIENTS in (2, 5, 10):
        GLOBAL_METRICS = initialise_global_metrics_dict(NUM_ROUNDS, NUM_RUNS)
        for run_num in range(NUM_RUNS):

            if CLIENT_SIDE_AVG:
                client_app = flwr.client.ClientApp(client_fn=clientside_fedavg_client_fn)
                server_app = flwr.server.ServerApp(server_fn=clientside_fedavg_server_fn)
                print("Client Side FedAvg")
            else:
                client_app = flwr.client.ClientApp(client_fn=severside_fedavg_client_fn)
                server_app = flwr.server.ServerApp(server_fn=serverside_fedavg_server_fn)
                print("Server Side FedAvg")
           
            history = flwr.simulation.run_simulation(
                server_app=server_app,
                client_app=client_app,
                num_supernodes=NUM_CLIENTS,
                backend_config={"client_resources": {"num_cpus": 1.0}},
            )

        pd.DataFrame(GLOBAL_METRICS).to_csv(f"{metrics_dir}/{prefix}_train_{NUM_CLIENTS:02d}.csv", index=False)
