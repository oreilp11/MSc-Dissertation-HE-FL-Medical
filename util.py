import pandas as pd
import numpy as np
import torch
import tenseal
from flwr.common import ndarray_to_bytes
import warnings
warnings.filterwarnings("ignore")
import time


RAND_STATE = 2025
RAND_GEN = torch.manual_seed(RAND_STATE)


def balance_dataset(dataset_path, output_name, split=(0.7, 0.2, 0.1)):
    df = pd.read_csv(dataset_path)
    heart_disease = df[df['HeartDiseaseorAttack'] == 1]
    no_heart_disease = df[df['HeartDiseaseorAttack'] == 0]
    sampled_no_heart = no_heart_disease.sample(n=23907, random_state=RAND_STATE)
    combined = pd.concat([heart_disease, sampled_no_heart])
    shuffled = combined.sample(frac=1, random_state=RAND_STATE)

    train_len = int(len(shuffled)*split[0])
    val_len = int(len(shuffled)*split[1])
    train_set = shuffled.iloc[:train_len]
    val_set = shuffled.iloc[train_len:train_len+val_len]
    test_set = shuffled.iloc[train_len+val_len:]

    train_set.to_csv(f"{output_name}_train.csv", index=False)
    val_set.to_csv(f"{output_name}_val.csv", index=False)
    test_set.to_csv(f"{output_name}_test.csv", index=False)


class HeartDiseaseDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)
        self.features = torch.tensor(df.drop('HeartDiseaseorAttack', axis=1).values.astype(np.float32))
        self.labels = torch.tensor(df['HeartDiseaseorAttack'].values.astype(np.float32))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]
    

class HeartDiseasePredictor(torch.nn.Module):
    def __init__(self, input_size=21, dropout=0.2):
        super().__init__()
        self.fc1 = torch.nn.Linear(input_size, 128)
        self.bn1 = torch.nn.BatchNorm1d(128)
        self.fc2 = torch.nn.Linear(128, 64)
        self.bn2 = torch.nn.BatchNorm1d(64)
        self.fc3 = torch.nn.Linear(64, 64)
        self.bn3 = torch.nn.BatchNorm1d(64)
        self.out = torch.nn.Linear(64, 1)
        self.dropout = torch.nn.Dropout(dropout)
        self.relu = torch.nn.ReLU()
            
    def forward(self, x):
        x = self.dropout(self.relu(self.bn1(self.fc1(x))))
        x = self.dropout(self.relu(self.bn2(self.fc2(x))))
        x = self.dropout(self.relu(self.bn3(self.fc3(x))))
        x = torch.sigmoid(self.out(x))
        return x.squeeze()
    
def set_initial_parameters(output_path):
    model = HeartDiseasePredictor()
    torch.save(model.state_dict(), output_path)


def calculate_size(model, poly_mod, coefs_mod_bit_sizes, global_scale):
    context = tenseal.context(
        tenseal.SCHEME_TYPE.CKKS,
        poly_modulus_degree=poly_mod,
        coeff_mod_bit_sizes=coefs_mod_bit_sizes
    )
    context.global_scale = global_scale
    context.generate_galois_keys()
    flat_params = torch.cat([param.cpu().flatten() for _, param in model.state_dict().items()])
    chunks = [flat_params[i:i+poly_mod//2] for i in range(0, len(flat_params), poly_mod//2)]
    encrypted_chunks = [tenseal.ckks_vector(context, chunk) for chunk in chunks]
    num_chunks = len(encrypted_chunks)
    size_unencrypted = sum(len(ndarray_to_bytes(params.numpy())) for params in model.state_dict().values())
    size_encrypted = sum(len(chunk.serialize()) for chunk in encrypted_chunks)
    return num_chunks, size_unencrypted, size_encrypted


def time_cpu(poly_mod, coefs_mod, scale):
    context = tenseal.context(
        tenseal.SCHEME_TYPE.CKKS,
        poly_modulus_degree=poly_mod,
        coeff_mod_bit_sizes=coefs_mod
    )
    context.global_scale = scale
    context.generate_galois_keys()
    vec = np.ones(poly_mod//2)
    start = time.perf_counter_ns()
    encrypted_vec = tenseal.ckks_vector(context, vec)
    encrypt_time = time.perf_counter_ns() - start
    start = time.perf_counter_ns()
    decrypted_vec = encrypted_vec.decrypt()
    decrypt_time = time.perf_counter_ns() - start
    return encrypt_time/(1000**2), decrypt_time/(1000**2) 


if __name__ == '__main__':
    model = HeartDiseasePredictor()
    num_params = 15_809
    SPACER = "="*80
    print(SPACER)
    print(f"Total Number of parameters: {num_params}")
    print(f"CPU: 11th Gen Intel Core i7-1165G7 @ 2.80GHz")
    print(SPACER)
    print("Encrypted FL (n=4096): qs=[32,32,32], scale=2^31")
    n_cipher = int(np.ceil(num_params/2048))
    print(f'Number of ciphertexts required: {n_cipher}')
    n, u, e = calculate_size(model, 4096, [32, 32, 32], 2**31)
    encrypt, decrypt = time_cpu(4096, [32, 32, 32], 2**31)
    print(f"Encryption time: {encrypt*n_cipher:.2f}ms, Decryption time:{decrypt*n_cipher:.2f}ms")
    print(f'Unencrypted size: {u/(1024):0.2f}KB, Encrypted size: {e/(1024):0.2f}KB')
    print(f'{e/u:0.2f}x increase in size & transmission time')
    print(f'Assuming 10mb/s connection - Encrypted: {e*1000/(10*1024*1024/8):.0f}ms,  Unencrypted {u*1000/(10*1024*1024/8):.0f}ms')
    print(SPACER)
    print("Encrypted FL (n=8192): qs=[60,40,60], scale=2^40")
    n_cipher = int(np.ceil(num_params/4096))
    print(f'Number of ciphertexts required: {n_cipher}')
    n, u, e = calculate_size(model, 8192, [60, 40, 60], 2**40)
    encrypt, decrypt = time_cpu(4096, [32, 32, 32], 2**31)
    print(f"Encryption time:{encrypt*n_cipher:.2f}ms, Decryption time:{decrypt*n_cipher:.2f}ms")
    print(f'Unencrypted size: {u/(1024):0.2f}KB, Encrypted size: {e/(1024):0.2f}KB')
    print(f'{e/u:0.2f}x increase in size & transmission time')
    print(f'Assuming 10mb/s connection - Encrypted: {e*1000/(10*1024*1024/8):.0f}ms,  Unencrypted {u*1000/(10*1024*1024/8):.0f}ms')
    print(SPACER)   
    # dataset_path = 'datasets/heart_disease_health_indicators_BRFSS2015.csv'
    # dataset_name = 'datasets/balanced_heart_data'
    # balance_dataset(dataset_path, dataset_name)
    # set_initial_parameters(output_path='models/initial_params.pth')