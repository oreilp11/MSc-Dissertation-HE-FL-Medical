import time
import warnings
warnings.filterwarnings("ignore")

import tenseal
import torch
import numpy as np
from flwr.common import ndarray_to_bytes
from util import HeartDiseasePredictor, generate_ckks_context


def calculate_text_sizes(model: HeartDiseasePredictor, context: tenseal.Context, poly_mod_degree: int) -> tuple[int, int, int]:
    """
    Calculates encrypted model size and compares with unencrypted size.
    
    Args:
        model: HeartDiseasePredictor model
        context: TenSEAL CKKS context
        poly_mod_degree: Polynomial modulus degree for CKKS scheme
        
    Returns:
        Tuple containing:
            num_chunks: Number of ciphertext chunks needed
            size_unencrypted: Size of unencrypted parameters (bytes)
            size_encrypted: Size of encrypted parameters (bytes)
    """
    flat_params = torch.cat( # flatten model weights into a single vector
        [param.cpu().flatten() for _, param in model.state_dict().items()])
    
    chunk_size = poly_mod_degree//2 # max vector size for encryption
    num_chunks = (len(flat_params)//chunk_size +1)
    unencrypted_chunks = [flat_params[i:i+chunk_size] for i in range(0, len(flat_params), chunk_size)]
    encrypted_chunks = [tenseal.ckks_vector(context, chunk) for chunk in unencrypted_chunks]

    size_unencrypted = sum(len(ndarray_to_bytes(params.numpy())) for params in model.state_dict().values())
    size_encrypted = sum(len(chunk.serialize()) for chunk in encrypted_chunks)
    return num_chunks, size_unencrypted, size_encrypted


def time_encryption(context: tenseal.Context, poly_mod_degree: int) -> tuple[float, float]:
    """
    Measures encryption/decryption time for a single CKKS vector. Includes encoding/decoding time
    
    Args:
        context: TenSEAL CKKS context
        poly_mod_degree: Polynomial modulus degree for CKKS scheme
        
    Returns:
        Tuple containing:
            encrypt_time: Encryption time in milliseconds
            decrypt_time: Decryption time in milliseconds
    """
    vec = np.ones(poly_mod_degree//2) # create max-size vector for encryption
    
    start_time = time.perf_counter_ns() # returns current time in nanoseconds
    encrypted_vec = tenseal.ckks_vector(context, vec)
    end_time = time.perf_counter_ns()
    encrypt_time_ns = end_time - start_time

    start_time = time.perf_counter_ns()
    encrypted_vec.decrypt()
    end_time = time.perf_counter_ns()
    decrypt_time_ns = end_time - start_time

    # convert from nanoseconds to milliseconds
    return encrypt_time_ns/(1000**2), decrypt_time_ns/(1000**2) 


def run_experiment(model: HeartDiseasePredictor, N: int, qs:list[int], delta_deg:int) -> None:
    """
    Given a specific CKKS context parameterisation, measures the computational and communicational overheads.
    
    Args:
        model: HeartDiseasePredictor model
        N: Polynomial modulus degree for CKKS scheme
        qs: Coefficient modulus bit sizes for CKKS keys
        delta_deg: Degree of the scaling factor for CKKS encoding (scale=2^delta_deg)
    """
    context = generate_ckks_context(N, qs, 2**delta_deg)
    num_cipher, plaintext_size_bytes, ciphertext_size_bytes = calculate_text_sizes(model, context, N)
    encrypt_time_ms, decrypt_time_ms = time_encryption(context, N)

    plaintext_size_kilobytes = plaintext_size_bytes/1024
    ciphertext_size_kilobytes = ciphertext_size_bytes/1024

    plaintext_size_megabits = plaintext_size_bytes*8/(1024**2)
    ciphertext_size_megabits = ciphertext_size_bytes*8/(1024**2)

    print(f"HE-FL (n={N}, qs={qs}, scale=2^{delta_deg})")
    print(f"Number of ciphertexts required: {num_cipher}")
    print(f"Encryption time: {encrypt_time_ms*num_cipher:.2f}ms")
    print(f"Decryption time: {decrypt_time_ms*num_cipher:.2f}ms")
    print(f"Unencrypted size: {plaintext_size_kilobytes:0.2f}KB")
    print(f"Encrypted size: {ciphertext_size_kilobytes:0.2f}KB")
    print(f"{ciphertext_size_bytes/plaintext_size_bytes:0.2f}x increase in size & estimated transmission time")
    print(f"Assuming 10mb/s connection, estimated transmission times:")
    print(f"Encrypted: {ciphertext_size_megabits*1000/10:.0f}ms, Unencrypted {plaintext_size_megabits*1000/10:.0f}ms")


if __name__ == "__main__":

    model = HeartDiseasePredictor()
    SPACER = "="*80
    print(SPACER)
    print("HE-FL Experiments - Overhead")
    print(SPACER)
    
    # Experiment series with different CKKS parameters
    experiments = [
        (8192, [48, 40, 48], 40), # [1] N=8192  q=[48,40,48] delta=2^40
        (8192, [48, 30, 48], 30), # [2] N=8192  q=[48,30,48] delta=2^30 
        (8192, [48, 20, 48], 20), # [3] N=8192  q=[48,20,48] delta=2^20
        (16384, [48, 48], 40),    # [4] N=16384 q=[48,48]    delta=2^40
        (8192, [48, 48], 40),     # [5] N=8192  q=[48,48]    delta=2^40
        (4096, [48, 48], 40),     # [6] N=4096  q=[48,48]    delta=2^40
        (8192, [48, 41, 48], 40), # [7] N=8192  q=[48,41,48] delta=2^40
        (8192, [25, 25], 20)      # [8] N=8192  q=[25,25]    delta=2^20
    ]
    
    for i, (N, qs, delta_deg) in enumerate(experiments, 1):
        print(f"Experiment {i}")
        run_experiment(model, N, qs, delta_deg)
        print(SPACER)