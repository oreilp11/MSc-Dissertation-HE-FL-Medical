import os
import argparse
import warnings
warnings.filterwarnings("ignore")

import torch
import torchmetrics
import tenseal
import pandas as pd
import numpy as np

# fixed random seed for reproducibility, used throughout the codebase
RAND_STATE = 2025
RAND_GEN = torch.manual_seed(RAND_STATE)


class HeartDiseaseDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset for loading heart disease data from CSV files.
    
    Attributes:
        features: Tensor containing input features
        labels: Tensor containing target labels
    """
    def __init__(self, csv_path: str, target_col='HeartDiseaseorAttack'):
        """  
          Args:
            csv_path: Path to dataset CSV file
            target_col: Name of the target column (default: 'HeartDiseaseorAttack')
        """
        df = pd.read_csv(csv_path)
        # convert features & targest to floating point Tensors
        self.features = torch.tensor(df.drop(target_col, axis=1).values.astype(np.float32))
        self.labels = torch.tensor(df[target_col].values.astype(np.float32))

    def __len__(self) -> int:
        """
        Returns total number of samples in the Dataset
        """
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns feature and target Tensors at the specified index
        """
        return self.features[idx], self.labels[idx]


class HeartDiseasePredictor(torch.nn.Module):
    """
    Multi-Layer Perceptron (MLP) model archutecture for heart disease prediction.
    
    Architecture:
        Input(21) -> Linear(128) -> BatchNorm -> ReLU -> Dropout
        -> Linear(64) -> BatchNorm -> ReLU -> Dropout
        -> Linear(64) -> BatchNorm -> ReLU -> Dropout
        -> Linear(1) -> Sigmoid
    """

    def __init__(self, input_size=21, dropout=0.2):
        """
        Args:
            input_size: Number of input features (default: 21)
            dropout: Dropout probability (default: 0.2)
        """
        super().__init__()

        # Layers
        self.input = torch.nn.Linear(input_size, 128)
        self.batchnorm1 = torch.nn.BatchNorm1d(128)
        self.denselayer1 = torch.nn.Linear(128, 64)
        self.batchnorm2 = torch.nn.BatchNorm1d(64)
        self.denselayer2 = torch.nn.Linear(64, 64)
        self.batchnorm3 = torch.nn.BatchNorm1d(64)
        self.output = torch.nn.Linear(64, 1)

        # Activation and regularisation
        self.dropout = torch.nn.Dropout(dropout)
        self.relu = torch.nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Defines forward pass of the model.
        
        Args:
            x: Input tensor of shape (batch_size, input_size)
            
        Returns:
            Output tensor of shape (batch_size,)
        """
        x = self.dropout(self.relu(self.batchnorm1(self.input(x))))
        x = self.dropout(self.relu(self.batchnorm2(self.denselayer1(x))))
        x = self.dropout(self.relu(self.batchnorm3(self.denselayer2(x))))
        # probability between 0 (predict negatiev class) and 1 (predict positive class)
        x = torch.sigmoid(self.output(x)) 
        return x.squeeze() # flatten to one dimension i.e. one probability for each input in the batch


def balance_and_split_dataset(
        dataset_path: str, 
        output_name: str, 
        target_col='HeartDiseaseorAttack',
        split: tuple[float, float, float]=(0.7, 0.2, 0.1), 
        neg_sample_count=23907, 
        verbose=False) -> None:
    """
    Balances classes and splits dataset into train/val/test sets.
    
    Process:
        1. Load dataset
        2. Balance positive class with subsampled negative class
        3. Shuffle combined data
        4. Split into train/val/test sets
        5. Save as CSV files
    
    Args:
        dataset_path: Path to input CSV file
        output_name: Base name for output files (set as None for auto-generated name)
        target_col: Target column name (default: 'HeartDiseaseorAttack')
        split: Train/val/test split ratios. Must contain positive floats which sum to 1. (default: (0.7, 0.2, 0.1))
        n_sample: Number of negative samples to keep (default: 23907)
        verbose: Print class distributions of balanced & split sets (default: False)
    """
    
    df = pd.read_csv(dataset_path)
    if verbose:
        df.info()
        print("="*80)

    # Separate positive and negative classes
    positive_class = df[df[target_col] == 1]
    negative_class = df[df[target_col] == 0]
    # Randomly subsample negative class
    downsampled_neg_class = negative_class.sample(n=neg_sample_count, random_state=RAND_STATE)
    # Comine and shuffle
    balanced_dataset = pd.concat([positive_class, downsampled_neg_class])
    shuffled_dataset = balanced_dataset.sample(frac=1, random_state=RAND_STATE)

    # Get split indexes
    train_len = int(len(shuffled_dataset)*split[0])
    val_len = int(len(shuffled_dataset)*split[1])
    # Split balanced dataset. Random shuffle should give roughly IID class distribution throughout.
    train_set = shuffled_dataset.iloc[:train_len]
    val_set = shuffled_dataset.iloc[train_len:train_len+val_len]
    test_set = shuffled_dataset.iloc[train_len+val_len:]

    if output_name is None:
        # prepend "balanced_" to original dataset name if output name not given
        dataset_name = os.path.splitext(os.path.basename(dataset_path))[0]
        output_name = f'balanced_{dataset_name}'
    output_name = os.path.join(os.path.dirname(dataset_path), output_name)

    train_set.to_csv(f'{output_name}_train.csv', index=False)
    val_set.to_csv(f'{output_name}_val.csv', index=False)
    test_set.to_csv(f'{output_name}_test.csv', index=False)

    if verbose:
        # Print resulting class distributions
        train_pos_class, train_neg_class = train_set.groupby(target_col).count().values[:, 0]
        val_pos_class, val_neg_class = val_set.groupby(target_col).count().values[:, 0]
        test_pos_class, test_neg_class = test_set.groupby(target_col).count().values[:, 0]
        print("Class\t Train\tVal\tTest")
        print(f"Positive {train_pos_class}\t{val_pos_class}\t{test_pos_class}")
        print(f"Negative {train_neg_class}\t{val_neg_class}\t{test_neg_class}")


def set_initial_weights(output_path: str) -> None:
    """
    Saves untrained weights of the HeartDiseasePredictor model
    
    Args:
        output_path: Destination path for initial weights file
    """
    model = HeartDiseasePredictor()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(model.state_dict(), output_path)


def generate_ckks_context(poly_mod_degree: int, coeff_mod_bit_sizes: list[int], scale: float) -> tenseal.Context:
    """
    Generates a CKKS context for HE encryption/decryption

    Args:
        poly_mod_degree: Polynomial modulus degree for CKKS scheme
        coeff_mod_bit_sizes: Coefficient modulus bit sizes for CKKS keys
        scale: Scaling factor for CKKS encoding

    Returns:
        context: TenSEAL CKKS context
    """
    
    context = tenseal.context(
        tenseal.SCHEME_TYPE.CKKS,
        poly_modulus_degree=poly_mod_degree,
        coeff_mod_bit_sizes=coeff_mod_bit_sizes
    )
    context.global_scale = scale
    context.generate_galois_keys()
    return context


def generate_metric_collection() -> torchmetrics.MetricCollection:
    """
    Generates a torchmetrics MetricCollection for use in binary classification model performance evaluation

    Returns:
        metrics: binary classification MetricCollection containing accuracy, precision, recall, f1 and auc
    """
    metrics = torchmetrics.MetricCollection({
        'accuracy': torchmetrics.Accuracy(task='binary'),
        'precision': torchmetrics.Precision(task='binary'),
        'recall': torchmetrics.Recall(task='binary'),
        'f1': torchmetrics.F1Score(task='binary'),
        'auc': torchmetrics.AUROC(task='binary')
    })
    return metrics


def initialise_global_metrics_dict(num_epochs: int, num_runs:int) -> dict[str, list[int|float]]:
    """
    Generates an initialised global metrics dict for recording model performance metrics over multiple runs

    Args:
        num_epochs: Number of rounds/epochs per run
        num_runs: Total number of training runs

    Returns:
        metrics: Dict of lists containing the following keys: run, epoch, train_loss, val_loss, accuracy, precision, recall, f1 and auc
    """
    runs_array = np.array([[i+1]*num_epochs for i in range(num_runs)]).flatten().tolist()
    epochs_array = np.array([[i+1 for i in range(num_epochs)]*num_runs]).flatten().tolist()
    metrics = {
        'run': runs_array, 'epoch': epochs_array, 'train_loss': [],
        'val_loss': [], 'accuracy': [], 'precision': [],
        'recall': [], 'f1': [], 'auc': []
        }
    return metrics

def initialise_run_metrics_dict() -> dict[str, list[float]]:
    metrics = {
        'train_loss': [], 'val_loss': [], 'accuracy': [], 
        'precision': [], 'recall': [], 'f1': [], 'auc': []
    }
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Preprocessing & Setup")
    parser.add_argument("-d", "--dataset_path", type=str, 
                        default='datasets/heart_disease_health_indicators_BRFSS2015.csv', 
                        help="Path to dataset in CSV format")
    parser.add_argument("-b", "--balanced_dataset_name", type=str, required=False, 
                        help="Base name of output balanced datasets, e.g. 'balanced_dataset'")
    parser.add_argument("-w", "--initial_weights_path", type=str, default='model_weights/initial_params.pth',
                        help="Path to save initial weights of the HeartDiseasePredictior model")
    parser.add_argument("-v", "--verbose", action='store_true', help="Flag to print class distribution table to console.")
    args = parser.parse_args()

    balance_and_split_dataset(args.dataset_path, args.balanced_dataset_name, verbose=args.verbose)
    set_initial_weights(args.initial_weights_path)


