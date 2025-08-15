import os
import argparse

import pandas as pd
import torch
from tqdm import tqdm
from util import (
    HeartDiseaseDataset, 
    HeartDiseasePredictor, 
    generate_metric_collection, 
    initialise_global_metrics_dict,
    initialise_run_metrics_dict,
)

def _run_model_training(
        trainset_path: str, valset_path: str, model_weights_path: str, batch_size: int, 
        learning_rate: float, num_epochs: int, verbose = False) -> dict[str, list[int|float]]:
    """
    Trains the HeartDiseasePredictor model and evaluates on validation set.
    
    Args:
        trainset_path: Path to training dataset CSV
        valset_path: Path to validation dataset CSV
        model_weights_path: Output path for trained model weights
        batch_size: Training batch size
        learning_rate: Optimiser learning rate
        num_epochs: Number of training epochs
        verbose: Enable progress bars and detailed output (default: False)
        
    Returns:
        Dictionary containing training and validation metrics per epoch
    """
    train_dataset = HeartDiseaseDataset(trainset_path)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataset = HeartDiseaseDataset(valset_path)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    model = HeartDiseasePredictor()
    loss_function = torch.nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)

    val_metric_collection = generate_metric_collection()
    run_metrics = initialise_run_metrics_dict()

    # Training loop
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        train_iterator = tqdm(train_loader) if verbose else train_loader # print loading bar with tqdm wrapper
        for inputs, targets in train_iterator:
            optimiser.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, targets)
            loss.backward()
            optimiser.step()
            running_loss += loss.item()
        avg_train_loss = running_loss / (len(train_loader)*batch_size)
        run_metrics['train_loss'].append(avg_train_loss)
        if verbose:
            print(f"[Epoch {epoch+1}] Average Training Loss: {avg_train_loss:0.4f}")

        # Validation loop
        model.eval()
        val_metric_collection.reset()
        running_loss = 0.0
        with torch.no_grad():
            val_iterator = tqdm(val_loader) if verbose else val_loader # same as above
            for inputs, targets in val_iterator:
                outputs = model(inputs)
                running_loss += loss_function(outputs, targets).item()
                val_metric_collection.update(outputs, targets)
        avg_val_loss = running_loss / (len(val_loader)*batch_size)
        epoch_val_metrics = val_metric_collection.compute()

        run_metrics['val_loss'].append(avg_val_loss)
        for metric_name, metric_value_tensor in epoch_val_metrics.items():
            run_metrics[metric_name].append(metric_value_tensor.item())

        if verbose:
            print(f"[Epoch {epoch+1}] Average Validation Loss: {avg_val_loss:0.4f}")
            print(f"[Epoch {epoch+1}] Accuracy: {epoch_val_metrics['accuracy']:0.4f}")
            print(f"[Epoch {epoch+1}] Precision: {epoch_val_metrics['precision']:0.4f}")
            print(f"[Epoch {epoch+1}] Recall: {epoch_val_metrics['recall']:0.4f}")
            print(f"[Epoch {epoch+1}] F1-Score: {epoch_val_metrics['f1']:0.4f}")
            print(f"[Epoch {epoch+1}] AUC: {epoch_val_metrics['auc']:0.4f}")

    torch.save(model.state_dict(), model_weights_path)
    return run_metrics


def _parse_command_line_args() -> argparse.Namespace:
    """
    Parses command line arguments.

    Returns:
        args: Namespace of received and default flags/arguments
    """
    parser = argparse.ArgumentParser(description="Centralised Training")
    parser.add_argument('-b', '--batch-size', type=int, default=32,
                        help="Batch size for training and validation")
    parser.add_argument('-l', '--learning-rate', type=float, default=1e-3,
                        help="Learning rate for optimizer")
    parser.add_argument('-n', '--num-epochs', type=int, default=30,
                        help="Number of training epochs")
    parser.add_argument('-N', '--num-runs', type=int, default=5,
                        help="Number of independent training runs")
    parser.add_argument('-v', '--verbose', action='store_true',
                        help="Enable verbose output and progress bars")
    parser.add_argument('-w', '--model-weights-dir', type=str, default='model_weights',
                        help="Directory to save model weights")
    parser.add_argument('-m', '--metrics-dir', type=str, default='metrics_train',
                        help="Directory to save training metrics")
    parser.add_argument('-d', '--trainset-path', type=str, default='datasets/balanced_heart_data_train.csv',
                        help="Path to training dataset CSV")
    parser.add_argument('-D', '--valset-path', type=str, default='datasets/balanced_heart_data_val.csv',
                        help="Path to validation dataset CSV")
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = _parse_command_line_args()

    os.makedirs(args.model_weights_dir, exist_ok=True)
    os.makedirs(args.metrics_dir, exist_ok=True)

    global_metrics = initialise_global_metrics_dict(args.num_epochs, args.num_runs)

    if args.verbose:
        print(f'[Config] Batch size: {args.batch_size}, Learning rate: {args.learning_rate:.2e} # Epochs: {args.num_epochs}')
    
    for run in range(args.num_runs):
        model_weights_path = f'{args.model_weights_dir}/central_run_{run+1:02d}.pth'
        
        if args.verbose:
            print("="*80)
            print(f"Run {run+1} of {args.num_runs}")
            print("="*80)

        run_metrics =_run_model_training(
            args.trainset_path, args.valset_path, model_weights_path, 
            args.batch_size, args.learning_rate, args.num_epochs, args.verbose)
        
        # add run metrics to global
        for metric in run_metrics:
            global_metrics[metric].extend(run_metrics[metric])
    
    # Save global metrics
    metrics_csv_path = f"{args.metrics_dir}/central_train.csv"
    pd.DataFrame(global_metrics).to_csv(metrics_csv_path, index=False)
    if args.verbose:
        print(f"Saved metrics to: {metrics_csv_path}")
        print("Training completed successfully.")
