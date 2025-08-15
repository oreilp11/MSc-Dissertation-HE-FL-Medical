import argparse
import os

import torch
import pandas as pd
from tqdm import tqdm
from util import HeartDiseaseDataset, HeartDiseasePredictor, generate_metric_collection



if __name__ == '__main__':
    """
    Loads a specific model from a provided weights directory and computes metrics after evaluation on the test dataset
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("-w", "--weights-dir", type=str, default='model_weights')
    parser.add_argument("-p", "--weights-prefix", type=str, default='central')
    parser.add_argument("-d", "--testset-path", type=str, default='datasets/balanced_heart_data_test.csv')
    parser.add_argument("-m", "--metrics-dir", type=str, default='metrics_test')
    parser.add_argument("-b", "--batch-size", type=int, default=32)
    parser.add_argument("-N", "--num-runs", type=int, default=5)
    args = parser.parse_args()

    os.makedirs(args.metrics_dir, exist_ok=True)

    test_set = HeartDiseaseDataset(args.testset_path)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    test_metrics = generate_metric_collection()

    all_test_metrics = []
    for run_id in range(args.num_runs):
        weights_path = f'{args.weights_dir}/{args.weights_prefix}_run_{run_id+1:02d}.pth'

        model = HeartDiseasePredictor()
        model.load_state_dict(torch.load(weights_path))
        loss_fn = torch.nn.CrossEntropyLoss()

        model.eval()
        running_loss = 0.0
        with torch.no_grad():
            for inputs, targets in tqdm(test_loader):
                outputs = model(inputs)
                running_loss += loss_fn(outputs, targets).item()
                test_metrics.update(outputs, targets)
        avg_test_loss = running_loss / (len(test_loader)*args.batch_size)
        print(f'Average Test Loss: {avg_test_loss:0.4f}')
        test_metrics_result = test_metrics.compute()
        all_test_metrics.append({
            'run': run_id + 1,
            'accuracy': test_metrics_result['accuracy'].item(),
            'precision': test_metrics_result['precision'].item(),
            'recall': test_metrics_result['recall'].item(),
            'f1': test_metrics_result['f1'].item(),
            'auc': test_metrics_result['auc'].item()
        })

    pd.DataFrame(all_test_metrics).to_csv(f'{args.metrics_dir}/{args.weights_prefix}_test.csv', index=False)


