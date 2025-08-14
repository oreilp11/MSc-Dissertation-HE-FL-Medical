import torch
import torchmetrics
from tqdm import tqdm
from util import HeartDiseaseDataset, HeartDiseasePredictor
import argparse
import pandas as pd


if __name__ == '__main__':
    BATCH_SIZE = 32
    NUM_RUNS = 5
    parser = argparse.ArgumentParser()
    parser.add_argument("-w", "--weights-dir", type=str, required=False)
    parser.add_argument("-p", "--weights-prefix", type=str, required=False)
    parser.add_argument("-d", "--testset-path", type=str, required=False)
    args = parser.parse_args()
    weights_dir = args.weights_dir if args.weights_dir else 'models'
    weights_prefix = args.weights_prefix if args.weights_prefix else 'central_heart'
    testset_path = args.testset_path if args.testset_path else 'datasets/balanced_heart_data_test.csv'
    metrics_dir = 'metrics'

    test_set = HeartDiseaseDataset(testset_path)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)

    test_metrics = torchmetrics.MetricCollection({
        'accuracy': torchmetrics.Accuracy(task='binary'),
        'precision': torchmetrics.Precision(task='binary'),
        'recall': torchmetrics.Recall(task='binary'),
        'f1': torchmetrics.F1Score(task='binary'),
        'auc': torchmetrics.AUROC(task='binary')
    })

    all_test_metrics = []
    for run_id in range(NUM_RUNS):
        weights_path = f'{weights_dir}/{weights_prefix}_run_{run_id+1}.pth'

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
        avg_test_loss = running_loss / (len(test_loader)*BATCH_SIZE)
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

    pd.DataFrame(all_test_metrics).to_csv(f'{metrics_dir}/{weights_prefix}_test_metrics.csv', index=False)


