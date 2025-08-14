import pandas as pd
import numpy as np
import torch
import torchinfo
import torchmetrics
from tqdm import tqdm
import os
import matplotlib.pyplot as plt
from util import HeartDiseaseDataset, HeartDiseasePredictor


def plot_trainval_loss(train_losses, val_losses, plot_path):
    plt.figure(figsize=(12,6))
    plt.plot(train_losses, label='train')
    plt.plot(val_losses, label='val')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path)

if __name__ == '__main__':
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    NUM_EPOCHS = 30
    NUM_RUNS = 5
    VERBOSE = True
    model_dict_dir = 'models'
    metrics_csv_dir = 'metrics'
    os.makedirs(model_dict_dir, exist_ok=True)
    os.makedirs(metrics_csv_dir, exist_ok=True)

    GLOBAL_METRICS = {
        'run':np.array([[i+1]*NUM_EPOCHS for i in range(NUM_RUNS)]).flatten().tolist(),
        'epoch':np.array([[i+1 for i in range(NUM_EPOCHS)]*NUM_RUNS]).flatten().tolist(),
        'train_loss':[],
        'val_loss':[],
        'accuracy':[],
        'precision':[],
        'recall':[],
        'f1':[],
        'auc':[]
    }

    if VERBOSE:
        torchinfo.summary(HeartDiseasePredictor(), input_size=(BATCH_SIZE, 21))

    for run in range(NUM_RUNS):
        model_dict_path = f'{model_dict_dir}/central_heart_run_{run+1}.pth'
        
        train_set = HeartDiseaseDataset('datasets/balanced_heart_data_train.csv')
        train_loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
        val_set = HeartDiseaseDataset('datasets/balanced_heart_data_val.csv')
        val_loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=False)

        val_metrics = torchmetrics.MetricCollection({
            'accuracy': torchmetrics.Accuracy(task='binary'),
            'precision': torchmetrics.Precision(task='binary'),
            'recall': torchmetrics.Recall(task='binary'),
            'f1': torchmetrics.F1Score(task='binary'),
            'auc': torchmetrics.AUROC(task='binary')
        })

        model = HeartDiseasePredictor()
        loss_fn = torch.nn.CrossEntropyLoss()
        optim = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

        train_losses, val_losses = [], []
        for epoch in range(NUM_EPOCHS):
            model.train()
            running_loss = 0.0
            for inputs, targets in tqdm(train_loader):
                optim.zero_grad()
                outputs = model(inputs)
                loss = loss_fn(outputs, targets)
                loss.backward()
                optim.step()
                running_loss += loss.item()
            avg_train_loss = running_loss / (len(train_loader)*BATCH_SIZE)
            GLOBAL_METRICS['train_loss'].append(avg_train_loss)
            if VERBOSE:
                print(f"[Epoch {epoch+1}] Average Training Loss: {avg_train_loss:0.4f}")

            model.eval()
            val_metrics.reset()
            running_loss = 0.0
            with torch.no_grad():
                for inputs, targets in tqdm(val_loader):
                    outputs = model(inputs)
                    running_loss += loss_fn(outputs, targets).item()
                    val_metrics.update(outputs, targets)
            avg_val_loss = running_loss / (len(val_loader)*BATCH_SIZE)
            epoch_val_metrics = val_metrics.compute()

            GLOBAL_METRICS['val_loss'].append(avg_val_loss)
            for k,v in epoch_val_metrics.items():
                GLOBAL_METRICS[k].append(v.item())

            if VERBOSE:
                print(f'[Epoch {epoch+1}] Average Validation Loss: {avg_val_loss:0.4f}')
                print(f'[Epoch {epoch+1}] Accuracy: {epoch_val_metrics['accuracy']:0.4f}')
                print(f'[Epoch {epoch+1}] Precision: {epoch_val_metrics['precision']:0.4f}')
                print(f'[Epoch {epoch+1}] Recall: {epoch_val_metrics['recall']:0.4f}')
                print(f'[Epoch {epoch+1}] F1-Score: {epoch_val_metrics['f1']:0.4f}')
                print(f'[Epoch {epoch+1}] AUC: {epoch_val_metrics['auc']:0.4f}')
            

        torch.save(model.state_dict(), model_dict_path)
    pd.DataFrame(GLOBAL_METRICS).to_csv(f"{metrics_csv_dir}/central_train_heart.csv", index=False)