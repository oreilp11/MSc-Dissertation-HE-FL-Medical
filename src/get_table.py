import argparse
import os

import pandas as pd

def test_metrics_summary_table(metrics_dir:str, summary_table_path:str, metric_list:list[str]) -> None:
    """
    Generates a summary table of test metrics from all CSV files in the provided directory
    
    Args:
        metrics_dir: Directory containing test metric CSV files
        results_path: Output path for summary table CSV
        metrics: List of metrics to include in summary
    """
    summary_rows = []

    for file in os.listdir(metrics_dir):
        metrics = pd.read_csv(os.path.join(metrics_dir, file))
        metric_means = metrics[metric_list].mean()
        metric_stds = metrics[metric_list].std()

        # get experiment name assuming '{name}_{num_clients}_...' format
        filesubstrings = file.split(".")[0].split("_")
        experiment_name = f"{filesubstrings[0]}_{filesubstrings[1]}"
        
        row_data = {'name': experiment_name}
        for metric in metric_list:
            row_data[metric] = f"{metric_means[metric]:.4f} ± {metric_stds[metric]:.4f}"
        summary_rows.append(row_data)

    metric_summary_table = pd.DataFrame(summary_rows)
    print(metric_summary_table)
    metric_summary_table.to_csv(summary_table_path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate summary table of test metrics")
    parser.add_argument("-d", "--metrics-dir", type=str, default='metrics_test', 
                        help="Directory containing test metric CSV files")
    parser.add_argument("-s", "--summary-table-path", type=str, default='results.csv', 
                        help="Output path for summary table CSV")
    
    args = parser.parse_args()
    metric_list = ['accuracy', 'auc', 'precision', 'recall', 'f1'] # metrics found in test CSV
    test_metrics_summary_table(args.metrics_dir, args.summary_table_path, metric_list)
