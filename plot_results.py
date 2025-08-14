import pandas as pd
import matplotlib.pyplot as plt

import pandas as pd
import matplotlib.pyplot as plt


central_df = pd.read_csv('metrics/central_heart_test_metrics.csv')
central_mean = central_df['f1'].mean()

num_nodes = [2, 5, 10]
fl_means = []
fl_stds = []
skfl_means = []
skfl_stds = []
sk2fl_means = []
sk2fl_stds = []

for n in num_nodes:
    df = pd.read_csv(f'metrics/fl_heart_{n}_test_metrics.csv')
    fl_means.append(df['accuracy'].mean())
    fl_stds.append(df['accuracy'].std())
    df = pd.read_csv(f'metrics/skfl_heart_{n}_test_metrics.csv')
    skfl_means.append(df['accuracy'].mean())
    skfl_stds.append(df['accuracy'].std())
    df = pd.read_csv(f'metrics/sk2fl_heart_{n}_test_metrics.csv')
    sk2fl_means.append(df['accuracy'].mean())
    sk2fl_stds.append(df['accuracy'].std())

plt.figure(figsize=(12, 6))
plt.errorbar(num_nodes, fl_means, yerr=fl_stds, label='Unencrypted FL')
plt.errorbar(num_nodes, skfl_means, yerr=skfl_stds, label='Encrypted FL (n=8192)')
plt.errorbar(num_nodes, sk2fl_means, yerr=sk2fl_stds, label='Encrypted FL (n=4096)')

plt.axhline(central_mean, color='black', linestyle=':',linewidth=3, label='Central Learning')
plt.xlabel('Number of Nodes', fontsize=12)
plt.ylabel('Test Accuracy [Mean +- Std]', fontsize=12)
plt.title('Comparison of Test Accuracy vs Number of Nodes for Different FL Configurations', fontsize=14)
plt.legend(fancybox=True, fontsize=10)
plt.xticks(num_nodes)
plt.xlim(1, 11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fl_vs_central_accuracy.png', dpi=300)
plt.show()