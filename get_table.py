import pandas as pd
import argparse
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", "--dir", type=str, required=True)
    args = parser.parse_args()

    rows = []

    for file in os.listdir(args.dir):
        tempdf = pd.read_csv(os.path.join(args.dir, file))
        mean_vals = tempdf[['accuracy', 'auc', 'precision', 'recall', 'f1']].mean()
        std_vals = tempdf[['accuracy', 'auc', 'precision', 'recall', 'f1']].std()

        filesubstrings = file.split(".")[0].split("_")
        if len(filesubstrings) == 4:
            rowname = filesubstrings[0]
        else:
            rowname = f"{filesubstrings[0]}_{filesubstrings[2]}"
        row_data = {
            'name': rowname,
            'accuracy': f"{mean_vals['accuracy']:.4f} ± {std_vals['accuracy']:.4f}",
            'auc': f"{mean_vals['auc']:.4f} ± {std_vals['auc']:.4f}",
            'precision': f"{mean_vals['precision']:.4f} ± {std_vals['precision']:.4f}",
            'recall': f"{mean_vals['recall']:.4f} ± {std_vals['recall']:.4f}",
            'f1': f"{mean_vals['f1']:.4f} ± {std_vals['f1']:.4f}"
        }
        rows.append(row_data)

    df = pd.DataFrame(rows)
    print(df)


if __name__ == "__main__":
    main()