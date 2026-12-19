"""Figures and tables from results/metrics/*_results.json.   python -m src.viz"""
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from src.config import CLASS_NAMES, METRICS_DIR, FIGURE_DIR

def plot_confusion(cm, class_names, out_path, title=''):
    """Counts in each cell, colour = share of the true class (rows), so classes of different size compare fairly."""
    cm = np.array(cm)
    share = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(share, cmap='Blues', vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f'{cm[i, j]}\n{share[i, j]:.0%}', ha='center', va='center',
                    color='white' if share[i, j] > 0.5 else 'black', fontsize=9)
    ax.set_xticks(range(len(cm)), class_names); ax.set_yticks(range(len(cm)), class_names)
    ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150); plt.close(fig)

def results_table(names):
    """One row per run: clean-ID accuracy, macro-F1, per-generator accuracy, OOD numbers."""
    rows = []
    for name in names:
        r = json.load(open(METRICS_DIR / f'{name}_results.json'))
        f1 = r['test']['per class f1']
        rows.append({'model': name, 'test_acc': r['test']['accuracy'], 'macro_f1': np.mean(list(f1.values())),
                     **{f'f1_{c}': v for c, v in f1.items()},
                     **{f'acc_{g}': v for g, v in r['test_by_generator'].items()},
                     'ood_acc': r['ood']['accuracy'], 'ood_fooled': r['ood']['fooled_rate'],
                     'ood_false_alarm': r['ood']['false_alarm_rate']})
    return pd.DataFrame(rows).set_index('model').round(3)

if __name__=='__main__':
    names = ['fe_v2', 'ft_v2']
    for n in names:
        cm = json.load(open(METRICS_DIR / f'{n}_results.json'))['test']['confusion']
        plot_confusion(cm, CLASS_NAMES, FIGURE_DIR / f'confusion_{n}.png', n)
    table = results_table(names)
    table.to_csv(METRICS_DIR / 'baseline_table.csv')
    print(table.T.to_string())
