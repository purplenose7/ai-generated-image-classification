"""Session 5: is a shortcut left? Tiny classifiers on things that are NOT generation artifacts.
Chance is 1/3 (classes are balanced). Near chance = good; far above = find out why before training the CNN."""
import numpy as np, pandas as pd
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from src.config import MANIFEST_CSV, DATA_V2_DIR, SEED

def colour_stats(path):
    a = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32)
    return np.r_[a.mean((0, 1)), a.std((0, 1))]

def add_features(df):
    paths = [DATA_V2_DIR / p for p in df.out_rel_path]
    df = df.copy()
    df['file_size'] = [p.stat().st_size for p in paths]
    df[['mean_r', 'mean_g', 'mean_b', 'std_r', 'std_g', 'std_b']] = [colour_stats(p) for p in paths]
    return df

BASELINES = {'file_size only': ['file_size'],
             'colour mean/std only': ['mean_r', 'mean_g', 'mean_b', 'std_r', 'std_g', 'std_b']}

def run_baselines(df):
    tr, te = df[df.split == 'train'], df[df.split == 'test']
    for name, cols in BASELINES.items():
        clf = HistGradientBoostingClassifier(random_state=SEED).fit(tr[cols], tr.class_idx)
        print(f'{name:22s} test accuracy = {clf.score(te[cols], te.class_idx):.3f}   (chance = 0.333)')

if __name__ == '__main__':
    df = pd.read_csv(MANIFEST_CSV)
    print('output files with identical bytes:', df.out_sha256.duplicated().sum())
    df = add_features(df[df.kept & ~df.is_ood])
    print(df.groupby('generator').file_size.describe()[['mean', 'std', 'min', 'max']].round(0))
    run_baselines(df)
