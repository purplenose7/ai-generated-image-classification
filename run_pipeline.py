import argparse, subprocess, sys
import pandas as pd
from src.config import DATA_V2_DIR, SELECTION_CSV, MANIFEST_CSV, AUDIT_RAW_CSV, METRICS_DIR, RESULTS_DIR

LOGS = RESULTS_DIR / 'logs'
TRAIN = ['--no-wandb']
RUNS = {'fe_v2': ['--mode', 'feature_extraction', '--head-lr', '1e-3'],
        'ft_v2': ['--mode', 'finetune', '--head-lr', '1e-3', '--backbone-lr', '1e-4']}

def run(step, *args):
    LOGS.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, *args]
    print(f'\n{step}: {" ".join(cmd[1:])}', flush=True)
    with open(LOGS / f'{step}.txt', 'w') as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end=''); log.write(line)
    if p.wait():
        sys.exit(f'step "{step}" failed (see {LOGS / (step + ".txt")})')

def n_pngs():
    return sum(1 for _ in (p for s in ('train', 'val', 'test', 'ood') for p in (DATA_V2_DIR / s).glob('*.png'))) if DATA_V2_DIR.exists() else 0

def preprocess():
    old = pd.read_csv(MANIFEST_CSV, dtype={'img_id': str}) if MANIFEST_CSV.exists() else None
    run('preprocess', '-m', 'src.preprocess.preprocess', '--workers', '2', '--overwrite')
    if old is not None:
        new = pd.read_csv(MANIFEST_CSV, dtype={'img_id': str}).set_index('img_id').out_sha256
        print(f'regenerated PNGs identical to the committed manifest: {(old.set_index("img_id").out_sha256 == new).mean():.1%}'
              ' (a lower value can just mean a different Pillow/zlib version)')

def main():
    steps = ['audit', 'select', 'preprocess', 'checks', 'eda', 'train','viz']
    ap = argparse.ArgumentParser()
    ap.add_argument('--from', dest='start', choices=steps, default='audit')
    ap.add_argument('--force', action='store_true', help='redo steps even if their output exists')
    ap.add_argument('--skip-train', action='store_true')
    a = ap.parse_args()
    todo = steps[steps.index(a.start):]

    if 'audit' in todo and (a.force or not AUDIT_RAW_CSV.exists()):
        run('audit', '-m', 'src.audit')
    if 'select' in todo and (a.force or not SELECTION_CSV.exists()):
        run('select', '-m', 'src.build_working_set', '--overwrite')
    if 'preprocess' in todo and (a.force or n_pngs() < len(pd.read_csv(SELECTION_CSV))):
        preprocess()
    if 'checks' in todo:
        run('checks', '-m', 'src.checks')
    if 'eda' in todo:
        run('eda', '-m', 'src.eda_fft')
    if 'train' in todo and not a.skip_train:
        for name, args in RUNS.items():
            if a.force or not (METRICS_DIR / f'{name}_results.json').exists():
                run(f'train_{name}', 'train.py', '--name', name, *args, *TRAIN)
    if 'visualise' in todo:
        run('viz','-m', 'src.viz')
    print('\nDone. Commit: manifests/, results/metrics/, results/logs/, results/figures/')

if __name__ == '__main__':
    main()
