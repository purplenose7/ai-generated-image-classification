"""Session 6.  python train.py --mode feature_extraction --name fe_v2 --head-lr 1e-3"""
import argparse, json
import torch, torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from src.config import MANIFEST_CSV, CKPT_DIR, METRICS_DIR, BATCH_SIZE, SEED, set_global_seed
from src.dataset import make_dataloader
from src.model import build_resnet, make_optimizer, count_parameters
from src.engine import ForensicsTrainer
from src.metrics import ood_report, accuracy_by_generator

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['feature_extraction', 'finetune'], required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--head-lr', type=float, default=1e-3)
    ap.add_argument('--backbone-lr', type=float, default=None)
    ap.add_argument('--dropout', type=float, default=0.0)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--patience', type=int, default=4)
    ap.add_argument('--jitter', action='store_true')
    ap.add_argument('--scratch', action='store_true', help='random weights (smoke test only)')
    ap.add_argument('--no-wandb', action='store_true')
    return ap.parse_args()

def main():
    a = parse()
    set_global_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loaders = {s: make_dataloader(MANIFEST_CSV, s, BATCH_SIZE, a.jitter) for s in ['train', 'val', 'test', 'ood']}

    model = build_resnet(a.mode, device, a.dropout, pretrained=not a.scratch)
    print('trainable / total parameters:', count_parameters(model))
    opt = make_optimizer(model, a.head_lr, a.backbone_lr)
    sched = CosineAnnealingLR(opt, T_max=a.epochs)
    run = None
    if not a.no_wandb:
        import wandb
        run = wandb.init(project='ai-image-forensics-v2', name=a.name, config=vars(a))

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    trainer = ForensicsTrainer(model, opt, sched, nn.CrossEntropyLoss(), device, CKPT_DIR / f'{a.name}.pt', run)
    _, best_ckpt = trainer.fit(loaders['train'], loaders['val'], a.epochs, a.patience)

    trainer.load_checkpoint(best_ckpt)                 # test the BEST epoch, not the last one
    test, ood = trainer.evaluate(loaders['test']), trainer.evaluate(loaders['ood'])
    result = {'config': vars(a),
              'test': {k: test[k] for k in ['loss', 'accuracy', 'per class f1']} | {'confusion': test['confusion'].tolist()},
              'test_by_generator': accuracy_by_generator(loaders['test'].dataset.df.generator, test['y_true'], test['y_pred']),
              'ood': ood_report(ood['y_true'], ood['y_pred'])}
    print(json.dumps(result, indent=2))
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(METRICS_DIR / f'{a.name}_results.json', 'w'), indent=2)

if __name__ == '__main__':
    main()
