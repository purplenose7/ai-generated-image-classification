import torch
import torch.nn as nn
from torchvision.models import resnet50

def build_resnet(mode, device, dropout=0.0, pretrained=True, num_classes=3):
    """mode: 'feature_extraction' (backbone frozen, new head only) or 'finetune' (everything trainable)."""
    resnet = resnet50(weights='IMAGENET1K_V1' if pretrained else None)
    num_feats = resnet.fc.in_features
    if mode == 'feature_extraction':
        for param in resnet.parameters():
            param.requires_grad = False
    resnet.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(num_feats, num_classes))   # new layers train in both modes
    return resnet.to(device)

def count_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, sum(p.numel() for p in model.parameters())

def make_optimizer(model, head_lr, backbone_lr=None, weight_decay=1e-4):
    """Head trains at head_lr. Give backbone_lr (much smaller) only in finetune mode."""
    groups = [{'params': list(model.fc.parameters()), 'lr': head_lr}]
    if backbone_lr:
        groups.append({'params': [p for n, p in model.named_parameters() if not n.startswith('fc.')],
                       'lr': backbone_lr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)
