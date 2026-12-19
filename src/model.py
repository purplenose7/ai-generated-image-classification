import torch
import torch.nn as nn
import timm
from torchvision.models import resnet50

def build_resnet(mode, device, dropout=0.0, pretrained=True, num_classes=3):
    resnet = resnet50(weights='IMAGENET1K_V1' if pretrained else None)
    num_feats = resnet.fc.in_features
    if mode == 'feature_extraction':
        for param in resnet.parameters():
            param.requires_grad = False
    resnet.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(num_feats, num_classes))
    return resnet.to(device)

def head_params(model):
    if hasattr(model,'fc'): 
        return list(model.fc.parameters())
    return list(model.head.parameters())

def build_vit(mode, device, dropout=0.0, pretrained=True, num_classes=3, img_size=128):
    vit = timm.create_model('vit_base_patch16_224',pretrained=pretrained, num_classes=num_classes, img_size=img_size, drop_rate=dropout)
    if mode=='feature_extraction':
        for param in vit.parameters():
            param.requires_grad = False
        for param in head_params(vit):
            param.requires_grad = True
    return vit.to(device)

def count_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, sum(p.numel() for p in model.parameters())

def make_optimizer(model, head_lr, backbone_lr=None, weight_decay=1e-4):
    head_ps = head_params(model)
    groups = [{'params': head_ps, 'lr': head_lr}]
    if backbone_lr:
        groups.append({'params': [p for n, p in model.named_parameters() if p not in head_ps],
                       'lr': backbone_lr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)
