"""Load a trained checkpoint and get predictions for a whole split. Used by sessions 7-13."""
import numpy as np
import torch
from src.model import build_resnet

def load_model(ckpt_path, mode, device):
    """Rebuild the architecture, then load the saved weights. Dropout only matters during training."""
    model = build_resnet(mode, device, pretrained=False)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)['model_state_dict']
    model.load_state_dict(state)
    return model.eval()

@torch.no_grad()
def predict_all(model, loader, device):
    """Row i of the result matches loader.dataset.df.iloc[i] (eval loaders don't shuffle)."""
    model.eval()
    probs = []
    y_true = []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(device)), dim=1).cpu())
        y_true.extend(y.tolist())
    probs = torch.cat(probs).numpy()
    return {'probs': probs, 'y_true': np.array(y_true), 'y_pred': probs.argmax(1)}
