from sklearn.metrics import f1_score,confusion_matrix
from src.config import CLASS_NAMES, CLASS_TO_IDX
import pandas as pd

def per_class_f1(y_true,y_pred,class_names):
    f1s = f1_score(y_true,y_pred,labels=range(len(class_names)),average=None)
    return dict(zip(class_names, f1s))          # dict, not zip: a zip can be read only once

def confusion(y_true,y_pred,num_classes):
    return confusion_matrix(y_true,y_pred,labels=list(range(num_classes)))

def accuracy_by_generator(generators, y_true, y_pred):
    ok = pd.Series([t == p for t, p in zip(y_true, y_pred)])
    return ok.groupby(pd.Series(list(generators))).mean().to_dict()

def ood_report(y_true, y_pred):
    """GLIDE set: fakes are labelled 'diffusion', reals 'real'. Takes the y_true/y_pred lists from trainer.evaluate."""
    t, p, real = pd.Series(y_true), pd.Series(y_pred), CLASS_TO_IDX['real']
    fakes, reals = p[t != real], p[t == real]
    return {'accuracy': float((t == p).mean()),
            'fake_predicted_as': {c: float((fakes == i).mean()) for i, c in enumerate(CLASS_NAMES)},
            'fooled_rate': float((fakes == real).mean()),         # GLIDE fakes called real
            'false_alarm_rate': float((reals != real).mean())}    # GLIDE reals called fake
