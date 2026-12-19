import os
from pathlib import Path

SEED = 77
CLASS_NAMES = ['real','gan','diffusion']
CLASS_TO_IDX = {'real':0,'gan':1,'diffusion':2}
PROJECT_DIR = Path(__file__).resolve().parents[1]
MANIFEST_DIR = PROJECT_DIR/'manifests'
RESULTS_DIR = PROJECT_DIR/'results'
FIGURE_DIR = RESULTS_DIR/'figures'
CKPT_DIR = RESULTS_DIR/'checkpoints'
METRICS_DIR = RESULTS_DIR/'metrics'

def set_global_seed(seed):
    import torch
    import numpy as np
    import random
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): 
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


MODEL_INPUT_SIZE= 128
BATCH_SIZE = 64
SOURCE_ROOTS = {'gan':Path("/kaggle/input/datasets/vtphatt2/genimage-biggan/BigGAN/imagenet_ai_0419_biggan"),
                'sd':Path("/kaggle/input/datasets/vtphatt2/genimage-stable-diffusion-v1-4/GenImage/stable_diffusion_v_1_4"),
                'glide':Path("/kaggle/input/datasets/vtphatt2/genimage-glide/glide/imagenet_glide"),
                'adm':Path("/kaggle/input/datasets/vtphatt2/genimage-adm/GenImage/ADM/imagenet_ai_0508_adm")}
COUNTS = {'real':5000, 'gan':5000, 'sd':2500, 'adm':2500, 'ood_fake':1500, 'ood_real':1500}

IMAGENET_MEAN, IMAGENET_STD = (0.485,0.456,0.406), (0.229,0.224,0.225)

VAL_RATIO=0.15
TEST_RATIO=0.15
ON_KAGGLE = Path('/kaggle').exists()
DATA_V2_DIR = Path('/kaggle/working/data_v2') if ON_KAGGLE else PROJECT_DIR/'data'/'v2'
IMAGES_DIR = Path('/kaggle/input/datasets/navyalakhotia/ai-forensics-data-v2') if ON_KAGGLE else DATA_V2_DIR
IMAGE_EXTS = (".jpg", ".jpeg", ".png")

JPEG_ALIGN = 16
PNG_COMPRESS_LEVEL = 6
ID_SPEC = [('sd', 'nature', 'real', 'nature', 5000),
           ('gan', 'ai', 'gan','biggan', 5000),
           ('sd', 'ai', 'diffusion', 'sd14', 2500),
           ('adm', 'ai','diffusion', 'adm', 2500)]
OOD_SPEC =[('glide', 'ai', 'diffusion', 'glide', 1500),
           ('glide', 'nature', 'real','nature', 1500)]

SELECTION_CSV = MANIFEST_DIR/'selection_v2.csv'          
MANIFEST_CSV = MANIFEST_DIR/'manifest_v2.csv'            
AUDIT_RAW_CSV = RESULTS_DIR/'audit'/'audit_raw.csv'      
