import numpy as np
import pandas as pd
import os 
from config.settings import CLASS_TO_IDX, MODEL_INPUT_SIZE, SEED
from src.preprocess.common import list_source_images
from PIL import Image, UnidentifiedImageError

set_global_seed(SEED)

def _is_ok(p):
    try:
        with Image.open(p) as img:
            w, h = img.size
        return min(w, h) >= MODEL_INPUT_SIZE
    except (UnidentifiedImageError, OSError, ValueError):
        return False    

def sample_eligible(items, n, rng):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(items), replace=False)
    out = []
    for i in perm:
        if len(out)>=n:
            break
        if _is_ok(items[i]):
             out.append(items[i])
    if len(out)<n:
        raise ValueError(f"{len(out)} valid items is less than n={n}")
    return out


def build_selection(spec, ood_spec, seed, out_dir):
      rows = []
      for source_index, src in enumerate(spec):
        rng = np.random.default_rng([seed, source_index])
        root = Path(src[1])
        sampled = sample_eligible(list_source_images(src[0], src[1]), src[4], rng)
        for path in sampled:
          rel = Path(path).relative_to(root)
          rows.append({"filepath": path,"source": src[0],"orig_split": rel.parts[0],"orig_rel_path": str(rel),
                       "orig_basename": rel.name,"class_name": src[2],"class_idx": CLASS_TO_IDX[src[2]],"generator": src[3]})
    
      df = pd.DataFrame(rows)
      assert len(df["class_name"].value_counts().unique()) == 1 and not df.duplicated(["source", "orig_rel_path"]).any()
      assert df["orig_basename"].is_unique
      df.to_csv(out_dir/'manifest.csv', index=False)

      rows = []
      for source_index, src in enumerate(spec):
          rng = np.random.default_rng([seed, source_index])
          root = Path(src[1])
          sampled = sample_eligible(list_source_images(src[0], src[1]), src[4], rng)
          for path in sampled:
            rel = Path(path).relative_to(root)
            rows.append({"filepath": path,"source": src[0],"orig_split": rel.parts[0],"orig_rel_path": str(rel),
                         "orig_basename": rel.name,"class_name": src[2],"class_idx": CLASS_TO_IDX[src[2]],"generator": src[3]})
      
      ood_df = pd.DataFrame(rows)
      assert len(ood_df["class_name"].value_counts().unique()) == 1 and not ood_df.duplicated(["source", "orig_rel_path"]).any()
      assert ood_df["orig_basename"].is_unique
      is_disjoint = set(ood_df['orig_basename']).isdisjoint(df['orig_basename'])
      assert is_disjoint, "Overlapping basenames found!"
      ood_df.to_csv(out_dir/'ood_manifest.csv', index=False)
