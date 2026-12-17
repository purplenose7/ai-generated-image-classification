
import numpy as np
import pandas as pd
import os 
from src.preprocess.common import list_source_images, make_neutral_ids, write_manifest
from PIL import Image, UnidentifiedImageError
import argparse
from pathlib import Path
from sklearn.model_selection import train_test_split
from src.config import SEED, MODEL_INPUT_SIZE, VAL_RATIO, TEST_RATIO, ID_SPEC, OOD_SPEC, SELECTION_CSV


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

OUT_COLS = ['img_id', 'filepath', 'orig_basename', 'min_side', 'class_name', 'class_idx', 'generator', 'split', 'is_ood']

def add_min_side(df):
    df = df.copy()
    df['orig_basename'] = df.filepath.map(lambda p: Path(p).name)
    df['min_side'] = [min(Image.open(p).size) for p in df.filepath]      # reads the header only
    return df

def drop_small(df):
    small = df.min_side < MODEL_INPUT_SIZE
    print('dropped (smaller than the crop):', df[small].groupby(['generator', 'is_ood']).size().to_dict())
    return df[~small]

def trim_to_spec(df):
    """If you sampled a few extra to survive drop_small, cut every (generator, is_ood) group back to its target."""
    want = {(g, False): n for *_, g, n in ID_SPEC} | {(g, True): n for *_, g, n in OOD_SPEC}
    parts = [d.sample(min(len(d), want[k]), random_state=SEED) for k, d in df.groupby(['generator', 'is_ood'])]
    return pd.concat(parts, ignore_index=True)

def assign_splits(df):
    """Stratify on generator, so every split has the same mix of nature/biggan/sd14/adm. OOD rows get split='ood'."""
    id_df = df[~df.is_ood]
    train_val, test = train_test_split(id_df, test_size=TEST_RATIO, stratify=id_df.generator, random_state=SEED)
    train, val = train_test_split(train_val, test_size=VAL_RATIO / (1 - TEST_RATIO),
                                  stratify=train_val.generator, random_state=SEED)
    df['split'] = 'ood'
    for name, part in [('train', train), ('val', val), ('test', test)]:
        df.loc[part.index, 'split'] = name
    return df

def check_selection(df):
    assert df.filepath.is_unique, 'the same file was selected twice'
    assert df.groupby('orig_basename').split.nunique().max() == 1, 'same basename sits in two splits'
    print(pd.crosstab(df.generator, df.split))

def finish_selection(raw):
    df = trim_to_spec(drop_small(add_min_side(raw))).reset_index(drop=True)
    df = assign_splits(df)
    df['img_id'] = make_neutral_ids(len(df))           # random order -> the number says nothing about class
    check_selection(df)
    return df[OUT_COLS + [c for c in df.columns if c not in OUT_COLS]]

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    write_manifest(finish_selection(pd.read_csv(a.raw)), SELECTION_CSV, OUT_COLS, a.overwrite)
    print('wrote', SELECTION_CSV)
