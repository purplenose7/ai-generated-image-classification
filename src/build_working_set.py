"""Session 3: pick the images and assign splits -> manifests/selection_v2.csv
Usage: python -m src.build_working_set [--overwrite]"""
import argparse
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from src.preprocess.common import list_source_images, make_neutral_ids, write_manifest
from src.config import (SEED, MODEL_INPUT_SIZE, VAL_RATIO, TEST_RATIO, ID_SPEC, OOD_SPEC,
                        SOURCE_ROOTS, CLASS_TO_IDX, SELECTION_CSV)

OUT_COLS = ['img_id', 'filepath', 'orig_basename', 'class_name', 'class_idx', 'generator', 'split', 'is_ood']

def _is_ok(p):
    """Readable, and big enough for the crop (reads the header only)."""
    try:
        with Image.open(p) as img:
            w, h = img.size
        return min(w, h) >= MODEL_INPUT_SIZE
    except (UnidentifiedImageError, OSError, ValueError):
        return False

def sample_eligible(items, n, rng):
    """Walk a random order of `items` (no repeats) and keep the first n that pass _is_ok."""
    out = []
    for i in rng.permutation(len(items)):
        if len(out) >= n:
            break
        if _is_ok(items[i]):
            out.append(items[i])
    if len(out) < n:
        raise ValueError(f"{len(out)} valid items is less than n={n}")
    return out

def select_group(spec, seed, offset=0, exclude=frozenset()):
    """One table for a list of (source, folder, class_name, generator, n). `exclude` = basenames not allowed."""
    rows = []
    for i, (source, folder, class_name, generator, n) in enumerate(spec):
        rng = np.random.default_rng([seed, offset + i])        # own random stream per source
        items = [p for p in list_source_images(source, folder) if p.name not in exclude]
        for path in sample_eligible(items, n, rng):
            rel = path.relative_to(SOURCE_ROOTS[source])
            rows.append({'filepath': path, 'source': source, 'orig_split': rel.parts[0], 'orig_rel_path': str(rel),
                         'orig_basename': rel.name, 'class_name': class_name,
                         'class_idx': CLASS_TO_IDX[class_name], 'generator': generator})
    df = pd.DataFrame(rows)
    assert df.class_name.value_counts().nunique() == 1, 'classes are not balanced'
    assert df.orig_basename.is_unique, 'duplicate basenames'
    return df

def build_selection(spec, ood_spec, seed):
    df = select_group(spec, seed)
    ood = select_group(ood_spec, seed, offset=len(spec), exclude=set(df.orig_basename))   # OOD never reuses an ID image
    df['is_ood'], ood['is_ood'] = False, True
    return pd.concat([df, ood], ignore_index=True)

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

def finish_selection(df):
    df = assign_splits(df)
    df['img_id'] = make_neutral_ids(len(df))           # random order -> the number says nothing about class
    check_selection(df)
    return df[OUT_COLS + [c for c in df.columns if c not in OUT_COLS]]

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    write_manifest(finish_selection(build_selection(ID_SPEC, OOD_SPEC, SEED)), SELECTION_CSV, OUT_COLS, a.overwrite)
    print('wrote', SELECTION_CSV)
