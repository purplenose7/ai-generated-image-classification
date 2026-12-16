from pathlib import Path
import numpy as np
import hashlib
from src.config import IMAGE_EXTS, SOURCE_ROOTS, SEED

def list_images(folder):
    folder = Path(folder)
    return sorted([file for file in folder.iterdir() if file.is_file() and file.suffix.lower() in IMAGE_EXTS])

def list_source_images(source, real):
    img_paths = []
    for split in ['train','val']:
        src_path = SOURCE_ROOTS[source]/split/real
        if not(src_path.is_dir()):
            print(f"WARNING: {src_path} does not exist. Skipping.")
        img_paths.extend(list_images(src_path))
    return sorted(img_paths)

def sample_without_replacement(items, n, seed):
    if len(items)<n:
        raise ValueError(f"Number of items={len(items)} less than n={n}.")
    idxs = np.random.default_rng(seed).choice(len(items),n,replace=False)
    return [items[i] for i in sorted(idxs)]

def file_sha256(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()

def seed_from_string(text, base_seed):
    digest = hashlib.sha256(f"{base_seed}:{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")%(2 ** 32)

def make_neutral_ids(n):
    width = max(6, len(str(n - 1)))
    ids = np.random.default_rng(SEED).permutation(n)
    return [str(i).zfill(width) for i in ids]

def write_manifest(df, path, required_cols, overwrite=False):
    path = Path(path)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass overwrite=True to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

def read_manifest(path, required_cols):
    df = pd.read_csv(path)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return df
