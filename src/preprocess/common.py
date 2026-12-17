from pathlib import Path
import io
import numpy as np
import pandas as pd
import hashlib
from PIL import Image
from src.config import IMAGE_EXTS, SOURCE_ROOTS, SEED, MODEL_INPUT_SIZE, JPEG_ALIGN, AUDIT_RAW_CSV

def list_images(folder):
    folder = Path(folder)
    return sorted([file for file in folder.iterdir() if file.is_file() and file.suffix.lower() in IMAGE_EXTS])

def list_source_images(source, real):
    img_paths = []
    for split in ['train','val']:
        src_path = SOURCE_ROOTS[source]/split/real
        if not(src_path.is_dir()):
            print(f"WARNING: {src_path} does not exist. Skipping.")
            continue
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
    df = pd.read_csv(path, dtype={'img_id': str})      # keep leading zeros of img_id
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return df

SUB_CODE = {'4:4:4': 0, '4:2:2': 1, '4:2:0': 2}    # PIL's `subsampling=` argument

def load_rgb(path):
    """Open an image -> (RGB image, original file format)."""
    im = Image.open(path)
    fmt = im.format                  # read it before convert(), afterwards it is None
    im.load()
    return im.convert('RGB'), fmt

def jpeg_roundtrip(im, quality, subsampling):
    """Compress to JPEG in memory and decode again."""
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=int(quality), subsampling=int(subsampling))
    buf.seek(0)
    return Image.open(buf).convert('RGB')

def load_jpeg_pool(audit_csv=AUDIT_RAW_CSV):
    """List of (quality, subsampling) pairs measured on real photos in the audit."""
    a = pd.read_csv(audit_csv)
    a = a[(a.role == 'real') & a.jpeg_quality_est.notna() & a.subsampling.isin(SUB_CODE)]   # real photos only
    return list(zip(a.jpeg_quality_est.astype(int).tolist(), a.subsampling.map(SUB_CODE).tolist()))   # plain ints: cheap to send to workers

def draw_jpeg_params(img_id, pool):
    """Same img_id -> same (quality, subsampling), on every run."""
    rng = np.random.default_rng(seed_from_string(img_id, SEED))
    return pool[rng.integers(len(pool))]

def crop_box(w, h, size=MODEL_INPUT_SIZE, align=JPEG_ALIGN):
    """Centre crop, offsets rounded down to a multiple of `align` (keeps the JPEG block grid in phase)."""
    left = ((w - size) // 2) // align * align
    top = ((h - size) // 2) // align * align
    return left, top, left + size, top + size
