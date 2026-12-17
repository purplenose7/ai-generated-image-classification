"""Session 4: selection_v2.csv -> 128x128 PNGs + manifest_v2.csv.
process_one() gets a path and an id only -- never the class or the generator.
Usage: python -m src.preprocess.preprocess --limit 20      (dry run, writes to <out>/_dry)
       python -m src.preprocess.preprocess --workers 2     (full run)"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
from src.config import SEED, DATA_V2_DIR, SELECTION_CSV, MANIFEST_CSV, PNG_COMPRESS_LEVEL
from src.preprocess.common import (load_rgb, jpeg_roundtrip, load_jpeg_pool, draw_jpeg_params, crop_box,
                                   file_sha256, read_manifest, write_manifest)

SEL_COLS = ['img_id', 'filepath', 'class_idx', 'generator', 'split', 'is_ood']

def process_one(src, dst, img_id, pool):
    im, fmt = load_rgb(src)
    w, h = im.size
    q = sub = None
    if fmt not in ('JPEG', 'MPO'):                     # MPO = a JPEG container; PNG sources get the one JPEG pass the photos already had
        q, sub = draw_jpeg_params(img_id, pool)
        im = jpeg_roundtrip(im, q, sub)
    box = crop_box(w, h)
    arr = np.array(im.crop(box))
    Image.fromarray(arr).save(dst, 'PNG', compress_level=PNG_COMPRESS_LEVEL)   # fromarray: no metadata carried over
    return dict(native_w=w, native_h=h, jpeg_q=q, jpeg_sub=sub, crop_left=box[0], crop_top=box[1],
                out_sha256=file_sha256(dst))

def _work(job):
    try:
        return process_one(*job) | dict(kept=True, error='')
    except Exception as e:                             # one bad file must not kill the whole run
        return dict(kept=False, error=repr(e))

def run_preprocess(sel, out_dir, pool, workers):
    jobs = []
    for r in sel.itertuples():
        dst = out_dir / r.split / f'{r.img_id}.png'
        dst.parent.mkdir(parents=True, exist_ok=True)
        jobs.append((r.filepath, dst, r.img_id, pool))
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(_work, jobs, chunksize=64))
    out = pd.concat([sel.reset_index(drop=True), pd.DataFrame(results)], axis=1)
    out['out_rel_path'] = out.split + '/' + out.img_id + '.png'
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    sel, out_dir = read_manifest(SELECTION_CSV, SEL_COLS), DATA_V2_DIR
    if a.limit:
        sel, out_dir = sel.sample(a.limit, random_state=SEED), DATA_V2_DIR / '_dry'
    out = run_preprocess(sel, out_dir, load_jpeg_pool(), a.workers)
    print('kept:', out.kept.value_counts().to_dict(), '| first errors:', [e for e in out.error.unique() if e][:3])
    if not a.limit:
        write_manifest(out, MANIFEST_CSV, SEL_COLS + ['out_rel_path', 'kept'], a.overwrite)
        print('wrote', MANIFEST_CSV)

if __name__ == '__main__':
    main()
