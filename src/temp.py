from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, JpegImagePlugin

from src.config import RESULTS_DIR, FIGURE_DIR, SEED, SOURCE_ROOTS
from src.preprocess.common import (
    list_source_images,
)
import hashlib

AUDIT_DIR = RESULTS_DIR/'audit'
AUDIT_N = 200
AUDIT_SOURCES = ("gan", "sd", "adm", "glide")
ROLES = ("fake", "real")

def seed_from_string(text, base_seed):
    digest = hashlib.sha256(f"{base_seed}:{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")%(2 ** 32)

# ---- IJG (libjpeg) quality <-> quantization table -------------------------
# JPEG spec Annex K luminance table (the table libjpeg scales by quality).
_STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
])
STD_LUMA_SUM = int(_STD_LUMA.sum())


def _ijg_table(q: int, cap: int = 255) -> np.ndarray:
    """Luminance table libjpeg produces at quality q (1..100)."""
    scale = 5000 // q if q < 50 else 200 - 2 * q
    return np.clip((_STD_LUMA * scale + 50) // 100, 1, cap)


# exact table for every q, 8-bit (baseline) and 16-bit capped variants
_TABLES = {cap: {q: _ijg_table(q, cap) for q in range(1, 101)} for cap in (255, 32767)}
_SUMS = {cap: np.array([_TABLES[cap][q].sum() for q in range(1, 101)]) for cap in _TABLES}

EXT_TO_FORMAT = {
    ".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".bmp": "BMP",
    ".webp": "WEBP", ".tif": "TIFF", ".tiff": "TIFF",
}
ALPHA_MODES = {"RGBA", "LA", "PA", "RGBa", "La"}
SAMPLING_NAMES = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0", -1: "other"}

AUDIT_COLUMNS = [
    "group", "group_size", "source", "role", "basename", "ext",
    "pil_format", "mode", "width", "height", "file_bytes",
    "bits_per_pixel", "ext_mismatch",
    "has_alpha", "alpha_all_opaque",
    "has_exif", "has_icc", "info_keys",
    "q0_sum", "q1_sum", "jpeg_quality_est", "matches_ijg",
    "subsampling", "progressive",
    "error",
]


def _first_table(qtable):
    """Accept a list/array of 64 values, or Pillow's {id: table} dict (take id 0)."""
    if qtable is None:
        return None
    if isinstance(qtable, dict):
        if not qtable:
            return None
        qtable = qtable[sorted(qtable)[0]]
    arr = np.asarray(list(qtable), dtype=np.int64)
    return arr if arr.size == 64 else None


def _closest_quality(table: np.ndarray):
    """(q, cap, exact_match) of the IJG table closest to `table` (by table sum)."""
    s = int(table.sum())
    best = None
    for cap in (255, 32767):
        d = np.abs(_SUMS[cap] - s)
        i = int(d.argmin())
        if best is None or d[i] < best[0]:
            best = (int(d[i]), i + 1, cap)
    _, q, cap = best
    exact = bool(np.array_equal(np.sort(table), np.sort(_TABLES[cap][q])))
    return q, cap, exact


def estimate_jpeg_quality(qtable):
    """Estimate IJG quality (1..100) from a luminance quantization table.

    Compare the table sum with the standard Annex-K luminance sum; that ratio is
    the libjpeg scale factor (scale ~= 100 * sum/STD_LUMA_SUM), and the scale maps
    back to quality (q = (200 - scale)/2 if scale <= 100 else 5000/scale).
    Rounding and clamping to [1, 255] make the closed form slightly inexact, so
    we invert exactly: precompute the table sum for q = 1..100 and return the q
    whose sum is closest. Returns None for non-JPEGs (no table).
    """
    table = _first_table(qtable)
    if table is None:
        return None
    return _closest_quality(table)[0]


def sample_without_replacement(items, n, seed):
    if len(items)<n:
        raise ValueError(f"Number of items={len(items)} less than n={n}.")
    idxs = np.random.default_rng(seed).choice(len(items),n,replace=False)
    return [items[i] for i in sorted(idxs)]


def audit_one_image(path, source_key, role):
    """Open one file WITHOUT converting and return a flat dict of its properties."""
    path = Path(path)
    row = {c: None for c in AUDIT_COLUMNS}
    row.update(source=source_key, role=role, basename=path.name, ext=path.suffix.lower())
    try:
        row["file_bytes"] = path.stat().st_size
        im = Image.open(path)
    except Exception as e:  # unreadable / not an image
        row["error"] = f"{type(e).__name__}: {e}"
        return row

    try:
        fmt = im.format
        row.update(pil_format=fmt, mode=im.mode, width=im.size[0], height=im.size[1])
        norm_fmt = "JPEG" if fmt == "MPO" else fmt  # MPO is a JPEG container
        w, h = im.size
        if row["file_bytes"] is not None and w * h > 0:
            row["bits_per_pixel"] = row["file_bytes"] * 8 / (w * h)
        expected = EXT_TO_FORMAT.get(row["ext"])
        row["ext_mismatch"] = None if expected is None else (expected != norm_fmt)

        # JPEG header facts (available before decoding)
        if norm_fmt == "JPEG":
            qt = getattr(im, "quantization", None) or {}
            keys = sorted(qt)
            sums = [int(sum(qt[k])) for k in keys[:2]]
            row["q0_sum"] = sums[0] if len(sums) > 0 else None
            row["q1_sum"] = sums[1] if len(sums) > 1 else None
            table = _first_table(qt)
            if table is not None:
                q, _, exact = _closest_quality(table)
                row["jpeg_quality_est"] = q
                row["matches_ijg"] = exact
            try:
                if im.mode == "L":
                    row["subsampling"] = "gray"
                else:
                    row["subsampling"] = SAMPLING_NAMES.get(
                        JpegImagePlugin.get_sampling(im), "other")
            except Exception:
                row["subsampling"] = "other"
            row["progressive"] = bool(im.info.get("progressive") or im.info.get("progression"))

        # Final full decode: catches truncated / corrupt files.
        try:
            im.load()
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
            return row

        # Metadata is only complete after load (e.g. PNG text chunks, late EXIF).
        info = dict(im.info)
        try:
            row["has_exif"] = bool(len(im.getexif())) or bool(info.get("exif"))
        except Exception:
            row["has_exif"] = bool(info.get("exif"))
        row["has_icc"] = bool(info.get("icc_profile"))
        row["info_keys"] = "|".join(sorted(k for k in info if k not in ("exif", "icc_profile")))

        has_alpha = im.mode in ALPHA_MODES or "transparency" in info
        row["has_alpha"] = has_alpha
        if has_alpha:
            try:
                row["alpha_all_opaque"] = bool(
                    im.convert("RGBA").getchannel("A").getextrema()[0] == 255)
            except Exception:
                row["alpha_all_opaque"] = None
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
    finally:
        im.close()
    return row


def run_audit(n_per_group: int = AUDIT_N, seed: int = SEED) -> pd.DataFrame:
    """Audit up to n_per_group random images from each of the 8 groups."""
    rows = []
    for source_key in AUDIT_SOURCES:
        for role in ROLES:
            group = f"{source_key}_{role}"
            try:
                items = list_source_images(source_key, role)
            except FileNotFoundError as e:
                print(f"[skip] {group}: folder not found ({e})")
                continue
            if not items:
                print(f"[skip] {group}: no images found")
                continue
            n = min(n_per_group, len(items))
            picked = sample_without_replacement(items, n, seed_from_string(group, seed))
            print(f"[audit] {group}: {n} of {len(items)} images")
            for p in picked:
                r = audit_one_image(p, source_key, role)
                r["group"] = group
                r["group_size"] = len(items)
                rows.append(r)
    df = pd.DataFrame(rows, columns=AUDIT_COLUMNS)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(AUDIT_DIR / "audit_raw.csv", index=False)
    print(f"[audit] wrote {AUDIT_DIR / 'audit_raw.csv'} ({len(df)} rows, "
          f"{int(df['error'].notna().sum())} errors)")
    return df


def _to_float_bool(v):
    """bool / None / 'True' / 'False' -> 1.0 / 0.0 / NaN (robust to CSV round-trips)."""
    if isinstance(v, (bool, np.bool_)):
        return float(v)
    if isinstance(v, str):
        t = v.strip().lower()
        return 1.0 if t == "true" else 0.0 if t == "false" else np.nan
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    try:
        return float(v != 0)
    except Exception:
        return np.nan


def summarize_audit(df: pd.DataFrame) -> pd.DataFrame:
    """One row per group: counts, dimensions, categorical mix, compression."""
    df = df.copy()
    for c in ("has_alpha", "alpha_all_opaque", "has_exif", "has_icc",
              "ext_mismatch", "matches_ijg", "progressive"):
        df[c] = df[c].map(_to_float_bool)
    for c in ("width", "height", "bits_per_pixel", "jpeg_quality_est"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    all_formats = sorted(df["pil_format"].dropna().unique())
    all_exts = sorted(df["ext"].dropna().unique())
    all_modes = sorted(df["mode"].dropna().unique())
    all_sub = sorted(df["subsampling"].dropna().unique())

    out = []
    for group, g in df.groupby("group", sort=False):
        ok = g[g["width"].notna() & g["height"].notna()]  # rows that opened
        n_ok = max(len(ok), 1)
        w, h = ok["width"], ok["height"]
        min_side = np.minimum(w, h)
        r = {
            "group": group,
            "source": g["source"].iloc[0],
            "role": g["role"].iloc[0],
            "group_size": g["group_size"].iloc[0] if "group_size" in g else np.nan,
            "n_images": len(g),
            "n_errors": int(g["error"].notna().sum()),
            "width_min": w.min(), "width_median": w.median(), "width_max": w.max(),
            "height_min": h.min(), "height_median": h.median(), "height_max": h.max(),
            "share_square": float((w == h).mean()) if len(ok) else np.nan,
            "share_min_side_lt_128": float((min_side < 128).mean()) if len(ok) else np.nan,
            "share_min_side_lt_224": float((min_side < 224).mean()) if len(ok) else np.nan,
            "share_min_side_lt_256": float((min_side < 256).mean()) if len(ok) else np.nan,
        }
        for f in all_formats:
            r[f"format_{f}"] = float((ok["pil_format"] == f).sum() / n_ok)
        for e in all_exts:
            r[f"ext_{e.lstrip('.')}"] = float((ok["ext"] == e).sum() / n_ok)
        for m in all_modes:
            r[f"mode_{m}"] = float((ok["mode"] == m).sum() / n_ok)
        r["alpha_share"] = ok["has_alpha"].mean()
        r["alpha_all_opaque_share"] = ok["alpha_all_opaque"].mean()  # among images with alpha
        r["exif_share"] = ok["has_exif"].mean()
        r["icc_share"] = ok["has_icc"].mean()
        r["ext_mismatch_share"] = ok["ext_mismatch"].mean()
        r["bpp_median"] = ok["bits_per_pixel"].median()

        jq = ok["jpeg_quality_est"].dropna()
        r["n_jpeg"] = int(len(jq))
        for name, qv in (("min", 0), ("p25", .25), ("p50", .5), ("p75", .75), ("max", 1)):
            r[f"jpeg_q_{name}"] = jq.quantile(qv) if len(jq) else np.nan
        r["ijg_match_share"] = ok.loc[jq.index, "matches_ijg"].mean() if len(jq) else np.nan
        r["progressive_share"] = ok.loc[jq.index, "progressive"].mean() if len(jq) else np.nan
        sub = ok["subsampling"].value_counts()
        for s in all_sub:
            r[f"subsampling_{s}"] = int(sub.get(s, 0))
        out.append(r)

    summary = pd.DataFrame(out).round(4)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(AUDIT_DIR / "audit_summary.csv", index=False)
    print(f"[audit] wrote {AUDIT_DIR / 'audit_summary.csv'}")
    return summary


# colours: categorical slots 1-4 (blue, orange, aqua, yellow); role colours for the grid
_SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
_ROLE_COLOR = {"real": "#257de0", "fake": "#f47230"}
_INK, _MUTED, _GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=_MUTED, labelsize=8)
    ax.grid(True, color=_GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_audit(df: pd.DataFrame, show: bool = False):
    """Save (1) JPEG-quality histogram of the reals, (2) width-vs-height per group."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for c in ("width", "height", "jpeg_quality_est"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # 1) JPEG quality of reals
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor="white")
    _style(ax)
    reals = df[(df["role"] == "real") & df["jpeg_quality_est"].notna()]
    if reals.empty:
        ax.text(0.5, 0.5, "No JPEG reals in the audit sample", ha="center", va="center",
                color=_MUTED, transform=ax.transAxes)
    else:
        bins = np.arange(0, 105, 5)
        for i, (grp, g) in enumerate(reals.groupby("group", sort=False)):
            ax.hist(g["jpeg_quality_est"], bins=bins, histtype="stepfilled", alpha=0.12,
                    color=_SERIES[i % 4], linewidth=0)
            ax.hist(g["jpeg_quality_est"], bins=bins, histtype="step", linewidth=2,
                    color=_SERIES[i % 4], label=f"{grp} (n={len(g)})")
        ax.set_xlim(0, 100)
        ax.legend(frameon=False, fontsize=8, labelcolor=_INK)
    ax.set_xlabel("estimated JPEG quality (IJG scale)", color=_MUTED, fontsize=9)
    ax.set_ylabel("images", color=_MUTED, fontsize=9)
    ax.set_title("JPEG quality of real images", loc="left", color=_INK, fontsize=11)
    fig.tight_layout()
    p1 = FIGURE_DIR / "jpeg_quality_reals.png"
    fig.savefig(p1, dpi=150, facecolor="white")
    if show:
        plt.show()
    plt.close(fig)

    # 2) width vs height per group
    groups = [g for g in df["group"].dropna().unique()]
    ncols = 4
    nrows = max(1, int(np.ceil(len(groups) / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.1 * nrows),
                             sharex=True, sharey=True, squeeze=False, facecolor="white")
    d = df[["width", "height"]].dropna()
    hi = float(max(d.max().max() if len(d) else 256, 256)) * 1.05
    for ax, grp in zip(axes.ravel(), groups):
        _style(ax)
        g = df[df["group"] == grp].dropna(subset=["width", "height"])
        role = g["role"].iloc[0] if len(g) else "fake"
        ax.plot([0, hi], [0, hi], color="#bbbbbb", lw=0.8, zorder=1)           # y = x
        for v in (128, 224):                                                    # candidate crops
            ax.axvline(v, color="#999999", lw=0.8, ls="--", zorder=1)
            ax.axhline(v, color="#999999", lw=0.8, ls="--", zorder=1)
        ax.scatter(g["width"], g["height"], s=14, color=_ROLE_COLOR.get(role, _SERIES[0]),
                   alpha=0.6, edgecolors="white", linewidths=0.4, zorder=2)
        n_unique = g[["width", "height"]].drop_duplicates().shape[0]
        ax.set_title(f"{grp}\nn={len(g)}, {n_unique} unique sizes", loc="left",
                     color=_INK, fontsize=9)
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
    for ax in axes.ravel()[len(groups):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("width (px)", color=_MUTED, fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("height (px)", color=_MUTED, fontsize=8)
    fig.suptitle("Native image size per group (dashed: 128 and 224 px; blue = real, orange = fake)",
                 x=0.01, ha="left", color=_INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p2 = FIGURE_DIR / "width_vs_height_by_group.png"
    fig.savefig(p2, dpi=150, facecolor="white")
    if show:
        plt.show()
    plt.close(fig)
    print(f"[audit] wrote {p1}\n[audit] wrote {p2}")
    return p1, p2


def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0] if __doc__ else None)
    ap.add_argument("--n", type=int, default=AUDIT_N, help="images per group")
    ap.add_argument("--seed", type=int, default=SEED)
    args, _ = ap.parse_known_args(argv)

    df = run_audit(args.n, args.seed)
    if df.empty:
        print("No images audited. Check SOURCE_ROOTS in src/settings.py.")
        return
    summary = summarize_audit(df)
    plot_audit(df)
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(summary.set_index("group").T)


if __name__ == "__main__":
    main()
