"""Compute engineered visual features for every Pokémon image.

Output
    data/features.csv  one row per species (index: id), columns "<group>__<name>"

Feature groups (see common.FEATURE_GROUPS)
    color      hue histogram of chromatic pixels, chromatic fraction, saturation
               stats, circular mean hue, RGB means/stds
    intensity  grayscale histogram and brightness stats
    shape      silhouette descriptors from the alpha mask (aspect ratio, extent,
               solidity, eccentricity, circularity, Hu moments, ...)
    texture    uniform LBP histogram and interior edge density
    hog        histogram of oriented gradients on a 64x64 grayscale crop

All per-pixel statistics use only the Pokémon's pixels (alpha mask), never the
transparent background.

Usage
    python src/features.py
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from skimage import color, feature, measure, morphology, transform

from common import DATA, IMAGES, load_metadata

ALPHA_THRESH = 0.5     # pixels with alpha >= this belong to the Pokémon
HUE_BINS = 18          # 20 degrees per bin
INTENSITY_BINS = 8
CHROMA_SAT = 0.25      # a pixel counts as "colored" if saturation and value
CHROMA_VAL = 0.20      # are both above these cutoffs
TEXTURE_SIZE = 128
HOG_SIZE = 64


# ---------------------------------------------------------------------------
# Image preparation
# ---------------------------------------------------------------------------

def load_image(path):
    """RGB in [0, 1], alpha in [0, 1], and the boolean Pokémon mask."""
    arr = np.asarray(Image.open(path).convert("RGBA"), dtype=float) / 255.0
    rgb, alpha = arr[..., :3], arr[..., 3]
    return rgb, alpha, alpha >= ALPHA_THRESH


def composite_gray(rgb, alpha):
    """Grayscale image with the Pokémon composited onto a white background."""
    comp = rgb * alpha[..., None] + (1 - alpha[..., None])
    return color.rgb2gray(comp)


def crop_to_square(img, mask, fill):
    """Crop to the mask's bounding box, then pad to a centered square.

    This removes differences in how much empty canvas surrounds each artwork.
    """
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    img = img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = img.shape[:2]
    side = max(h, w)
    pad_h, pad_w = side - h, side - w
    pad = [(pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)]
    pad += [(0, 0)] * (img.ndim - 2)
    return np.pad(img, pad, constant_values=fill)


# ---------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------

def color_features(rgb, mask):
    px = rgb[mask]
    hsv = color.rgb2hsv(px[None])[0]
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    chromatic = (s >= CHROMA_SAT) & (v >= CHROMA_VAL)

    # Fraction of *all* Pokémon pixels falling in each hue bin (chromatic only),
    # so gray/white/black pixels don't get forced into a hue.
    hist, _ = np.histogram(h[chromatic], bins=HUE_BINS, range=(0, 1))
    feats = {f"hue_{i:02d}": c / len(px) for i, c in enumerate(hist)}

    # Hue is circular (red sits at both 0 and 1), so average it as an angle,
    # weighting each pixel by its saturation.
    angle = 2 * np.pi * h
    w = s / max(s.sum(), 1e-9)
    feats.update({
        "chromatic_frac": chromatic.mean(),
        "sat_mean": s.mean(),
        "sat_std": s.std(),
        "hue_cos": float((w * np.cos(angle)).sum()),
        "hue_sin": float((w * np.sin(angle)).sum()),
    })
    for i, ch in enumerate("rgb"):
        feats[f"{ch}_mean"] = px[:, i].mean()
        feats[f"{ch}_std"] = px[:, i].std()
    return feats


def intensity_features(rgb, mask):
    gray = color.rgb2gray(rgb[mask][None])[0]
    hist, _ = np.histogram(gray, bins=INTENSITY_BINS, range=(0, 1))
    feats = {f"gray_{i}": c / len(gray) for i, c in enumerate(hist)}
    feats.update({
        "gray_mean": gray.mean(),
        "gray_std": gray.std(),
        "dark_frac": (gray < 0.2).mean(),
        "light_frac": (gray > 0.8).mean(),
    })
    return feats


def shape_features(mask):
    # Treat the whole silhouette (possibly several pieces) as one region.
    props = measure.regionprops(mask.astype(np.uint8))[0]
    minr, minc, maxr, maxc = props.bbox
    height, width = maxr - minr, maxc - minc
    perimeter = max(props.perimeter, 1e-9)
    hu = props.moments_hu
    feats = {
        "log_aspect": np.log(height / width),
        "extent": props.extent,                 # area / bounding-box area
        "solidity": props.solidity,             # area / convex hull area
        "eccentricity": props.eccentricity,
        "axis_ratio": props.axis_minor_length / max(props.axis_major_length, 1e-9),
        "circularity": 4 * np.pi * props.area / perimeter ** 2,
        "roughness": perimeter / np.sqrt(props.area),
        "euler_number": props.euler_number,     # pieces minus holes
        "n_pieces": measure.label(mask).max(),
    }
    # Hu moments span many orders of magnitude; use a signed log scale.
    for i, m in enumerate(hu):
        feats[f"hu_{i}"] = -np.sign(m) * np.log10(abs(m) + 1e-30)
    return feats


def texture_features(gray_sq, mask_sq):
    gray = transform.resize(gray_sq, (TEXTURE_SIZE, TEXTURE_SIZE), anti_aliasing=True)
    mask = transform.resize(mask_sq.astype(float), (TEXTURE_SIZE, TEXTURE_SIZE)) >= 0.5

    lbp = feature.local_binary_pattern((gray * 255).astype(np.uint8), P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp[mask], bins=10, range=(0, 10))
    feats = {f"lbp_{i}": c / max(mask.sum(), 1) for i, c in enumerate(hist)}

    # Edges inside the body (outline excluded) measure surface detail.
    edges = feature.canny(gray, sigma=1.5)
    interior = ndimage.binary_erosion(mask, structure=morphology.disk(3))
    feats["interior_edge_density"] = edges[interior].mean() if interior.any() else 0.0
    return feats


def hog_features(gray_sq):
    gray = transform.resize(gray_sq, (HOG_SIZE, HOG_SIZE), anti_aliasing=True)
    vec = feature.hog(gray, orientations=9, pixels_per_cell=(8, 8),
                      cells_per_block=(2, 2), block_norm="L2-Hys")
    return {f"{i:04d}": v for i, v in enumerate(vec)}


# ---------------------------------------------------------------------------

def extract(pokemon_id):
    rgb, alpha, mask = load_image(IMAGES / f"{pokemon_id}.png")
    gray_sq = crop_to_square(composite_gray(rgb, alpha), mask, fill=1.0)
    mask_sq = crop_to_square(mask, mask, fill=False)

    row = {"id": pokemon_id}
    for group, feats in [
        ("color", color_features(rgb, mask)),
        ("intensity", intensity_features(rgb, mask)),
        ("shape", shape_features(mask)),
        ("texture", texture_features(gray_sq, mask_sq)),
        ("hog", hog_features(gray_sq)),
    ]:
        row.update({f"{group}__{k}": float(v) for k, v in feats.items()})
    return row


def main():
    ids = load_metadata()["id"].tolist()
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(extract, ids, chunksize=16))
    df = pd.DataFrame(rows).set_index("id")
    df.to_csv(DATA / "features.csv")

    counts = pd.Series([c.split("__")[0] for c in df.columns]).value_counts()
    print(f"wrote {df.shape[0]} rows x {df.shape[1]} features to {DATA / 'features.csv'}")
    print(counts.to_string())


if __name__ == "__main__":
    main()
