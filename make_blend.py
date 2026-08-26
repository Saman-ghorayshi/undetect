"""
Phase 2+3: human-grade composites.

make_blend(real, ai, x, y, size):
  1. elliptical feathered alpha mask (no hard rectangle)
  2. color transfer: match AI face mean/std per-channel to the
     destination region of the real photo
  3. noise match: estimate background sigma via Laplacian, add
     gaussian grain to the pasted patch before blending

Usage: python make_blend.py   -> test_images_real/blended/
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

REAL_DIR = 'test_images_real/real'
AI_FILES = ['test_images/ai_face_2.jpg', 'test_images/ai_face_3.jpg']
OUT = 'test_images_real/blended'
os.makedirs(OUT, exist_ok=True)

FACE_PCT = 50  # under the 70% detector threshold with margin


def bg_sigma(arr):
    """Noise std estimate: median abs high-pass response (robust to edges)."""
    g = arr.mean(axis=2) if arr.ndim == 3 else arr.astype(float)
    hp = g - np.convolve(g.ravel(), [0.25, 0.5, 0.25], 'same').reshape(g.shape)
    return float(np.median(np.abs(hp)) * 1.4826 / 0.5)  # MAD->sigma, kernel gain


def color_transfer(patch, target_region):
    """Match patch channel mean/std to the region it lands on."""
    out = patch.astype(np.float64).copy()
    for c in range(3):
        p, t = out[..., c], target_region[..., c].astype(np.float64)
        ps, pt = p.std(), max(t.std(), 1.0)
        out[..., c] = (p - p.mean()) * (pt / ps) + t.mean()
    return np.clip(out, 0, 255)


def elliptical_mask(size_wh, feather):
    w, h = size_wh
    m = Image.new('L', (w, h), 0)
    ImageDraw.Draw(m).ellipse([4, 4, w - 5, h - 5], fill=255)
    return m.filter(ImageFilter.GaussianBlur(feather))


def make_blend(real_img, ai_img, pct=FACE_PCT):
    rw, rh = real_img.size
    fw = rw * pct // 100
    fh = int(fw * ai_img.size[1] / ai_img.size[0])
    small = ai_img.resize((fw, fh), Image.LANCZOS)

    x = (rw - fw) // 2
    y = rh // 6

    real_np = np.asarray(real_img, dtype=np.float64)
    dest = real_np[y:y + fh, x:x + fw]

    # color transfer onto destination stats
    patch = color_transfer(np.asarray(small), dest)

    # noise match: add background-matched grain
    s = bg_sigma(real_np)
    rng = np.random.default_rng(7)
    if s > 1.0:
        patch = patch + rng.normal(0, s, patch.shape)

    # blend with feathered ellipse
    mask = np.asarray(elliptical_mask((fw, fh), feather=max(fw, fh) // 12),
                      dtype=np.float64)[..., None] / 255.0
    comp = real_np.copy()
    comp[y:y + fh, x:x + fw] = dest * (1 - mask) + patch * mask
    return Image.fromarray(comp.astype(np.uint8)), (x, y, fw, fh)


if __name__ == '__main__':
    reals = sorted(f for f in os.listdir(REAL_DIR) if f.endswith('.jpg'))
    for i, rf in enumerate(reals[:len(AI_FILES)]):
        real = Image.open(os.path.join(REAL_DIR, rf)).convert('RGB')
        ai = Image.open(AI_FILES[i % len(AI_FILES)]).convert('RGB')
        img, box = make_blend(real, ai)
        name = f'blend_{i:02d}.jpg'
        path = os.path.join(OUT, name)
        img.save(path, quality=95)
        print(f'{name} <- {rf} + {os.path.basename(AI_FILES[i % len(AI_FILES)])}'
              f'  box={box}')
    print('done')
