"""
sweep_composites: generate partial-edit composites at {2,5,12,25,50}% of real
image area, paired with binary mask PNGs for localization evaluation.

Uses the existing align_blend.align_blend (already does eye-align + Poisson
clone + grain re-injection). Passes target_fraction to control paste size.
"""
import os
import sys
import cv2
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from align_blend import align_blend  # noqa: E402

REAL_DIR = Path("data/real")
AI_DIR = Path("data/ai")
OUT_ROOT = Path("data/composites")
FRACTIONS = [0.02, 0.05, 0.12, 0.25, 0.50]


def main():
    reals = sorted(p for p in REAL_DIR.glob("*.jpg"))
    ais = sorted(p for p in AI_DIR.glob("*.jpg"))
    if not reals or not ais:
        print(f"need images: data/real has {len(reals)}, data/ai has {len(ais)}")
        return 1

    for frac in FRACTIONS:
        pct = int(frac * 100)
        out_dir = OUT_ROOT / f"comp_face_{pct}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, real_path in enumerate(reals):
            ai_path = ais[i % len(ais)]
            stem = f"comp_{pct}_{i:03d}"
            jpg_path = out_dir / f"{stem}.jpg"
            mask_path = out_dir / f"{stem}_mask.png"
            ok = align_blend(str(real_path), str(ai_path), str(jpg_path),
                             target_fraction=frac)
            if ok and mask_path.exists():
                continue
            # align_blend writes _mask.png next to jpg; rename for sweep layout
            src_mask = jpg_path.with_name(jpg_path.stem + "_mask.png")
            if src_mask.exists() and src_mask != mask_path:
                src_mask.rename(mask_path)

    print(f"done -> {OUT_ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
