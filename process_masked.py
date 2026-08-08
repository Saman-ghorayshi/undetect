"""
Run mask-aware pipeline on composites, then re-score.
"""
import os, sys, glob, csv
sys.path.insert(0, os.getcwd())

from PIL import Image
from undetect import process_image, load_image

COMPOSITE_DIR = 'test_images_real/composite'
OUT_DIR = 'test_images_real/processed'
os.makedirs(OUT_DIR, exist_ok=True)

composite_files = sorted(glob.glob(os.path.join(COMPOSITE_DIR, 'composite_*.jpg')))
mask_files = {os.path.splitext(os.path.basename(f))[0].replace('mask_', ''): f
              for f in glob.glob(os.path.join(COMPOSITE_DIR, 'mask_*.png'))}

print(f'{len(composite_files)} composites, {len(mask_files)} masks\n')

for comp_path in composite_files:
    fname = os.path.basename(comp_path)
    idx = fname.replace('composite_', '').replace('.jpg', '')
    mask_path = mask_files.get(idx)

    if not mask_path:
        print(f'  {fname}: no mask, skipping')
        continue

    print(f'  {fname} with {os.path.basename(mask_path)}...')
    img = load_image(comp_path)
    mask = Image.open(mask_path).convert('L')

    # Run mask-aware pipeline - use 'medium' strength
    out = process_image(img, strength='medium', mask=mask)

    out_path = os.path.join(OUT_DIR, fname)
    out.save(out_path, quality=95)
    print(f'    -> {out_path}')

print(f'\nDone. Processed images in {OUT_DIR}/')