"""
Create realistic test images: real photos with AI face pasted in.
No external deps - just PIL composite + mask generation.

Usage: python make_composite.py
Creates:
  test_images_real/composite/
    composite_00.jpg   - real photo with AI face pasted
    mask_00.png        - white where AI face is (for mask-aware mode)
"""
import os
from PIL import Image, ImageDraw, ImageFilter

REAL_DIR = 'test_images_real/real'
AI_DIR = 'test_images'
OUT_DIR = 'test_images_real/composite'
os.makedirs(OUT_DIR, exist_ok=True)

real_files = sorted([f for f in os.listdir(REAL_DIR) if f.endswith('.jpg')])
ai_files = sorted([f for f in os.listdir(AI_DIR) if f.startswith('ai_face') and f.endswith('.jpg')])

print(f'{len(real_files)} real photos, {len(ai_files)} AI faces\n')

for i, (real_f, ai_f) in enumerate(zip(real_files, ai_files)):
    real_path = os.path.join(REAL_DIR, real_f)
    ai_path = os.path.join(AI_DIR, ai_f)
    comp_name = f'composite_{i:02d}.jpg'
    mask_name = f'mask_{i:02d}.png'
    comp_path = os.path.join(OUT_DIR, comp_name)
    mask_path = os.path.join(OUT_DIR, mask_name)

    if os.path.exists(comp_path) and os.path.exists(mask_path):
        print(f'  {comp_name} (cached)')
        continue

    real_img = Image.open(real_path).convert('RGB')
    ai_img = Image.open(ai_path).convert('RGB')

    # Resize AI face to ~20% of image width, center-ish
    rw, rh = real_img.size
    face_w = rw // 5
    face_h = int(face_w * ai_img.size[1] / ai_img.size[0])
    ai_small = ai_img.resize((face_w, face_h), Image.LANCZOS)

    # Paste at upper-center (where a face would be in a portrait)
    x = (rw - face_w) // 2
    y = rh // 6

    # Create composite
    comp = real_img.copy()
    comp.paste(ai_small, (x, y))
    comp.save(comp_path, quality=95)

    # Create mask: white rectangle where AI face is, slightly feathered
    mask = Image.new('L', (rw, rh), 0)
    draw = ImageDraw.Draw(mask)
    # slightly larger than pasted area to catch edges
    pad = 4
    draw.rectangle([x-pad, y-pad, x+face_w+pad, y+face_h+pad], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=2))  # feather
    mask.save(mask_path)

    print(f'  {comp_name}  face at ({x},{y}) size {face_w}x{face_h}')
    print(f'  {mask_name}')

print(f'\nDone. {min(len(real_files), len(ai_files))} composites in {OUT_DIR}/')