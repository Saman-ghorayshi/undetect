"""Phase 1: size threshold. Paste ai_face_2 at 35/50/70% width onto real_00."""
import os
from PIL import Image, ImageDraw, ImageFilter

REAL = 'test_images_real/real/real_00.jpg'
AI = 'test_images/ai_face_2.jpg'
OUT = 'test_images_real/sizetest'
os.makedirs(OUT, exist_ok=True)

real = Image.open(REAL).convert('RGB')
ai = Image.open(AI).convert('RGB')
rw, rh = real.size

for pct in (35, 50, 70):
    face_w = rw * pct // 100
    face_h = int(face_w * ai.size[1] / ai.size[0])
    small = ai.resize((face_w, face_h), Image.LANCZOS)
    x = (rw - face_w) // 2
    y = rh // 6
    comp = real.copy()
    comp.paste(small, (x, y))
    p = os.path.join(OUT, f'size_{pct}.jpg')
    comp.save(p, quality=95)

    mask = Image.new('L', (rw, rh), 0)
    d = ImageDraw.Draw(mask)
    d.rectangle([x-4, y-4, x+face_w+4, y+face_h+4], fill=255)
    mask.filter(ImageFilter.GaussianBlur(2)).save(
        os.path.join(OUT, f'mask_size_{pct}.png'))
    print(f'size_{pct}: {p} ({face_w}x{face_h})')

print('done')
