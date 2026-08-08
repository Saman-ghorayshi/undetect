"""
Generate AI-altered versions of real photos using Real-ESRGAN.
Real-ESRGAN is a free AI upscaler - pip install, downloads ~17MB model,
runs on CPU. Input = real photo, output = AI-upscaled version that
detectors may flag as AI-touched.

Usage:  python make_altered.py [real_dir] [altered_dir] [scale]
  default: test_images_real/real/ test_images_real/altered/ 2

Creates: test_images_real/altered/altered_XX.jpg (2x upscaled)
"""
import os, sys, subprocess

REAL_DIR  = sys.argv[1] if len(sys.argv) > 1 else 'test_images_real/real'
ALTERED_DIR = sys.argv[2] if len(sys.argv) > 2 else 'test_images_real/altered'
SCALE = int(sys.argv[3]) if len(sys.argv) > 3 else 2

os.makedirs(ALTERED_DIR, exist_ok=True)

# 1. install realesrgan if not available
try:
    import realesrgan
    print('Real-ESRGAN already installed')
except ImportError:
    print('Installing realesrgan...')
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'realesrgan'])
    import realesrgan

from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
import torch
from PIL import Image
import numpy as np

# 2. setup model (RealESRGAN_x4plus is the standard 17MB model)
model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                num_block=23, num_grow_ch=32, scale=4)
upsampler = RealESRGANer(
    scale=4,
    model_path=None,  # auto-downloads from HF
    model=model,
    tile=0,
    tile_pad=10,
    pre_pad=0,
    half=False,  # CPU doesn't support half
)

real_files = sorted([f for f in os.listdir(REAL_DIR) if f.lower().endswith('.jpg')])
print(f'{len(real_files)} real photos to upscale\n')

for fname in real_files:
    in_path = os.path.join(REAL_DIR, fname)
    out_name = fname.replace('real_', 'altered_')
    out_path = os.path.join(ALTERED_DIR, out_name)

    if os.path.exists(out_path):
        print(f'  {out_name} (cached)')
        continue

    print(f'  upscaling {fname}...', flush=True)
    img = Image.open(in_path).convert('RGB')
    arr = np.array(img)

    # Real-ESRGAN expects BGR
    arr = arr[:, :, ::-1]

    try:
        out_arr, _ = upsampler.enhance(arr, outscale=SCALE)
        # back to RGB
        out_arr = out_arr[:, :, ::-1]
        out_img = Image.fromarray(out_arr)
        out_img.save(out_path, quality=95)
        print(f'    -> {out_path}  ({out_img.size[0]}x{out_img.size[1]})')
    except Exception as e:
        print(f'    FAILED: {type(e).__name__}: {str(e)[:120]}')

print(f'\nDone. Altered images in {ALTERED_DIR}/')