"""
Download N real photos from picsum.photos (CC0 Unsplash images, no auth needed).
These serve as the "real photo" baseline in the evaluation set:
detectors should score these LOW (close to 0 = "real").

Usage:  python download_real.py [count] [out_dir]
  default: 10 photos into test_images_real/real/
"""
import os, sys, time
import urllib.request

COUNT = int(sys.argv[1]) if len(sys.argv) > 1 else 10
OUT = sys.argv[2] if len(sys.argv) > 2 else 'test_images_real/real'
SIZE = 1024  # pixels, square crop

os.makedirs(OUT, exist_ok=True)

UA = 'Mozilla/5.0'
for i in range(COUNT):
    # picsum.photos/seed/N/SIZE/SIZE - deterministic per seed (same image every time)
    # but we want unique images, so use random seed
    seed = os.urandom(4).hex()
    url = f'https://picsum.photos/seed/{seed}/{SIZE}/{SIZE}'
    out_path = os.path.join(OUT, f'real_{i:02d}.jpg')

    if os.path.exists(out_path):
        print(f'  {out_path} (cached)')
        continue

    req = urllib.request.Request(url, headers={'User-Agent': UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        with open(out_path, 'wb') as f:
            f.write(data)
        print(f'  {out_path}  ({len(data)//1024} KB)')
    except Exception as e:
        print(f'  {out_path}  FAILED: {type(e).__name__}: {e}')

    # polite: picsum allows ~50 req/s but be nice
    time.sleep(0.2)

print(f'\nDone. {COUNT} images in {OUT}/')
