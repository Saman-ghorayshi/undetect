"""
Score all images under test_images_real/ (any subdir) against two HF detectors:
  - umm-maybe/AI-image-detector     (ViT, 43K downloads, "artificial" label)
  - zotac-pc/verilens-deepfake-detector-v2  (ViT, 16K downloads, "deepfake" label)

Output: test_images_real/scores.csv with rows: detector,file,ai_prob
Designed for slow networks: each model is loaded from local cache if available.

Usage:  python score_real.py
"""
import os
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '600'

import sys, glob, csv, time, warnings
warnings.filterwarnings('ignore')

import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image

sys.stdout.reconfigure(line_buffering=True)

DETECTORS = [
    ('umm-maybe/AI-image-detector', 'artificial'),
    ('zotac-pc/verilens-deepfake-detector-v2', 'deepfake'),
]

ROOT = 'test_images_real'
OUT_CSV = os.path.join(ROOT, 'scores.csv')


def _ai_idx(id2label):
    for i, l in id2label.items():
        s = str(l).lower()
        if any(k in s for k in ('fake', 'ai', 'artificial', 'sd', 'deepfake')) and 'real' not in s:
            return i
    return 0


def score(model, proc, ai_idx, path):
    img = Image.open(path).convert('RGB')
    inp = proc(img, return_tensors='pt')
    with torch.no_grad():
        probs = torch.softmax(model(**inp).logits, dim=-1)[0]
    return float(probs[ai_idx])


def main():
    files = sorted(glob.glob(os.path.join(ROOT, '**', '*.jpg'), recursive=True))
    if not files:
        print(f'no jpgs under {ROOT}/')
        return
    print(f'{len(files)} images to score\n', flush=True)

    out_rows = []
    for repo_id, _ in DETECTORS:
        print(f'[{repo_id}] loading...', flush=True)
        t0 = time.time()
        try:
            proc = AutoImageProcessor.from_pretrained(repo_id)
            model = AutoModelForImageClassification.from_pretrained(repo_id)
            model.eval()
            ai_idx = _ai_idx(model.config.id2label)
        except Exception as e:
            print(f'  FAILED: {type(e).__name__}: {str(e)[:120]}', flush=True)
            continue
        print(f'  loaded in {time.time()-t0:.1f}s, scoring...', flush=True)
        for f in files:
            t1 = time.time()
            try:
                s = score(model, proc, ai_idx, f)
            except Exception as e:
                print(f'  ERR {f}: {e}', flush=True)
                continue
            dt = time.time() - t1
            print(f'    {f:55s} {s:.3f}  ({dt:.1f}s)', flush=True)
            out_rows.append((repo_id, f.replace('\\', '/'), s))

    # write csv (overwrite each run; idempotent)
    with open(OUT_CSV, 'w', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['detector', 'file', 'ai_prob'])
        w.writerows(out_rows)
    print(f'\nwrote {len(out_rows)} rows to {OUT_CSV}', flush=True)


if __name__ == '__main__':
    main()
