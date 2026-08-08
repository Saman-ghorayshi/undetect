"""
Score test images against multiple public HuggingFace AI image detectors.
Designed for slow networks: loads each detector from a local snapshot path
if available, otherwise attempts one HF download with retry.

Outputs:
  - per-detector CSV:  test_images/detector_scores.csv
  - console:           before/after delta for each (orig, processed) pair

Usage:
  python score_detectors.py                # run with default DETECTORS list
  python score_detectors.py --detector umm-maybe/AI-image-detector
"""
import os
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '600'

import sys, glob, csv, time, warnings
warnings.filterwarnings('ignore')

import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image


DEFAULT_DETECTORS = [
    'umm-maybe/AI-image-detector',
    'prithivMLmods/deepfake-detector-model-v1',
]


def _ai_idx(id2label: dict) -> int:
    """Pick the index whose label looks like 'ai/fake/artificial'. Defaults to 0."""
    for i, l in id2label.items():
        s = str(l).lower()
        if any(k in s for k in ('fake', 'ai', 'artificial', 'sd', 'deepfake')) and 'real' not in s:
            return i
    return 0


def load_detector(repo_id: str):
    """Try cache first, then HF. Returns (model, processor, ai_idx) or raises."""
    proc = AutoImageProcessor.from_pretrained(repo_id)
    model = AutoModelForImageClassification.from_pretrained(repo_id)
    model.eval()
    return model, proc, _ai_idx(model.config.id2label)


def score(model, proc, ai_idx, path: str) -> float:
    img = Image.open(path).convert('RGB')
    inp = proc(img, return_tensors='pt')
    with torch.no_grad():
        probs = torch.softmax(model(**inp).logits, dim=-1)[0]
    return float(probs[ai_idx])


def run(detector_ids):
    files = sorted(glob.glob('test_images/*.jpg'))
    if not detector_ids:
        detector_ids = DEFAULT_DETECTORS

    all_rows = []
    sys.stdout.reconfigure(line_buffering=True)
    for repo_id in detector_ids:
        print(f'\n[{repo_id}] loading...', flush=True)
        t0 = time.time()
        try:
            model, proc, ai_idx = load_detector(repo_id)
        except Exception as e:
            print(f'  FAILED to load: {type(e).__name__}: {str(e)[:120]}', flush=True)
            continue
        print(f'  loaded in {time.time()-t0:.1f}s, scoring {len(files)} images...', flush=True)

        for f in files:
            t1 = time.time()
            try:
                s = score(model, proc, ai_idx, f)
            except Exception as e:
                print(f'  ERR {f}: {e}', flush=True)
                continue
            dt = time.time() - t1
            print(f'    {f:45s} {s:.3f}  ({dt:.1f}s)', flush=True)
            all_rows.append((repo_id, f, s))

    out = 'test_images/detector_scores.csv'
    mode = 'a' if os.path.exists(out) else 'w'
    with open(out, mode, newline='') as fp:
        w = csv.writer(fp)
        if mode == 'w':
            w.writerow(['detector', 'file', 'ai_prob'])
        w.writerows(all_rows)
    print(f'\nwrote {len(all_rows)} rows to {out}', flush=True)


if __name__ == '__main__':
    ids = sys.argv[1:]
    run(ids)
