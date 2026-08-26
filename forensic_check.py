"""forensic_check: ELA + noise-inconsistency map on aligned composites.

ELA: edited regions re-save differently -> brighter error levels.
Noise map: local sigma via MAD of high-pass; pasted patch should not
be a smooth island in a grainy photo (or vice versa).
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_blend import bg_sigma


def ela(img_bgr, quality=90):
    ok, buf = cv2.imencode('.jpg', img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    rec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return np.abs(img_bgr.astype(int) - rec.astype(int)).mean(axis=2)


def noise_map(gray, block=32):
    h, w = gray.shape
    out = np.zeros((h // block, w // block))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            b = gray[i*block:(i+1)*block, j*block:(j+1)*block].astype(float)
            hp = b - cv2.blur(b, (3, 3))
            out[i, j] = float(np.median(np.abs(hp)) * 1.4826)
    return out


def run_checks(directory):
    files = sorted(f for f in os.listdir(directory) if f.endswith('.jpg'))
    print(f'{"file":16s} {"bg_ela":>7s} {"patch_ela":>9s} {"ratio":>6s} '
          f'{"bg_sig":>7s} {"patch_sig":>9s}  verdict')
    for f in files:
        p = os.path.join(directory, f)
        mp = p.replace('.jpg', '_mask.png')
        img = cv2.imread(p)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        e = ela(img)
        n = noise_map(gray)

        if os.path.exists(mp):
            m = cv2.imread(mp, 0)
            mm = m > 128
        else:
            mm = np.zeros(gray.shape, bool)

        if mm.sum() < 500:
            print(f'{f:16s}   no mask / no edit region')
            continue

        bg_e = float(np.median(e[~mm]))
        pa_e = float(np.median(e[mm]))
        bg_s = bg_sigma(img.astype(float))

        # patch sigma from noise map blocks fully inside mask
        erode = cv2.erode(m, np.ones((33, 33), np.uint8)) > 128
        pm = []
        bs = 32
        for i in range(n.shape[0]):
            for j in range(n.shape[1]):
                blk = np.zeros(gray.shape, bool)
                blk[i*bs:(i+1)*bs, j*bs:(j+1)*bs] = True
                if (blk & erode).mean() > 0.95:
                    pm.append(n[i, j])
        pa_s = float(np.mean(pm)) if pm else float('nan')

        ela_ratio = pa_e / max(bg_e, 1e-6)
        # p95 comparison is robust when medians quantize to 0/1 on smooth photos
        p95_bg = float(np.percentile(e[~mm], 95))
        p95_pa = float(np.percentile(e[mm], 95))
        p95_ratio = p95_pa / max(p95_bg, 1e-6)
        flags = []
        if abs(ela_ratio - 1.0) > 0.8 and max(p95_bg, p95_pa) > 6:
            flags.append('ELA-HOT')
        if bg_s > 1.5 and not np.isnan(pa_s) and abs(pa_s - bg_s) / bg_s > 0.75:
            flags.append('NOISE-JUMP')
        verdict = 'PASS' if not flags else ','.join(flags)
        print(f'{f:16s} {bg_e:7.1f} {pa_e:9.1f} {ela_ratio:6.2f} '
              f'{bg_s:7.1f} {pa_s:9.1f}  {verdict}')


if __name__ == '__main__':
    run_checks(sys.argv[1] if len(sys.argv) > 1 else 'test_images_real/aligned')
