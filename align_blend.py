"""
Phase A+B: aligned, seamless composites.

Pipeline:
  1. detect face+eyes on real photo and AI face (haar cascades)
  2. similarity transform mapping AI eye-midpoint -> real eye-midpoint,
     scaled by inter-eye distance ratio
  3. cv2.seamlessClone (Poisson) for gradient-domain integration
  4. re-inject background-matched grain inside the clone mask
     (Poisson smoothing kills sensor noise; put it back)

Usage:
  python align_blend.py                      # all real/*.jpg pairs
  python align_blend.py --check              # + forensic self-checks
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_blend import bg_sigma  # reuse noise estimator

REAL_DIR = 'test_images_real/real'
AI_FILES = ['test_images/ai_face_2.jpg', 'test_images/ai_face_3.jpg']
OUT = 'test_images_real/aligned'
os.makedirs(OUT, exist_ok=True)

FACE = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
EYE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')


def detect_eyes(gray):
    """Return (left_eye, right_eye) midpoints, ordered left->right."""
    eyes = EYE.detectMultiScale(gray, 1.1, 5, minSize=(20, 20))
    if len(eyes) < 2:
        return None
    pts = sorted([(x + w // 2, y + h // 2) for x, y, w, h in eyes[:4]])
    return np.float32(pts[0]), np.float32(pts[-1])


def face_center_crop(img_bgr):
    """Detect largest frontal face; crop with margin. None if no face."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = FACE.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return None, None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    m = int(w * 0.25)
    crop = img_bgr[max(y - m, 0):y + h + m, max(x - m, 0):x + w + m]
    return crop, gray[max(y - m, 0):y + h + m, max(x - m, 0):x + w + m]


def align_blend(real_path, ai_path, out_path, target_fraction=None):
    """target_fraction: if set (0.02..0.50), scale AI patch so its area equals
    target_fraction * real_area. None = legacy ~50% width sizing."""
    real = cv2.imread(real_path)
    ai_full = cv2.imread(ai_path)
    if real is None or ai_full is None:
        print(f'  {out_path}: read failed')
        return False

    ai_crop, ai_gray = face_center_crop(ai_full)
    if ai_crop is None:
        ai_crop, ai_gray = ai_full, cv2.cvtColor(ai_full, cv2.COLOR_BGR2GRAY)

    rh, rw = real.shape[:2]
    real_gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)

    src_eyes = detect_eyes(ai_gray)
    dst_faces = FACE.detectMultiScale(real_gray, 1.1, 5, minSize=(rw // 12, rh // 12))

    if src_eyes and len(dst_faces):
        # biggest real face is the destination
        fx, fy, fw, fh = max(dst_faces, key=lambda f: f[2] * f[3])
        roi_gray = real_gray[fy:fy + fh, fx:fx + fw]
        dst_eyes = detect_eyes(roi_gray)

        if dst_eyes:
            # map AI-eye space -> real-eye space via similarity transform
            src = np.float32([src_eyes[0], src_eyes[1]])
            dst = np.float32([dst_eyes[0][0] + fx, dst_eyes[0][1] + fy])
            dst = np.vstack([dst[0], dst[1]]).astype(np.float32)
            M, _ = cv2.getAffineTransform(
                np.vstack([src, [src[0][0], src[0][1] - 10]]).astype(np.float32),
                np.vstack([dst, [dst[0][0], dst[0][1] - 10]]).astype(np.float32))
            # use similarity (uniform scale) instead of affine to avoid shear
            s_dst = float(np.linalg.norm(dst[1] - dst[0]))
            s_src = float(np.linalg.norm(src[1] - src[0]))
            ang = np.degrees(np.arctan2(dst[1][1] - dst[0][1],
                                        dst[1][0] - dst[0][0])) - \
                  np.degrees(np.arctan2(src[1][1] - src[0][1],
                                        src[1][0] - src[0][0]))
            scale = s_dst / max(s_src, 1e-6)
            center = dst.mean(axis=0)
            M = cv2.getRotationMatrix2D(tuple(src.mean(axis=0)), ang, scale)
            M[0, 2] += center[0] - src.mean(axis=0)[0]
            M[1, 2] += center[1] - src.mean(axis=0)[1]

            ah, aw = ai_crop.shape[:2]
            warped = cv2.warpAffine(ai_crop, M, (aw, ah), flags=cv2.INTER_LANCZOS4)
        else:
            warped = ai_crop
    else:
        # fallback: target_fraction controls scaled width if given
        if target_fraction is not None:
            target_area = target_fraction * rw * rh
            aspect = ai_crop.shape[0] / ai_crop.shape[1]
            fw = max(32, int((target_area / aspect) ** 0.5))
        else:
            fw = rw // 2
        fh = max(32, int(fw * ai_crop.shape[0] / ai_crop.shape[1]))
        warped = cv2.resize(ai_crop, (fw, fh), interpolation=cv2.INTER_LANCZOS4)

    # destination box: centered on detected face (or legacy position)
    wh_, ww_ = warped.shape[:2]
    if len(dst_faces):
        fx, fy, fw, fh = max(dst_faces, key=lambda f: f[2] * f[3])
        cx, cy = fx + fw // 2, fy + fh // 2
        cx += int(fw * 0.08)          # eyes sit above face-box center; nudge up
        cy -= int(fh * 0.12)
    else:
        cx, cy = rw // 2, rh // 3

    x0 = int(max(min(cx - ww_ / 2, rw - ww_), 0))
    y0 = int(max(min(cy - wh_ / 2, rh - wh_), 0))

    # elliptical mask sized to the warped patch
    mask = np.zeros((wh_, ww_), np.uint8)
    cv2.ellipse(mask, (ww_ // 2, wh_ // 2),
                (int(ww_ * 0.46), int(wh_ * 0.48)), 0, 0, 360, 255, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(ww_, wh_) / 24)

    center_pt = (x0 + ww_ // 2, y0 + wh_ // 2)
    comp = cv2.seamlessClone(warped, real, mask, center_pt, cv2.NORMAL_CLONE)

    # grain re-injection: Poisson output is smooth; match background sigma
    bg_s = bg_sigma(real.astype(float))
    if bg_s > 1.0:
        rng = np.random.default_rng(7)
        m3 = (mask.astype(float) / 255.0)[..., None]
        grain = rng.normal(0, bg_s, (wh_, ww_, 3))
        box = comp[y0:y0 + wh_, x0:x0 + ww_].astype(float)
        comp[y0:y0 + wh_, x0:x0 + ww_] = np.clip(
            box + grain * m3, 0, 255).astype(np.uint8)

    cv2.imwrite(out_path, comp, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # save the mask aligned into full-frame coords (for forensics later)
    full_mask = np.zeros(real.shape[:2], np.uint8)
    full_mask[y0:y0 + wh_, x0:x0 + ww_] = mask
    cv2.imwrite(out_path.replace('.jpg', '_mask.png'), full_mask)
    print(f'  {out_path}  (box {x0},{y0} {ww_}x{wh_}, bg_sigma={bg_s:.1f})')
    return True


if __name__ == '__main__':
    check = '--check' in sys.argv
    frac = None
    for a in sys.argv[1:]:
        if a.startswith('--fraction='):
            frac = float(a.split('=')[1])
    reals = sorted(f for f in os.listdir(REAL_DIR) if f.endswith('.jpg'))
    n = 0
    for i, rf in enumerate(reals):
        rp = os.path.join(REAL_DIR, rf)
        ap = AI_FILES[i % len(AI_FILES)]
        op = os.path.join(OUT, f'aligned_{i:02d}.jpg')
        if align_blend(rp, ap, op, target_fraction=frac):
            n += 1
    print(f'done: {n}/{len(reals)} (fraction={frac})')

    if check:
        from forensic_check import run_checks
        run_checks(OUT)
