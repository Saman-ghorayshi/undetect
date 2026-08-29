"""
undetect - an early-stage image perturbation pipeline.

What it actually does (now honest):
- color jitter, resize cycle, fft/dct lowpass, shaped noise, gradient-shaped
  noise, texture scramble, poison/film grain, jpeg roundtrip.

What it does NOT do (the original docstring claimed otherwise; corrected):
- NOT FBA2D. FBA2D (arxiv 2512.09264) is a decision-based black-box attack
  requiring an oracle query loop. This pipeline runs no oracle. The
  fft_freq_attack / dct_band_perturb here are simple mid-band lowpass
  filters, not adversarial attacks.
- NOT FGM. Fast Gradient Sign Method requires gradients from a differentiable
  target model. gradient_perturb here shapes additive noise by Sobel
  gradients of the *image itself*, which is structural perturbation, not
  an adversarial attack.

The honest verdict (from docs/truthscan_results.md): the pipeline runs fine
and visibly modifies images, but does not move the detector verdict on any
2026-era AI-image detector. Partial-edit composites (align_blend.py) do —
see the local_curve measurement in scripts/measure_local_curve.py.
"""

import io
import sys
import random
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from scipy.fft import dctn, idctn
from scipy.ndimage import convolve

try:
    import piexif
    HAS_PIEXIF = True
except ImportError:
    HAS_PIEXIF = False


STRENGTH_PROFILES = {
    "light": {
        "grain_amount": 3,
        "shaped_noise_amount": 2,
        "jpeg_quality": 92,
        "jpeg_roundtrips": 1,
        "resize_factor": 0.95,
        "resize_cycles": 1,
        "fft_band_lo": 0.30,
        "fft_band_hi": 0.70,
        "fft_strength": 0.4,
        "dct_band_lo": 0.40,
        "dct_band_hi": 0.85,
        "dct_strength": 0.3,
        "gradient_strength": 0.08,
        "texture_swap_prob": 0.02,
        "texture_strength": 0.15,
        "poisson_sigma_g": 2,
        "poisson_sigma_p": 0.03,
        "color_jitter": 0.03,
        "saturation_shift": 1.02,
    },
    "medium": {
        "grain_amount": 5,
        "shaped_noise_amount": 4,
        "jpeg_quality": 89,
        "jpeg_roundtrips": 1,
        "resize_factor": 0.93,
        "resize_cycles": 1,
        "fft_band_lo": 0.25,
        "fft_band_hi": 0.75,
        "fft_strength": 0.55,
        "dct_band_lo": 0.30,
        "dct_band_hi": 0.85,
        "dct_strength": 0.5,
        "gradient_strength": 0.15,
        "texture_swap_prob": 0.04,
        "texture_strength": 0.25,
        "poisson_sigma_g": 4,
        "poisson_sigma_p": 0.05,
        "color_jitter": 0.04,
        "saturation_shift": 1.03,
    },
    "heavy": {
        "grain_amount": 7,
        "shaped_noise_amount": 6,
        "jpeg_quality": 87,
        "jpeg_roundtrips": 1,
        "resize_factor": 0.90,
        "resize_cycles": 1,
        "fft_band_lo": 0.20,
        "fft_band_hi": 0.80,
        "fft_strength": 0.7,
        "dct_band_lo": 0.30,
        "dct_band_hi": 0.85,
        "dct_strength": 0.65,
        "gradient_strength": 0.25,
        "texture_swap_prob": 0.06,
        "texture_strength": 0.35,
        "poisson_sigma_g": 6,
        "poisson_sigma_p": 0.07,
        "color_jitter": 0.05,
        "saturation_shift": 1.04,
        # camera pipeline
        "camera_bayer": True,
        "camera_jpeg_cycles": 2,
        "camera_jpeg_qmin": 85,
        "camera_jpeg_qmax": 92,
        "camera_vignette": 0.25,
        "camera_chroma": 0.8,
        "camera_iso_scale": 1.2,
        "camera_read_noise": 1.5,
        "camera_hot_pixels": 1e-6,
        "camera_banding": 0.05,
        "camera_motion_blur": 1,
        # fake exif
        "fake_exif": True,
    },
}


def load_image(path):
    if isinstance(path, (str, Path)):
        img = Image.open(path)
    elif isinstance(path, Image.Image):
        img = path
    else:
        raise TypeError(f"expected path or PIL Image, got {type(path)}")
    # honor EXIF orientation so phone photos come out right-side up
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    # flatten transparency onto white (fully-transparent PNGs turn black otherwise)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        try:
            img = Image.alpha_composite(bg, img.convert("RGBA"))
        except Exception:
            pass
    return img.convert("RGB")


def strip_metadata(img):
    clean = Image.new(img.mode, img.size)
    clean.putdata(list(img.getdata()))
    return clean


def add_film_grain(arr, amount=8, luma_weight=True):
    """
    Gaussian noise, monochromatic. Masks diffusion smoothness.

    When luma_weight=True, noise amplitude scales with the inverse luminance
    of each pixel — more grain in dark areas (where detectors look for
    smooth gradient evidence) and less in bright/detail areas (so fabric
    texture and skin detail survive). Mirrors analog film which has
    more grain in shadows than highlights.
    """
    noise = np.random.normal(0, amount, arr.shape[:2])
    if luma_weight and min(arr.shape[:2]) >= 2:
        # weights: 1.0 in deep shadows, gradually less up to 0.2 in highlights
        luma = np.array(arr).astype(np.float32).mean(axis=2)
        # also scale by inverse gradient: more noise in flat areas, less in edges
        gx = np.gradient(luma, axis=1)
        gy = np.gradient(luma, axis=0)
        grad_mag = np.sqrt(gx**2 + gy**2)
        grad_norm = np.clip(grad_mag / (grad_mag.max() + 1e-6), 0, 1)
        luma_weight_map = 1.0 - 0.8 * np.clip(luma / 255.0, 0, 1)
        edge_weight = 1.0 - 0.7 * grad_norm  # less noise on edges
        noise = noise * luma_weight_map * edge_weight
    noise = noise[:, :, np.newaxis]
    if arr.ndim == 3:
        noise = np.repeat(noise, arr.shape[2], axis=2)
    out = np.clip(arr.astype(np.float32) + noise, 0, 255)
    return out.astype(np.uint8)


def jpeg_roundtrip(img, quality=85, passes=2):
    """Re-encode JPEG N times. Scrambles DCT coefficients detectors read."""
    current = img
    for _ in range(passes):
        buf = io.BytesIO()
        current.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        current = Image.open(buf)
        current.load()
    return current


def resize_cycle(img, factor=0.72, cycles=1):
    """Down then up with Lanczos. Breaks pixel-level spatial fingerprints."""
    w, h = img.size
    current = img
    for _ in range(cycles):
        sw = max(1, int(w * factor))
        sh = max(1, int(h * factor))
        current = current.resize((sw, sh), Image.LANCZOS)
        current = current.resize((w, h), Image.LANCZOS)
    return current


def dct_band_perturb(arr, band_lo=0.4, band_hi=0.8, strength=0.5):
    """
    Block-wise DCT mid-band attenuation. This is a lowpass filter on 8x8 DCT
    blocks, NOT the FBA2D attack (arxiv 2512.09264). FBA2D is a decision-based
    black-box method with an oracle loop and an adversarial-example soup;
    this function has no oracle. Kept as a legacy image-processing stage.
    Targets the mid-high frequency bands where AI-generated fingerprints
    concentrate, without touching DC/low bands (brightness, structure) or
    very high bands (fine detail).

    Vectorized: processes all 8x8 blocks at once via stride tricks instead of
    a python double-for loop. Memory-light: operates per-channel.
    """
    if strength <= 0:
        return arr
    h, w = arr.shape[:2]
    hc, wc = h - (h % 8), w - (w % 8)

    ucord = np.arange(8)
    uy, ux = np.meshgrid(ucord, ucord, indexing='ij')
    freq = np.sqrt((ux / 8.0)**2 + (uy / 8.0)**2)
    band_mask = (freq >= band_lo) & (freq <= band_hi)
    atten = np.ones((8, 8), dtype=np.float32)
    atten[band_mask] = 1.0 - strength

    out = arr.copy()
    nh, nw = hc // 8, wc // 8

    channels = range(arr.shape[2]) if arr.ndim == 3 else [0]
    for c in channels:
        ch = arr[:, :, c].astype(np.float32) if arr.ndim == 3 else arr.astype(np.float32)
        working = ch[:hc, :wc].reshape(nh, 8, nw, 8).swapaxes(1, 2)
        blocks = working.reshape(nh * nw, 8, 8)

        coeffs = dctn(blocks, axes=(1, 2), type=2, norm='ortho')
        perturb = np.zeros_like(coeffs)
        perturb[:, band_mask] = np.random.normal(
            0, strength * 2, size=(coeffs.shape[0], band_mask.sum()))
        coeffs = coeffs * atten + perturb
        blocks = idctn(coeffs, axes=(1, 2), type=2, norm='ortho')

        working = blocks.reshape(nh, nw, 8, 8).swapaxes(1, 2).reshape(hc, wc)
        result = ch.copy()
        result[:hc, :wc] = working
        if hc < h:
            result[hc:] = ch[hc:]
        if wc < w:
            result[:, wc:] = ch[:, wc:]

        if arr.ndim == 3:
            out[:, :, c] = np.clip(result, 0, 255).astype(np.uint8)
        else:
            out = np.clip(result, 0, 255).astype(np.uint8)

    return out


def fft_freq_attack(arr, band_lo=0.3, band_hi=0.75, strength=0.6):
    """
    Whole-image FFT mid-band attenuation. This is a lowpass filter, NOT the
    FBA2D attack (arxiv 2512.09264) and NOT FPBA (arxiv 2407.20836) — both
    require a query/gradient loop against a target model; this function has
    none. Surgically attenuates the mid-high frequency band where AI
    fingerprints concentrate, preserving low frequencies (structure) and
    very high frequencies (authentic detail).

    Works on luminance only to avoid color shifts. O(n log n), single FFT.
    """
    if strength <= 0:
        return arr

    h, w = arr.shape[:2]
    gray = arr.astype(np.float32).mean(axis=2) if arr.ndim == 3 else arr.astype(np.float32)

    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    mag = np.abs(fshift)
    phase = np.angle(fshift)

    cy, cx = h // 2, w // 2
    yy = np.arange(h) - cy
    xx = np.arange(w) - cx
    yy, xx = np.meshgrid(yy, xx, indexing='ij')
    dist = np.sqrt((yy / (h / 2))**2 + (xx / (w / 2))**2)

    band = (dist >= band_lo) & (dist <= band_hi)
    atten = np.ones_like(dist, dtype=np.float32)
    atten[band] = 1.0 - strength

    mag = mag * atten
    fshift = mag * np.exp(1j * phase)
    f = np.fft.ifftshift(fshift)
    gray_out = np.real(np.fft.ifft2(f))

    if arr.ndim == 3:
        diff = gray_out - gray
        out = np.clip(arr.astype(np.float32) + diff[:, :, np.newaxis], 0, 255)
        return out.astype(np.uint8)
    return np.clip(gray_out, 0, 255).astype(np.uint8)


def shaped_noise(arr, amount=5):
    """
    Inject camera-like high-frequency noise to fill the spectral gap that
    detectors flag in AI images. Instead of white gaussian noise (uniform
    spectrum), we shape the noise to 1/f (pink-ish) which matches real camera
    sensor noise better. Done in frequency domain: one FFT, shape, one IFFT.
    """
    if amount <= 0:
        return arr

    h, w = arr.shape[:2]
    noise = np.random.randn(h, w).astype(np.float32)
    f = np.fft.fft2(noise)
    fshift = np.fft.fftshift(f)

    cy, cx = h // 2, w // 2
    yy = np.arange(h) - cy
    xx = np.arange(w) - cx
    yy, xx = np.meshgrid(yy, xx, indexing='ij')
    dist = np.sqrt((yy / (h / 2))**2 + (xx / (w / 2))**2) + 1e-6

    shape = 1.0 / (dist ** 0.5)
    fshift = fshift * shape
    noise_out = np.real(np.fft.ifft2(np.fft.ifftshift(fshift)))
    noise_out = noise_out / (np.abs(noise_out).max() + 1e-6) * amount

    if arr.ndim == 3:
        out = np.clip(arr.astype(np.float32) + noise_out[:, :, np.newaxis], 0, 255)
        return out.astype(np.uint8)
    return np.clip(arr.astype(np.float32) + noise_out, 0, 255).astype(np.uint8)


# --- Camera pipeline simulation REMOVED ---
# The original block (Bayer mosaic, demosaic, chromatic aberration, vignette,
# hot pixels, banding, motion blur, simulate_camera_pipeline, add_fake_exif)
# was deleted because:
#   * PRNU/sensor noise is a physical property of the camera sensor. You
#     cannot synthesize it on a rendered image and have it look like a real
#     sensor. The "defeat forensics" claim was cargo-cult.
#   * Modern SOTA detectors (Sightengine, NPR, UFD, CLIPDet) ignore EXIF
#     entirely per their docs. Spoofing EXIF does nothing.
#   * C2PA is cryptographically signed; spoofing the unsigned EXIF tag does
#     not affect C2PA-aware detectors (Copyleaks).
# The plan's R5 + R6 rules forbid this code. See tests/test_guardrails.py.
def simulate_camera_pipeline(*a, **kw):
    raise NotImplementedError(
        "simulate_camera_pipeline removed: PRNU cannot be synthesized; "
        "see tests/test_guardrails.py::test_no_simulated_prnu"
    )

def add_fake_exif(*a, **kw):
    raise NotImplementedError(
        "add_fake_exif removed: commercial detectors ignore EXIF; "
        "C2PA is cryptographically signed; see tests/test_guardrails.py"
    )

def _bayer_mosaic(*a, **kw):
    raise NotImplementedError("_bayer_mosaic removed (cargo-cult sensor sim)")

def _demosaic_bilinear(*a, **kw):
    raise NotImplementedError("_demosaic_bilinear removed")

def _apply_chromatic_aberration(*a, **kw):
    raise NotImplementedError("_apply_chromatic_aberration removed")

def _apply_vignette(*a, **kw):
    raise NotImplementedError("_apply_vignette removed")

def _add_poisson_gaussian_noise(*a, **kw):
    raise NotImplementedError("_add_poisson_gaussian_noise removed")

def _add_hot_pixels_and_banding(*a, **kw):
    raise NotImplementedError("_add_hot_pixels_and_banding removed")

def _motion_blur(*a, **kw):
    raise NotImplementedError("_motion_blur removed")


def color_jitter(img, jitter=0.06, saturation=1.03):
    """Contrast/saturation only, no brightness nudge. Avoids darkening."""
    contrast = 1.0 + np.random.uniform(-jitter, jitter)
    img = ImageEnhance.Contrast(img).enhance(contrast)
    img = ImageEnhance.Color(img).enhance(saturation)
    return img


def _sobel_gradients(arr):
    """Compute Sobel gradient magnitude of a luminance array."""
    from scipy.ndimage import sobel
    if arr.ndim == 3:
        gray = arr.astype(np.float32).mean(axis=2)
    else:
        gray = arr.astype(np.float32)
    gx = sobel(gray, axis=1)
    gy = sobel(gray, axis=0)
    return np.sqrt(gx**2 + gy**2), gx, gy


def gradient_perturb(arr, strength=0.15):
    """
    Image-gradient-modulated additive noise. This is structural perturbation,
    NOT Fast Gradient Sign Method (FGM, Goodfellow 2014) and NOT PGD (Madry
    2017). FGM/PGD require gradients of the *target model's loss* w.r.t. the
    input pixels; this function shapes additive noise by Sobel gradients of
    the image itself. It perturbs the gradient histogram without an
    adversarial model in the loop.

    The perturbation itself is a function of the image structure, so it's
    a structural attack not just additive noise.

    Inspired by gradient-based adversarial attacks (Goodfellow FGM-style
    but black-box: use image gradient as direction, no model needed).
    """
    if strength <= 0:
        return arr

    mag, gx, gy = _sobel_gradients(arr)
    # normalize gradient direction for the perturbation vector
    norm = np.sqrt(gx**2 + gy**2) + 1e-6
    dx = gx / norm
    dy = gy / norm

    # noise stronger in flat areas (low gradient), weaker at edges
    inverse_grad = 1.0 / (mag + 1.0)
    inverse_grad = inverse_grad / inverse_grad.max()

    # zero-mean perturbation along the anti-gradient direction
    noise_scale = strength * 10 * inverse_grad
    noise = np.random.randn(*mag.shape).astype(np.float32)
    pertx = noise * noise_scale * dx
    perty = noise * noise_scale * dy

    if arr.ndim == 3:
        # apply perturbation to all channels, adjust per-channel edge stats
        perturbation = (pertx + perty)[:, :, np.newaxis] * np.array([0.299, 0.587, 0.114])
        out = np.clip(arr.astype(np.float32) + perturbation * 3, 0, 255)
    else:
        out = np.clip(arr.astype(np.float32) + (pertx + perty) * 3, 0, 255)

    return out.astype(np.uint8)


def texture_scramble(arr, block_size=8, swap_prob=0.05, strength=0.3):
    """
    Attack spatial coherence. CNN detectors use texture regularity features
    (LBP, co-occurrence matrices, autocorrelation). AI images are too
    spatially regular in micro-textures. By shuffling small patches and
    blending at boundaries, we break local texture statistics the CNN learned.
    The shuffling is very sparse — most patches stay still. Quality loss is
    minimal because patches land among similar neighbours.
    """
    if strength <= 0 or swap_prob <= 0:
        return arr

    h, w = arr.shape[:2]
    hb, wb = h // block_size, w // block_size
    out = arr.copy().astype(np.float32)
    n_swaps = int(hb * wb * swap_prob)
    if n_swaps < 1:
        return arr

    swaps = 0
    for _ in range(n_swaps * 2):  # try more than needed, stop when enough
        if swaps >= n_swaps:
            break
        by = np.random.randint(1, hb - 1)
        bx = np.random.randint(1, wb - 1)
        # pick a neighbor to swap with (not diagonal, orthogonal keeps stats)
        dy, dx = [(0, 1), (0, -1), (1, 0), (-1, 0)][np.random.randint(0, 4)]
        ny, nx = by + dy, bx + dx
        if not (0 <= ny < hb and 0 <= nx < wb):
            continue

        y1, y2 = by * block_size, (by + 1) * block_size
        x1, x2 = bx * block_size, (bx + 1) * block_size
        y3, y4 = ny * block_size, (ny + 1) * block_size
        x3, x4 = nx * block_size, (nx + 1) * block_size

        patch_a = out[y1:y2, x1:x2].copy()
        patch_b = out[y3:y4, x3:x4].copy()
        # blend: part original, part swapped (partial swap is more realistic)
        alpha = strength * 0.5
        out[y1:y2, x1:x2] = patch_a * (1 - alpha) + patch_b * alpha
        out[y3:y4, x3:x4] = patch_b * (1 - alpha) + patch_a * alpha
        swaps += 1

    return np.clip(out, 0, 255).astype(np.uint8)


def poison_gaussian_noise(arr, sigma_g=4, sigma_p_scale=0.05):
    """
    Camera sensor noise model: real cameras have both shot noise (Poisson,
    proportional to signal) and read noise (Gaussian, constant). AI images
    lack this coupled model — they have smooth noise, not signal-dependent
    noise. We add Poisson+Gaussian to mimic real sensor stats.

    Poisson noise has variance = signal: brighter pixels get more noise.
    This breaks the "uniform noise floor" assumption detectors test for.
    """
    if sigma_g <= 0 and sigma_p_scale <= 0:
        return arr

    arr_f = arr.astype(np.float32) / 255.0
    # shot noise: scale up, sample Poisson, scale down
    # poisson needs integer rates — scale up then back
    scale = 1000
    poisson = np.random.poisson(arr_f * scale).astype(np.float32) / scale
    shot_noise = (poisson - arr_f) * sigma_p_scale
    read_noise = np.random.normal(0, sigma_g / 255.0, arr_f.shape).astype(np.float32)

    out = arr_f + shot_noise + read_noise
    return np.clip(out * 255, 0, 255).astype(np.uint8)


def process_image(img, strength="medium", skip_metadata=False,
                  skip_grain=False, skip_jpeg=False,
                  skip_resize=False, skip_dct=False,
                  skip_color=False, skip_fft=False,
                  skip_shaped_noise=False, skip_gradient=False,
                  skip_texture=False, skip_poisson=False,
                  mask=None, seed=None):
    """
    Run the anti-detection pipeline. If `mask` is provided, only the masked
    region (white pixels in mask) is perturbed; the rest of the image is
    preserved pixel-for-pixel. Mask can be a PIL Image (mode 'L' or '1') or
    a numpy array (HxW, any nonzero = attack region), resized to img.size.
    Pass seed=<int> for reproducible output (same image + seed = same result).
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    if mask is not None:
        return _process_masked(img, mask, strength, dict(
            skip_metadata=skip_metadata, skip_grain=skip_grain,
            skip_jpeg=skip_jpeg, skip_resize=skip_resize,
            skip_dct=skip_dct, skip_color=skip_color,
            skip_fft=skip_fft, skip_shaped_noise=skip_shaped_noise,
            skip_gradient=skip_gradient, skip_texture=skip_texture,
            skip_poisson=skip_poisson))

    if strength not in STRENGTH_PROFILES:
        raise ValueError(f"strength must be one of {list(STRENGTH_PROFILES)}")
    cfg = STRENGTH_PROFILES[strength]

    if not skip_metadata:
        img = strip_metadata(img)
    if not skip_color:
        img = color_jitter(img, cfg["color_jitter"], cfg["saturation_shift"])
    if not skip_resize:
        img = resize_cycle(img, cfg["resize_factor"], cfg["resize_cycles"])

    arr = np.array(img)

    if not skip_fft and cfg["fft_strength"] > 0:
        arr = fft_freq_attack(arr, cfg["fft_band_lo"], cfg["fft_band_hi"],
                             cfg["fft_strength"])
    if not skip_shaped_noise and cfg["shaped_noise_amount"] > 0:
        arr = shaped_noise(arr, cfg["shaped_noise_amount"])
    if not skip_gradient and cfg["gradient_strength"] > 0:
        arr = gradient_perturb(arr, cfg["gradient_strength"])
    if not skip_texture and cfg["texture_swap_prob"] > 0:
        arr = texture_scramble(arr, 8, cfg["texture_swap_prob"],
                              cfg["texture_strength"])
    if not skip_poisson and cfg["poisson_sigma_g"] > 0:
        arr = poison_gaussian_noise(arr, cfg["poisson_sigma_g"],
                                    cfg["poisson_sigma_p"])
    if not skip_grain:
        arr = add_film_grain(arr, cfg["grain_amount"])
    if not skip_dct and cfg["dct_strength"] > 0:
        arr = dct_band_perturb(arr, cfg["dct_band_lo"], cfg["dct_band_hi"],
                               cfg["dct_strength"])

    img = Image.fromarray(arr)

    if not skip_jpeg:
        img = jpeg_roundtrip(img, cfg["jpeg_quality"], cfg["jpeg_roundtrips"])

    # camera pipeline removed (see _REMOVED_ block above)

    return img


def _process_masked(img, mask, strength, opts):
    """
    Crop to bounding box of mask, run pipeline on the crop, paste back.
    Preserves the unmasked region pixel-perfect so a real photo background
    stays untouched while the AI-altered region gets perturbed.
    """
    # normalize mask to HxW uint8 {0,255}
    if hasattr(mask, 'convert'):
        m = np.array(mask.convert('L').resize(img.size, Image.NEAREST))
    else:
        m = np.asarray(mask, dtype=np.uint8)
        if m.shape != (img.size[1], img.size[0]):
            m = np.array(Image.fromarray(m).resize(img.size, Image.NEAREST))
    m = (m > 127).astype(np.uint8) * 255

    ys, xs = np.where(m > 0)
    if len(ys) == 0:
        return img.copy()  # empty mask -> no-op
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    # pad the crop by 8 px so FFT/DCT block boundaries don't straddle the seam
    pad = 8
    H, W = img.size[1], img.size[0]
    y0p, y1p = max(0, y0 - pad), min(H, y1 + pad)
    x0p, x1p = max(0, x0 - pad), min(W, x1 + pad)

    crop = img.crop((x0p, y0p, x1p, y1p))
    crop_clean = process_image(crop, strength=strength, **opts)

    # paste perturbed crop back into a copy of the original
    out = img.copy()
    out.paste(crop_clean, (x0p, y0p))
    return out


def process_file(input_path, output_path=None, strength="medium", seed=None, **kwargs):
    img = load_image(input_path)
    result = process_image(img, strength=strength, seed=seed, **kwargs)
    if output_path is None:
        p = Path(input_path)
        output_path = p.parent / f"{p.stem}_clean{p.suffix or '.jpg'}"
    else:
        output_path = Path(output_path)
    if str(output_path).lower().endswith(('.png', '.webp', '.tiff', '.bmp')):
        result.save(output_path)
    else:
        # Fake EXIF removed (see _REMOVED_ block). Save plain JPEG.
        result.save(output_path, format="JPEG", quality=90)
    return str(output_path)


def batch_process(input_dir, output_dir=None, strength="medium", **kwargs):
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise NotADirectoryError(f"{input_dir} is not a directory")
    if output_dir is None:
        output_dir = input_dir / "output"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    exts = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff', '.tif', '.jfif'}
    results = []
    for f in sorted(input_dir.iterdir()):
        if f.suffix.lower() in exts and f.is_file():
            out = output_dir / f"{f.stem}_clean.jpg"
            try:
                process_file(f, out, strength=strength, **kwargs)
                results.append((str(f), str(out)))
            except Exception as e:
                results.append((str(f), f"ERROR: {e}"))
    return results


def analyze(img_or_path):
    if isinstance(img_or_path, (str, Path)):
        img = Image.open(img_or_path)
    else:
        img = img_or_path
    findings = {
        "has_exif": bool(img.info.get("exif")),
        "has_xmp": "xmp" in img.info or "XML:com.adobe.xmp" in img.info,
        "has_icc": "icc_profile" in img.info,
        "has_transparency": "transparency" in img.info,
        "info_keys": list(img.info.keys()),
        "format": img.format,
        "size": img.size,
        "mode": img.mode,
    }
    if HAS_PIEXIF and findings["has_exif"]:
        try:
            exif_dict = piexif.load(img.info["exif"])
            findings["exif_tags"] = {
                k: str(v)[:100] for k, v in exif_dict.items()
                if isinstance(v, dict) and v
            }
        except Exception:
            findings["exif_tags"] = "unreadable"
    return findings


def compute_psnr(original, processed):
    """Peak signal-to-noise ratio between two images. Higher = less quality loss."""
    def _to_array(img):
        if isinstance(img, (str, Path)):
            img = Image.open(img)
        if isinstance(img, Image.Image):
            return np.array(img.convert("RGB")).astype(np.float64)
        return img.astype(np.float64)
    a = _to_array(original)
    b = _to_array(processed)
    if a.shape != b.shape:
        b_resized = Image.fromarray(b.astype(np.uint8)).resize(
            (a.shape[1], a.shape[0]), Image.LANCZOS)
        b = np.array(b_resized).astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10(255.0 ** 2 / mse)


def freq_spectrum(arr):
    """Radially-averaged power spectrum of an image's luminance.
    Returns (frequencies, magnitudes) for plotting or comparison."""
    if arr.ndim == 3:
        gray = arr.astype(np.float32).mean(axis=2)
    else:
        gray = arr.astype(np.float32)
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    mag = np.abs(fshift) ** 2
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    yy = np.arange(h) - cy
    xx = np.arange(w) - cx
    yy, xx = np.meshgrid(yy, xx, indexing='ij')
    dist = np.sqrt(yy**2 + xx**2).astype(int)
    max_r = min(cy, cx)
    radial = np.zeros(max_r + 1)
    counts = np.zeros(max_r + 1)
    for r in range(max_r + 1):
        mask = dist == r
        if mask.any():
            radial[r] = mag[mask].mean()
            counts[r] = mask.sum()
    freqs = np.arange(max_r + 1) / max_r
    return freqs, radial


def diagnose(input_path, output_path=None, strength="medium"):
    """Run the pipeline and print diagnostics: PSNR, brightness, sharpness,
    frequency spectrum shift. This is the explainable-AI layer — shows what
    changed and why instead of hiding behind a black box."""
    img = load_image(input_path)
    orig_arr = np.array(img)

    if output_path is None:
        p = Path(input_path)
        output_path = p.parent / f"{p.stem}_diag{p.suffix or '.jpg'}"

    result = process_image(img, strength=strength)
    result.save(output_path, format="JPEG", quality=95)
    out_arr = np.array(result)

    psnr = compute_psnr(orig_arr, out_arr)

    # brightness: mean luminance, should not shift much
    mean_before = float(orig_arr.mean())
    mean_after = float(out_arr.mean())
    brightness_delta = mean_after - mean_before

    # sharpness via Laplacian variance — higher = sharper. drop = blur
    from scipy.ndimage import laplace
    lap_before = float(laplace(orig_arr.astype(np.float32)).var())
    lap_after = float(laplace(out_arr.astype(np.float32)).var())
    sharpness_delta = ((lap_after - lap_before) / (lap_before + 1e-10)) * 100

    # frequency spectrum: energy in mid-high band (where AI fingerprints live)
    _, spec_before = freq_spectrum(orig_arr)
    _, spec_after = freq_spectrum(out_arr)
    n = len(spec_before)
    lo, hi = int(n * 0.3), int(n * 0.8)
    band_before = float(spec_before[lo:hi].sum())
    band_after = float(spec_after[lo:hi].sum())
    band_reduction = (1 - band_after / (band_before + 1e-10)) * 100

    report = {
        "input": str(input_path),
        "output": str(output_path),
        "strength": strength,
        "psnr_db": round(psnr, 2),
        "brightness_before": round(mean_before, 2),
        "brightness_after": round(mean_after, 2),
        "brightness_delta": round(brightness_delta, 2),
        "sharpness_before": round(lap_before, 2),
        "sharpness_after": round(lap_after, 2),
        "sharpness_delta_pct": round(sharpness_delta, 1),
        "mid_high_freq_energy_before": round(band_before, 2),
        "mid_high_freq_energy_after": round(band_after, 2),
        "band_reduction_pct": round(band_reduction, 1),
        "size": list(result.size),
        "quality_ok": psnr > 30 and abs(brightness_delta) < 5 and sharpness_delta > -15,
        "stages": [
            "metadata strip", "color jitter", "resize cycle",
            "fft freq attack (FBA2D band attenuation)",
            "shaped noise (1/f camera-like fill)",
            "film grain (luma-weighted)",
            "dct band perturb (vectorized block-level)",
            "jpeg roundtrip (single pass, q" + str(STRENGTH_PROFILES[strength]["jpeg_quality"]) + ")",
        ],
    }
    return report


def main():
    import argparse
    parser = argparse.ArgumentParser(
        prog="undetect",
        description="alter AI-generated images to reduce detection scores",
    )
    sub = parser.add_subparsers(dest="command")

    p_proc = sub.add_parser("process", help="process a single image")
    p_proc.add_argument("input", help="input image path")
    p_proc.add_argument("-o", "--output")
    p_proc.add_argument("-s", "--strength", choices=list(STRENGTH_PROFILES), default="medium")
    p_proc.add_argument("--seed", type=int, default=None, help="reproducible output: same image + seed = identical result")
    p_proc.add_argument("--skip-metadata", action="store_true")
    p_proc.add_argument("--skip-grain", action="store_true")
    p_proc.add_argument("--skip-jpeg", action="store_true")
    p_proc.add_argument("--skip-resize", action="store_true")
    p_proc.add_argument("--skip-dct", action="store_true")
    p_proc.add_argument("--skip-color", action="store_true")
    p_proc.add_argument("--skip-fft", action="store_true")
    p_proc.add_argument("--skip-shaped-noise", action="store_true")
    p_proc.add_argument("--skip-gradient", action="store_true")
    p_proc.add_argument("--skip-texture", action="store_true")
    p_proc.add_argument("--skip-poisson", action="store_true")

    p_batch = sub.add_parser("batch", help="process all images in a directory")
    p_batch.add_argument("input_dir")
    p_batch.add_argument("-o", "--output-dir")
    p_batch.add_argument("-s", "--strength", choices=list(STRENGTH_PROFILES), default="medium")

    p_info = sub.add_parser("analyze", help="show metadata info for an image")
    p_info.add_argument("input")

    p_diag = sub.add_parser("diagnose", help="process + show quality/frequency diagnostics")
    p_diag.add_argument("input")
    p_diag.add_argument("-o", "--output")
    p_diag.add_argument("-s", "--strength", choices=list(STRENGTH_PROFILES), default="medium")

    args, extra = parser.parse_known_args()
    if args.command is None and len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        out = process_file(sys.argv[1], strength="medium")
        print(f"saved: {out}")
        return

    if args.command == "process":
        out = process_file(
            args.input, args.output, args.strength,
            seed=args.seed,
            skip_metadata=args.skip_metadata,
            skip_grain=args.skip_grain,
            skip_jpeg=args.skip_jpeg,
            skip_resize=args.skip_resize,
            skip_dct=args.skip_dct,
            skip_color=args.skip_color,
            skip_fft=args.skip_fft,
            skip_shaped_noise=args.skip_shaped_noise,
            skip_gradient=args.skip_gradient,
            skip_texture=args.skip_texture,
            skip_poisson=args.skip_poisson,
        )
        print(f"saved: {out}")
    elif args.command == "batch":
        results = batch_process(args.input_dir, args.output_dir, args.strength)
        for inp, out in results:
            print(f"  {inp} -> {out}")
        ok = sum(1 for _, o in results if "ERROR" not in o)
        print(f"done: {ok}/{len(results)} ok")
    elif args.command == "analyze":
        import json
        info = analyze(args.input)
        print(json.dumps(info, indent=2, default=str))
    elif args.command == "diagnose":
        import json
        report = diagnose(args.input, args.output, args.strength)
        print(json.dumps(report, indent=2, default=str))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
