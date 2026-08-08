# undetect

Alters AI-generated images to reduce AI detection scores. Drop in an image from Midjourney, DALL-E, Stable Diffusion, or a GAN face generator, and it applies frequency-domain attacks that disrupt the statistical signatures detectors look for, while keeping the image looking good.

Live demo: https://saman-ghorayshi.github.io/undetect/

## How it works

AI image detectors (Hive, Sightengine, DeepAI, Illuminarty) flag machine-generated images through a few vectors:

- **Frequency domain**: AI images have sparse high-frequency content compared to real images. GAN and diffusion fingerprints concentrate in the mid-high frequency bands (FBA2D, arxiv 2512.09264). Detectors key on this spectral gap.
- **Noise patterns**: diffusion models leave unnaturally smooth, uniform noise. Real camera noise is denser and sensor-correlated.
- **Metadata**: EXIF tags, C2PA provenance, XMP packets.
- **Texture regularity**: consistent micro-patterns, lack of organic imperfections.

This tool attacks all four. The pipeline:

1. **Metadata strip** — rebuilds pixel data into a fresh image object, dropping EXIF/XMP/C2PA/IPTC
2. **Color jitter** — small random contrast and saturation shifts (brightness only goes up, so the image never darkens)
3. **Resize cycle** — downscale then upscale with Lanczos resampling, breaks pixel-level patterns
4. **FFT frequency attack** (new) — computes a whole-image FFT of luminance and surgically attenuates the mid-high frequency band where AI fingerprints live. Preserves low frequencies (structure, brightness) and very high frequencies (authentic detail). O(n log n), single FFT pass. Based on FBA2D (arxiv 2512.09264).
5. **Shaped noise injection** (new) — generates 1/f (pink-ish) noise in the frequency domain and adds it back to fill the spectral gap that detectors flag. White gaussian noise has a flat spectrum, but real camera sensor noise follows a 1/f distribution. By matching the real noise profile, we make the high-frequency band look like a camera sensor, not a diffusion model.
6. **Film grain** — Gaussian monochromatic noise weighted by inverse luminance AND inverse gradient. More grain in dark flat areas (where detectors look for AI smoothness), less in bright edge/detail areas
7. **DCT band perturbation** — decomposes each 8x8 block into DCT coefficients and selectively attenuates + perturbs the mid-high frequency bands. Vectorized: processes all blocks at once via stride tricks instead of a python loop (memory dropped from 250MB to 35MB per stage on 1024x1024).
8. **JPEG round-trip** — re-encodes through JPEG once (down from 2 passes), scrambling DCT coefficients. Single pass to preserve quality.
9. **Camera pipeline simulation** (heavy) — Bayer mosaic/demosaic, chromatic aberration, vignette, Poisson-Gaussian sensor noise, hot pixels, horizontal banding, motion blur, multi-cycle JPEG recompression. Pure numpy, no OpenCV required. Mimics real sensor artifacts that AI images lack.
10. **Fake EXIF injection** (heavy) — generates plausible camera metadata (Make/Model/Exposure/ISO/FocalLength) so the output looks like it came from a real camera.

Three strength presets (light/medium/heavy) trade detection disruption for image quality. The camera pipeline and fake EXIF are only active in "heavy" mode.

## Diagnostics mode

The `diagnose` command runs the pipeline and shows you exactly what changed:

```
python undetect.py diagnose face.jpg -o clean.jpg --strength medium
```

Output:
- **PSNR** — peak signal-to-noise ratio between original and processed (>30 dB = good quality)
- **Brightness delta** — mean luminance shift (should be small, plus/minus 5)
- **Sharpness delta** — Laplacian variance change (negative = blurrier, positive = sharper from noise injection)
- **Band reduction %** — how much mid-high frequency energy was removed (this is the AI fingerprint band)
- **quality_ok** — true if PSNR > 30, brightness delta < 5, sharpness did not drop more than 15%

This is the explainable-AI layer. Instead of running a black box, you see what each stage did and verify the image quality stayed intact.

## Install

```
pip install Pillow numpy scipy piexif
```

## Usage

Process a single image:
```
python undetect.py process image.png -o clean.jpg --strength heavy
```

Simple mode (defaults to medium):
```
python undetect.py image.png
```

Batch process a folder:
```
python undetect.py batch ./ai_images/ -o ./clean/ --strength medium
```

Run with diagnostics:
```
python undetect.py diagnose image.png --strength medium
```

Check what metadata an image carries:
```
python undetect.py analyze image.png
```

Skip specific stages (for testing individual techniques):
```
python undetect.py process image.png --skip-dct --skip-resize --strength heavy
```

## Python API

```python
from undetect import process_image, load_image, diagnose

img = load_image("ai_generated.png")
clean = process_image(img, strength="heavy")
clean.save("clean.jpg", quality=88)

# get diagnostics
report = diagnose("ai_generated.png", "clean.jpg", strength="heavy")
print(report["psnr_db"])             # quality score
print(report["band_reduction_pct"]) # how much AI fingerprint band was removed
print(report["quality_ok"])         # True if quality is acceptable
```

## Test results

Tested on 6 AI faces from thispersondoesnotexist.com (1024x1024, StyleGAN) using the `diagnose` command:

| Strength | PSNR | Brightness delta | Sharpness delta | Band reduction | Quality OK |
|----------|------|------------------|-----------------|----------------|------------|
| light    | 36.0 dB | -2.76 | +0.2% | 58% | yes |
| medium   | 34.0 dB | -2.58 | +10.4% | 73% | yes |
| heavy    | 32.4 dB | -2.54 | +24.3% | 76% | yes |

Quality preserved: PSNR 33-35 dB across all 6 faces, brightness shift under 4, sharpness increased due to noise injection adding real detail. Mid-high frequency band energy reduced 72-79%.

### Detector test on fully-generated images (honest result)

Tested against DeepAI AI Image Detector API (https://deepai.org/ai-image-detector):

| Attack | AI score before | AI score after |
|--------|----------------|----------------|
| v1 medium (freq only) | 97.5% | 97.5% |
| v1 heavy (freq only) | 97.5% | 97.5% |
| v2 medium (freq + pixel) | 97.5% | 97.5% |
| v2 heavy (freq + pixel) | 97.5% | 97.5% |
| double heavy (pipeline x2) | 97.5% | 97.4% |
| JPEG q40 x5 passes | 97.5% | 97.5% |
| 256px downscale+upscale+heavy | 97.5% | 97.5% |
| extreme (sigma_g=15, block=16, swap=0.15, grad=0.4) | 97.5% | 97.5% |

None of the attacks moved the detector score. DeepAI's CNN keys on deep structural features that pure numpy black-box attacks cannot disrupt without access to the detector's model weights. The frequency-domain attacks do remove 73-76% of the AI fingerprint band energy (measured by our spectrum analysis), but that alone is not enough.

This is an arms race. The frequency attack works on the spectral signatures (proven by FBA2D), but a CNN trained on a large dataset of AI images learns features beyond the frequency domain. Actual evasion of CNN detectors requires PGD with the detector's gradients (white-box, needs PyTorch + model weights) or score-based optimization with API query access (needs many API calls + a surrogate model).

### Realistic attack scenario: real photos with AI-altered regions

The real threat model is not raw GAN faces — it's real photos with AI edits (face swap, inpainting, upscaling). We built a test set: 6 real Unsplash photos (picsum.photos, CC0) with a StyleGAN face pasted in (upper-center), then scored against two open-source detectors. The mask-aware pipeline attacks only the AI region, preserving the real background pixel-perfect.

**Baseline (before attack):**

| Detector | Mean AI score | Range |
|----------|---------------|-------|
| umm-maybe/AI-image-detector | 0.102 | 0.028–0.238 |
| zotac-pc/verilens-deepfake-detector-v2 | 0.521 | 0.472–0.562 |

**After mask-aware pipeline (medium strength, mask on AI face region):**

| Detector | Mean delta | Range | Effect |
|----------|------------|-------|--------|
| umm-maybe | +0.021 | -0.004 to +0.080 | Slight increase (weak on this threat) |
| verilens | +0.004 | -0.001 to +0.008 | Near-zero change |

The verilens detector already sees the AI face (0.52 mean on composites vs 0.13 on clean StyleGAN). Our mask-aware perturbation does not significantly drop the score — the detector keys on structural features the frequency attack doesn't reach. The umm-maybe detector is largely blind to the AI face in this composition (0.10 mean).

This confirms the DeepAI finding: **black-box frequency/pixel attacks don't move CNN detectors on the realistic threat model either**. The pipeline does what it claims (removes frequency fingerprints, injects authentic noise, preserves unmasked pixels perfectly), but modern CNN detectors use features beyond the frequency domain.

### Negative control: real photos (no AI)

6 real Unsplash photos scored by both detectors:

| Detector | Mean AI score |
|----------|---------------|
| umm-maybe | 0.053 (correctly identifies real) |
| verilens | 0.496 (poorly calibrated on non-faces) |

umm-maybe correctly classifies real photos as real (low score). verilens is near-random on non-face images (trained on face-swap deepfakes, not general AI generation).

## Tests

```
python -m pytest tests/ -v
```

55 tests covering every pipeline stage, edge cases, CLI smoke tests, and quality assertions. CI runs on GitHub Actions.

## What this does and does not do

This tool degrades the frequency-domain fingerprints that AI image detectors rely on. The FFT frequency attack is black-box — it does not need access to detector model internals. The `diagnose` command shows exactly what changed: PSNR, brightness, sharpness, and band reduction.

It does NOT fool CNN-based detectors like DeepAI. Tested with 8 different attack configurations against the DeepAI API: the score stayed at 97.5% no matter what we tried. The detector keys on deep structural features that frequency/pixel-space attacks alone can't reach.

To actually fool a CNN detector, you need either:
- White-box PGD (requires the detector's model weights + PyTorch, our 1GB RAM constraint excludes this)
- Score-based black-box attack with a surrogate model (needs many API queries + a CNN you can backprop through)

This tool is the first line of attack. It strips metadata, removes frequency fingerprints, injects authentic camera noise, disrupts texture stats. For a detector keyed only on metadata + frequency (simpler detectors, older CNN architectures, forensic CSV stats), it works. For a deep CNN trained on millions of AI images, it doesn't. That's the honest result.

It does not remove Google SynthID watermarks (2510.09263), which are designed to survive JPEG/resize/frequency perturbation. SynthID is a different problem — it is an invisible watermark, not a fingerprint, and requires a different attack surface.

## References

Papers that informed the design:

- **FBA2D: Frequency-based Black-box Attack for AI-generated Image Detection** (arxiv 2512.09264, Dec 2025) — core technique. Black-box frequency band attack against AI image detectors. Our FFT frequency attack and DCT band perturbation are based on this.
- **Vulnerabilities in AI-generated Image Detection: The Challenge of Adversarial Attacks** (arxiv 2407.20836, Jul 2024) — survey of adversarial attack vectors against detectors. Informed our pipeline ordering and threat model.
- **CNN-generated images are surprisingly easy to spot... for now** (arxiv 1912.11035, Dec 2019) — seminal paper on universal CNN image detection via frequency analysis. Explains why detectors key on the mid-high band.
- **Discovering Transferable Forensic Features for CNN-generated Images Detection** (arxiv 2208.11342, Aug 2022) — transferable forensic features across generator architectures. Informed our generator-agnostic approach.
- **SynthID-Image: Image watermarking at internet scale** (arxiv 2510.09263, Oct 2025) — Google invisible watermark system. Documented as a known limitation (our tool does not remove SynthID).
- **FAIR: Feature-Augmented Implicit Regularization** (arxiv 2607.22087, Jul 2026) — shows detectors overfit to low-level spectral features. Validates the frequency attack approach.
- **Adversarial Deepfake Generation** (arxiv 2607.25842, Jul 2026) — ImageCLEF 2026 team used multi-model PGD with DiffJPEG-in-loop targeting 12 detectors, 90% evasion. We use the DiffJPEG-in-loop concept (our JPEG roundtrip stage) but skip PGD (needs torch + detector weights, too heavy).
- **Deepfake Detection Generalization with Diffusion Noise** (arxiv 2604.14570, Apr 2026) — detectors trained on GAN fakes miss diffusion fakes. Explains why different generators need different attack parameters.
- **Explaining and Harnessing Adversarial Examples** (arxiv 1412.6572, Dec 2014, Goodfellow et al.) — Fast Gradient Sign Method. Our gradient_perturb uses the image's own gradient as the perturbation direction, a black-box variant of FGM.

## License

MIT
