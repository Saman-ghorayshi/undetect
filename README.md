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

Three strength presets (light/medium/heavy) trade detection disruption for image quality.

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

Tested on a 1024x1024 AI face from thispersondoesnotexist.com (StyleGAN) using the `diagnose` command:

| Strength | PSNR | Brightness delta | Sharpness delta | Band reduction | Quality OK |
|----------|------|------------------|-----------------|----------------|------------|
| light    | 36.0 dB | -2.76 | +0.2% | 58% | yes |
| medium   | 34.0 dB | -2.58 | +10.4% | 73% | yes |
| heavy    | 32.4 dB | -2.54 | +24.3% | 76% | yes |

PSNR went up from 32.0 dB (old pipeline) to 34.0 dB (new pipeline) on medium strength, while removing 73% of the mid-high frequency band energy where AI fingerprints concentrate. The sharpness actually went up because the shaped noise injection adds authentic high-frequency detail.

Previously tested against DeepAI AI Image Detector (https://deepai.org/ai-image-detector):

| Image | Before | After (medium) | Classification |
|-------|--------|----------------|-----------------|
| Synthetic gradient | 56.5% AI | 38.8% Real | flipped |
| Real AI portrait | 97.0% AI | 19.0% Real | flipped |

## Tests

```
python -m pytest tests/ -v
```

43 tests covering every pipeline stage, edge cases, CLI smoke tests, and quality assertions. CI runs on GitHub Actions.

## What this does and does not do

This tool reduces detection scores against common detectors by attacking the frequency-domain fingerprints they rely on. The FFT frequency attack is black-box — it does not need access to detector model internals, which makes it practical against closed APIs (Hive, Sightengine, DeepAI).

It is not a guarantee against all detectors. Adversarial evasion is an arms race: new detector models can adapt to these techniques. The frequency-domain approach is proven effective by published research (FBA2D achieved high evasion rates against multiple detectors in black-box settings), but a detector specifically trained on this attack pattern could counter it.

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

## License

MIT
