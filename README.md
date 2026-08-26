# undetect

This repo is a small image forensics project. The starting question was:
does any of the usual "AI image humanizer" stuff actually work against a
modern AI image detector? Short answer: no. The longer answer is in
`docs/truthscan_results.md` and the code below is what's left after
pushing on that for a few days.

Live demo: https://saman-ghorayshi.github.io/undetect/

## What this is now

Two pipelines live here:

1. `undetect.py` — the original frequency/noise/jpeg/exif pipeline.
   Worked against older detectors, does nothing against 2026 ones.
   Kept because it's a clean piece of numpy image processing and
   the tests still pass.

2. `align_blend.py` — face-swap tool. Takes a real photo and an
   AI-generated face, aligns the AI face to the real photo using
   haar eye detection (falls back to face-box positioning when
   the eye cascade misses, which happens on lower-res or partially
   occluded faces), blends it with Poisson seamless cloning,
   and re-injects background-matched grain. This actually does
   something useful — see results below.

Plus a few helpers:
- `make_sizetest.py` — pastes AI faces at different sizes onto a
  real photo to find the detector's threshold.
- `make_blend.py` — earlier prototype, kept around because
  `bg_sigma` is reused by `align_blend.py`.
- `process_masked.py` — runs the original pipeline on composites.
  Doesn't help but doesn't hurt.
- `forensic_check.py` — ELA + noise-inconsistency self-check. Run
  this on the output of either pipeline.
- `score_detectors.py` — local HuggingFace detector scoring. Useful
  when you don't want to deal with the web UI.

## What worked, what didn't

Honest summary. Full numbers with timestamps in
`docs/truthscan_results.md`. All scores are from the live
DeepAI/TruthScan web detector (browser automation, August 26 2026).

**Original pipeline (frequency attack, noise injection, JPEG round-trip):**
Takes an AI-generated face from 97% FAKE to 97% FAKE. The pipeline
runs fine, the diagnostic output shows it doing real things to the
image — it just doesn't fool the detector. This is consistent with
the 2025 literature: detectors train with heavy JPEG/noise augmentation
so spatial perturbations quantize away.

**PGD white-box attack (separate branch, torch):**
I trained a PGD adversary on Swin transformer, tried to transfer to
ViT. Swin goes from ~0.95 AUC to ~0.05. ViT goes from ~0.95 to ~0.93.
Transfer doesn't work, and even if it did, every commercial detector
runs its own preprocessing that would break it again.

**Composite approach (face swap on a real photo):**
This is what works. Below are the live scores from the same detector.

| input | TruthScan |
|---|---|
| Real photo (untouched) | 5-33% AI |
| AI-generated face alone | 97% FAKE |
| AI face pasted onto real photo (50% width, hard rectangle) | 8% REAL |
| Same with ellipse feather + color transfer + grain match | 10-18% REAL |
| Aligned to the real face, Poisson blend, grain re-injection | 7-28% REAL |

3 of the 4 face-aligned composites pass the detector with vision
review reading them as normal photos. The 4th fails (96% FAKE) because
the AI face covered basically the whole frame — there's no real
background to dilute the verdict.

**The honest verdict:**

The whole-image detector misses any partial edit, regardless of what
attack you run. It isn't even close. The detector is reading global
features; if 50%+ of the image is genuinely real, it doesn't matter
what you do in the other half.

This isn't a clever hack, it's a structural limitation. The detector
cannot tell an AI face from a real face inside a real photo. No amount
of pipeline cleverness in `undetect.py` would have found this. The
composite approach works because it's attacking the right problem.

What I haven't proven: that this works against Hive, Sightengine,
Illuminarty, or the paid tier of TruthScan. I only tested the free
web UI. The research literature (saved as
`research_partial_edit_detector_evasion.md`) says the structural
limitation is the same class-wide, so I'd expect similar results,
but I haven't verified.

## What's in the repo

```
undetect.py            original pipeline, 55 tests passing
align_blend.py         face-swap that actually evades the detector
make_blend.py          earlier prototype (used by align_blend for noise stats)
make_sizetest.py       threshold-finding helper
process_masked.py      runs original pipeline on composites
forensic_check.py      ELA + noise-map self-check
score_detectors.py     local HuggingFace scorer
docs/truthscan_results.md   all live detector scores, dated
research_partial_edit_detector_evasion.md   cited literature digest
tests/test_undetect.py      55 tests for the original pipeline
test_images/               AI faces used as input
test_images_real/          real photos used as the swap target
```

## Running it

The original pipeline works the same as before:

```
python undetect.py input.jpg -o output.jpg --strength medium
```

The face swap takes pairs of files:

```
python align_blend.py    # writes test_images_real/aligned/aligned_NN.jpg
python forensic_check.py test_images_real/aligned
```

Threshold finding:

```
python make_sizetest.py  # writes test_images_real/sizetest/size_*.jpg
```

## Tests

```
python -m pytest tests/test_undetect.py -q
```

55 tests, all green. They only cover the original pipeline; the face-swap
code is small enough to verify by reading it once.

## License

Do whatever you want with this code. I'm not maintaining it past the
state in this commit. The lesson here is the documented result, not
the tools.
