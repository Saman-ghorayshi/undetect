# undetect — Partial-Edit AI Detector Blind-Spot Benchmark

<p align="left">
  <a href="https://saman-ghorayshi.github.io/undetect/"><img alt="Research Page" src="https://img.shields.io/badge/research%20page-live-3fb97a"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776ab">
  <img alt="Detectors" src="https://img.shields.io/badge/SOTA-NPR%20(CVPR%20'24)%20%C2%B7%20UFD%20(CVPR%20'23)-2b6cb0">
  <img alt="Tests" src="https://img.shields.io/badge/tests-60%20pytest-2ea44f">
</p>

[Research Page](https://saman-ghorayshi.github.io/undetect/) · [Measured Results (`local_curve.csv`)](results/local_curve.csv)

<p align="center">
  <img src="docs/preview.png" alt="undetect optical darkroom lab live preview" width="860">
</p>

This repository measures where whole-image AI-image detectors go blind on localized partial edits, using free, local, reproducible open-source SOTA detectors instead of paid commercial APIs.

```mermaid
flowchart LR
    PAIR["Real + AI Face Pairs"] --> ALIGN["align_blend.py<br/>Eye Align + Poisson Blend + Grain"]
    ALIGN --> SWEEP["sweep_composites.py<br/>Edit Fractions: 2% · 5% · 12% · 25% · 50%"]
    SWEEP --> SCORE["measure_local_curve.py<br/>NPR (CVPR '24) &amp; UFD (CVPR '23)"]
    SCORE --> PLOT["results/figs/local_curve.png<br/>+ results/local_curve.csv"]
```

Two pipelines live here:

1. `align_blend.py` — the legitimate core. Aligns an AI-generated face to a
   real photo (haar eye detection + similarity transform), Poisson-blends
   it, re-injects background-matched grain. Produces composites whose
   *edit fraction* (AI area / real area) you control.

2. `undetect.py` — the legacy perturbation pipeline. Kept for the 60 tests
   it passes. The original docstring claimed it implemented FBA2D and FGM
   attacks; those were cargo-cult citations and have been corrected — see
   `tests/test_guardrails.py::test_no_misattributed_attacks`.

Plus a measurement harness built on top of `align_blend.py`:

- `scripts/sweep_composites.py` — generates composites at edit fractions
  {2, 5, 12, 25, 50}% paired with binary masks.
- `scripts/measure_local_curve.py` — scores every composite on NPR
  (CVPR 2024) and UniversalFakeDetect (CVPR 2023), local open-source SOTA.
- `scripts/plot_local_curve.py` — writes `results/figs/local_curve.png`.

The deliverable is the **blind-spot curve** in `results/figs/local_curve.png`
plus `results/local_curve.csv` — not an evasion tool.

## Headline finding

Across edit fractions {2, 5, 12, 25, 50}% on 30 composites, both NPR
and UFD read the composites as real with P(fake) far below the 0.5
threshold:

- NPR mean P(fake) ≈ 0.17 across every fraction.
- UFD mean P(fake) ≈ 0.39 across every fraction.

Both detectors miss partial edits entirely — the structural blind spot
holds across two independent open-source SOTA models, not just one paid
commercial API.

## What worked, what didn't (the honest read)

| Method                                    | Result          |
|-------------------------------------------|-----------------|
| `undetect.py` (legacy pipeline, 60 tests) | No detector movement on 2026-era SOTA |
| `align_blend.py` partial-edit composite    | Bypasses whole-image detectors       |

The legacy pipeline runs fine and visibly modifies images. It does not move
the detector verdict. The composite approach works because it attacks the
right problem — the *structural* limitation of whole-image detectors, not
any pixel-level perturbation.

## What this is NOT

- Not an "undetect" tool.
- Not a fraud kit. The plan's recommended next step (TruFor localization,
  gated weights) would catch every composite this repo produces.
- Not a substitute for `pip install detect-ai-image` libraries.

## Running it

The legacy pipeline:
```
python undetect.py process input.jpg -o output.jpg --strength medium
```

The face-swap (legitimate core):
```
python align_blend.py                  # writes test_images_real/aligned/
python forensic_check.py test_images_real/aligned
```

The blind-spot measurement harness:
```
# 1. populate data/real/ and data/ai/ (FFHQ + AI face pairs)
cp test_images_real/real/*.jpg data/real/
cp test_images/ai_face_*.jpg data/ai/

# 2. generate the partial-edit sweep
python scripts/sweep_composites.py

# 3. score every cell on local open-source SOTA
python scripts/measure_local_curve.py

# 4. plot the curve
python scripts/plot_local_curve.py
```

Requires `third_party/NPR/`, `third_party/UFD/`, and `third_party/CLIPDet/` cloned locally from the upstream CVPR repositories listed in [References](#references).

## Tests

```
python -m pytest tests/ -v
```

60 tests, all green. The guardrails in `tests/test_guardrails.py` enforce
the plan's hard rules:

- No simulated PRNU / Bayer mosaic / sensor noise injection.
- No fake EXIF (commercial APIs ignore it).
- No TPDNE / Picsum in the data tree.
- `align_blend()` must accept `target_fraction`.
- The detection harness must import + load NPR.

## Repo structure

```
align_blend.py            face-swap with eye alignment + Poisson blend
undetect.py               legacy perturbation pipeline (60 tests)
forensic_check.py         ELA + noise-map self-check
make_blend.py             bg_sigma estimator (used by align_blend)
process_masked.py         crop-and-paste perturbation (legacy)
make_sizetest.py         threshold-finding helper (legacy)

src/aigi_bs/
  api/local_detectors.py  NPR + UFD (+ CLIPDet) wrappers

scripts/
  sweep_composites.py     edit-fraction sweep driver
  measure_local_curve.py  scores every composite on local SOTA
  plot_local_curve.py     writes the divergence plot

third_party/              vendored repos: NPR, UFD, CLIPDet, TruFor
data/composites/          generated composites + masks (gitignored)
results/local_curve.csv   measurements (committed)
results/figs/local_curve.png   the headline figure (committed)

tests/
  test_undetect.py        55 tests on the legacy pipeline
  test_guardrails.py      5 tests enforcing the plan's rules
  conftest.py             makes src/ importable
```

## License

Do whatever you want with this code. The lesson is the documented result,
not the tools.

## References

- Plan: `plannew.txt` (kept verbatim; the reframe from "undetect tool" to
  "blind-spot measurement harness").
- Open-source SOTA: `chuangchuangtan/NPR-DeepfakeDetection` (CVPR 2024),
  `WisconsinAIVision/UniversalFakeDetect` (CVPR 2023),
  `grip-unina/ClipBased-SyntheticImageDetection` (CVPR 2024),
  `grip-unina/TruFor` (CVPR 2023, weights gated — deferred).
- Literature on partial-edit blindness: `Pandolfini et al., 2025`,
  `B-Free (CVPR 2025)`, `Deepfake-Eval-2024`.
- Detector docs: Sightengine ignores EXIF; Copyleaks reads C2PA.
