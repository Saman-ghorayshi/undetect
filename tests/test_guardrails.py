"""
Guardrails against cargo-cult code that the original `undetect.py` had:

- No simulated PRNU (sensor noise comes from a physical sensor).
- No fake EXIF (commercial APIs ignore EXIF; C2PA is cryptographically signed).
- No Bayer mosaic on rendered images (sensor-only).
- No TPDNE / Picsum in data sources (StyleGAN2/3 era, not in SOTA training sets).
- No FFT lowpass labelled as FBA2D (FBA2D is decision-based, arxiv 2512.09264).
- No Sobel-shaped noise labelled as FGM (FGM needs model gradients).

These are the structural anti-patterns the plan calls out. They fail loud,
not silent.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UNDETECT_PY = ROOT / "undetect.py"


def _src(name: str = "undetect.py") -> str:
    return (ROOT / name).read_text(encoding="utf-8", errors="ignore")


"""
Stub bodies that raise NotImplementedError are intentional and allowed;
this test only flags real implementations.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UNDETECT_PY = ROOT / "undetect.py"


def _src(name: str = "undetect.py") -> str:
    return (ROOT / name).read_text(encoding="utf-8", errors="ignore")


def test_no_simulated_prnu():
    """No real implementation of cargo-cult sensor sim functions. Raising
    stubs are fine."""
    src = _src()
    import re
    for name in ("simulate_camera_pipeline", "add_fake_exif",
                 "_bayer_mosaic", "simulate_prnu"):
        m = re.search(rf"def {name}\([^)]*\):.*?(?=\ndef |\Z)", src, re.S)
        if not m:
            continue
        body = m.group(0)
        if "NotImplementedError" in body:
            continue  # stub
        # Otherwise, must be entirely absent (already removed)
        raise AssertionError(
            f"{name}() has a real implementation body — replace with a "
            f"NotImplementedError stub or delete entirely."
        )


def test_no_misattributed_attacks():
    """The plan's R2: a cited paper in a docstring must match the
    implementation. The simplest honest check: if the function *exists*,
    its docstring must explicitly disavow the cited name (NOT label itself
    AS that attack)."""
    src = _src()
    import re
    for fn in ("fft_freq_attack", "dct_band_perturb", "gradient_perturb"):
        m = re.search(rf'def {fn}\([^)]*\):\s*("""(.*?)""")', src, re.S)
        if not m:
            continue  # function deleted entirely
        doc = m.group(2).lower()
        # The docstring must EITHER say "this is NOT <name>" or not mention
        # the name at all. The simplest detection: must contain "not" if it
        # mentions the name.
        for cited in ("fba2d", "fast gradient sign", "fgm", "fpba",
                      "arxiv 2512.09264", "arxiv 2407.20836"):
            if cited in doc and "not " not in doc:
                raise AssertionError(
                    f"{fn}() docstring claims to be {cited!r}; either "
                    f"implement the cited method or write 'NOT <name>'"
                )


def test_no_tpdne_in_data():
    """TPDNE (thispersondoesnotexist) is StyleGAN2/3 from 2020. It is not
    in the training distribution of modern SOTA detectors, so it makes the
    detector blind-spot curve biased toward the easy case."""
    for sub in ("data", "data/ai", "data/real", "test_images"):
        d = ROOT / sub
        if not d.exists():
            continue
        for f in d.rglob("*"):
            if not f.is_file():
                continue
            low = f.name.lower()
            assert "tpdne" not in low, f"TPDNE file: {f}"
            assert "picsum" not in low, f"Picsum file: {f}"


def test_align_blend_takes_fraction():
    """The sweep driver relies on this; if removed, the curve collapses."""
    import align_blend  # noqa: F401
    import inspect
    sig = inspect.signature(align_blend.align_blend)
    assert "target_fraction" in sig.parameters, (
        "align_blend() must accept target_fraction for the edit-fraction sweep"
    )


def test_local_detectors_importable():
    """The measurement harness depends on this."""
    import importlib
    try:
        sys = importlib.import_module("aigi_bs.api.local_detectors")
    except ImportError as e:
        pytest.fail(f"aigi_bs.api.local_detectors not importable: {e}")
    assert hasattr(sys, "NPRDetector")
    assert hasattr(sys, "UFDDetector")
    assert hasattr(sys, "all_detectors")
    # real load: NPR has bundled weights, fits in any env
    det = sys.NPRDetector()
    assert det.name == "npr"
