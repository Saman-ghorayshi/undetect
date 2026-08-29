"""
Local SOTA AIGI detectors wrapped as a uniform DetectorABC.

All three are imported in-process (no subprocess overhead), each loads its
own weights, returns P(fake) in [0,1]. TruFor (localization ceiling) is
in a separate module because its return type differs.

Detectors:
  NPR          chuangchuangtan/NPR-DeepfakeDetection  (ResNet50, bundled NPR.pth)
  UniversalFakeDetect  WisconsinAIVision/UniversalFakeDetect  (CLIP ViT-L/14 linear probe)
  CLIPDet      grip-unina/ClipBased-SyntheticImageDetection  (CLIP ViT-L/14 linear probe,
              auto-downloads 1.7GB backbone; opt-in via all_detectors())

Skip TruFor here: weights are gated behind a download link (not redistributed).
The plan calls TruFor the localization ceiling; that's deferred — see README.
"""
from __future__ import annotations
import sys, time, hashlib, io
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Protocol
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[3]  # repo root (src/aigi_bs/api/.. -> repo)
THIRD = ROOT / "third_party"

# Make repos importable. NPR's `from networks.resnet import resnet50` resolves
# via `third_party/NPR/networks` — put NPR FIRST so its `networks` wins over
# the also-existing third_party/{UFD,CLIPDet}/networks packages (which would
# otherwise shadow it via sys.path ordering).
NPR_PATH = str(ROOT / "third_party" / "NPR")
if NPR_PATH not in sys.path:
    sys.path.insert(0, NPR_PATH)
for sub in ("UFD", "CLIPDet"):
    p = str(ROOT / "third_party" / sub)
    if p not in sys.path:
        sys.path.append(p)


@dataclass
class Verdict:
    detector: str
    score: float          # P(fake) in [0,1], NaN on error
    label: str            # "real" | "fake" | "uncertain" | "error"
    latency_ms: float
    sha256: str
    error: str | None = None

    def to_row(self, **extra):
        d = asdict(self)
        d.update(extra)
        return d


class DetectorABC(Protocol):
    name: str
    def predict(self, img: Image.Image) -> Verdict: ...


def _label_from(score: float) -> str:
    if score != score:  # NaN
        return "error"
    if score >= 0.5:
        return "fake"
    return "real"


def _hash_jpeg(img: Image.Image, q: int = 95) -> tuple[bytes, str]:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=q)
    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest()


# -------- NPR ---------------------------------------------------------------

class NPRDetector:
    name = "npr"
    def __init__(self, model_path: Path | None = None):
        import torch  # noqa: F401
        from networks.resnet import resnet50
        ckpt = model_path or (THIRD / "NPR" / "NPR.pth")
        sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        # weights may be saved as raw state_dict, dict with 'model', or DataParallel
        raw = sd.get("model", sd) if isinstance(sd, dict) else sd
        if any(k.startswith("module.") for k in raw):
            raw = {k.removeprefix("module."): v for k, v in raw.items()}
        self.model = resnet50(num_classes=1)
        self.model.load_state_dict(raw, strict=True)
        self.model.eval()
        import torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        # ResNet50 standard ImageNet normalization, 224 input
        from torchvision import transforms
        self.tx = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def predict(self, img: Image.Image) -> Verdict:
        import torch
        _, sha = _hash_jpeg(img)
        t0 = time.time()
        try:
            x = self.tx(img.convert("RGB")).unsqueeze(0).to(self.device)
            with torch.no_grad():
                p = float(torch.sigmoid(self.model(x)).flatten()[0].item())
            return Verdict(self.name, p, _label_from(p),
                           (time.time() - t0) * 1000, sha)
        except Exception as e:
            return Verdict(self.name, float("nan"), "error", 0.0, sha, str(e))


# -------- UniversalFakeDetect ----------------------------------------------

class UFDDetector:
    name = "ufd"
    def __init__(self, ckpt_path: Path | None = None,
                 arch: str = "CLIP:ViT-L/14"):
        import torch
        from models import get_model
        ckpt = ckpt_path or (THIRD / "UFD" / "pretrained_weights" / "fc_weights.pth")
        # weights_only=False for the older pickled checkpoints
        sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        self.model = get_model(arch)
        # keys are 'weight'/'bias' (linear probe over CLIP features)
        if "fc.weight" in sd:
            self.model.fc.weight.data = sd["fc.weight"]
            self.model.fc.bias.data = sd["fc.bias"]
        else:
            self.model.fc.weight.data = sd["weight"]
            self.model.fc.bias.data = sd["bias"]
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        from torchvision import transforms
        # CLIP normalization per validate.py
        mean = [0.48145466, 0.4578275, 0.40821073]
        std = [0.26862954, 0.26130258, 0.27577711]
        self.tx = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    def predict(self, img: Image.Image) -> Verdict:
        import torch
        _, sha = _hash_jpeg(img)
        t0 = time.time()
        try:
            x = self.tx(img.convert("RGB")).unsqueeze(0).to(self.device)
            with torch.no_grad():
                p = float(torch.sigmoid(self.model(x)).flatten()[0].item())
            return Verdict(self.name, p, _label_from(p),
                           (time.time() - t0) * 1000, sha)
        except Exception as e:
            return Verdict(self.name, float("nan"), "error", 0.0, sha, str(e))


# -------- CLIPDet (Cozzolino) ----------------------------------------------

class CLIPDetDetector:
    name = "clipdet"
    def __init__(self, weights_dir: Path | None = None):
        import torch
        # CLIPDet lives in third_party/CLIPDet which has its own `networks/`
        # package; we have to temporarily put CLIPDet first on sys.path so its
        # `networks` wins over third_party/NPR/networks (already at [0]).
        clip_path = str(THIRD / "CLIPDet")
        saved_first = sys.path[0]
        try:
            if saved_first != clip_path:
                sys.path.insert(0, clip_path)
            from networks import create_architecture, load_weights  # noqa
        finally:
            # restore NPR-first for other detector inits
            if saved_first in sys.path and sys.path[0] != saved_first:
                sys.path.remove(clip_path)
                sys.path.insert(0, saved_first)
        from torchvision.transforms import Resize, CenterCrop, Compose, InterpolationMode
        from utils.processing import make_normalize
        wd = weights_dir or (THIRD / "CLIPDet" / "weights" / "clipdet_latent10k")
        wd = Path(wd)
        arch = "opencliplinearnext_clipL14commonpool"
        self.model = load_weights(create_architecture(arch), str(wd / "weights.pth"))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.tx = Compose([
            Resize(224, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(224),
            make_normalize("clip"),
        ])

    def predict(self, img: Image.Image) -> Verdict:
        import torch
        _, sha = _hash_jpeg(img)
        t0 = time.time()
        try:
            x = self.tx(img.convert("RGB")).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logit = float(self.model(x).flatten()[0].item())
            # model is a binary classifier; logit -> sigmoid -> P(fake)
            import math
            p = 1.0 / (1.0 + math.exp(-logit))
            return Verdict(self.name, p, _label_from(p),
                           (time.time() - t0) * 1000, sha)
        except Exception as e:
            return Verdict(self.name, float("nan"), "error", 0.0, sha, str(e))


def all_detectors():
    """Construct every detector that can be loaded. Skips on ImportError.
    CLIPDet is opt-in (CLIP-ViT-L-14-commonpool is 1.7GB; needs disk + bandwidth).
    """
    out = []
    for cls in (NPRDetector, UFDDetector):
        try:
            out.append(cls())
            print(f"  loaded: {cls.__name__}")
        except Exception as e:
            print(f"  skipped {cls.__name__}: {e}")
    try:
        out.append(CLIPDetDetector())
        print("  loaded: CLIPDetDetector")
    except Exception as e:
        print(f"  skipped CLIPDetDetector: {e}")
    return out


if __name__ == "__main__":
    # Smoke test: load each detector and run on one real + one composite
    from PIL import Image
    print("loading detectors...")
    dets = all_detectors()
    real = next((ROOT / "data" / "real").glob("*.jpg"), None)
    comp = next((ROOT / "data" / "composites" / "comp_face_25").glob("*.jpg"), None)
    for d in dets:
        for label, p in [("real", real), ("comp", comp)]:
            if p is None:
                continue
            v = d.predict(Image.open(p))
            print(f"  {d.name:8s} {label}: score={v.score:.3f} label={v.label}"
                  f" latency={v.latency_ms:.0f}ms err={v.error}")
