"""
measure_local_curve: score every composite cell on NPR + UFD (+ optional
CLIPDet). Writes results/local_curve.csv with one row per (image, detector).

Columns (stable, downstream plotting depends on these):
    frac, image, detector, p_fake, label, latency_ms, sha256, error, run_ts
"""
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aigi_bs.api.local_detectors import all_detectors  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COMPOSITES = ROOT / "data" / "composites"
OUT = ROOT / "results" / "local_curve.csv"
FRACTIONS = [2, 5, 12, 25, 50]


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    dets = all_detectors()
    if not dets:
        print("no detectors loaded")
        return 1
    rows = 0
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frac", "image", "detector", "p_fake", "label",
                    "latency_ms", "sha256", "error", "run_ts"])
        ts = int(time.time())
        for pct in FRACTIONS:
            cell = COMPOSITES / f"comp_face_{pct}"
            for img_path in sorted(cell.glob("*.jpg")):
                img = Image.open(img_path).convert("RGB")
                for d in dets:
                    v = d.predict(img)
                    w.writerow([pct / 100.0, img_path.name, d.name,
                                f"{v.score:.6f}", v.label,
                                f"{v.latency_ms:.1f}", v.sha256[:16],
                                v.error or "", ts])
                    rows += 1
                print(f"  {img_path.name}: done")
    print(f"\nwrote {rows} rows -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
