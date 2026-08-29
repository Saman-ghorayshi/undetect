"""
plot_local_curve: read results/local_curve.csv and write
results/figs/local_curve.png — P(fake) vs edit-fraction for each detector.

If TruFor outputs (results/trufor_iou.csv) exist, add a twin-axis IoU line.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "local_curve.csv"
OUT = ROOT / "results" / "figs" / "local_curve.png"


def main():
    if not CSV.exists():
        print(f"missing {CSV}; run scripts/measure_local_curve.py first")
        return 1
    df = pd.read_csv(CSV)
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {"npr": "tab:blue", "ufd": "tab:orange", "clipdet": "tab:green"}
    for det, sub in df.groupby("detector"):
        agg = sub.groupby("frac")["p_fake"].mean()
        ax.plot(agg.index * 100, agg.values, "-o",
                label=det, color=colors.get(det, "tab:gray"))
    ax.axhline(0.5, color="red", ls=":", lw=1, label="fake threshold")
    ax.set_xlabel("AI face area fraction (%)")
    ax.set_ylabel("P(fake)  [0=real, 1=fake]")
    ax.set_title("Detector blind-spot curve: open-source SOTA on local composites")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(-2, 55)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT, dpi=130)
    print(f"wrote {OUT}")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
