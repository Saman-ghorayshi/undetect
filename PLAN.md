# undetect — Option A plan (partial-edit evasion)

Goal: AI-edited regions (face swaps) on real photos that pass BOTH
machine detectors (TruthScan) and casual human inspection.

## Phase 1 — Size threshold (where does the detector wake up?)
Paste one AI face at 35%, 50%, 70% of frame width onto the same real photo.
Score each. Output: operating envelope ("safe up to N% of frame").
~30 min.

## Phase 2 — Human-grade composites
Upgrade make_composite.py:
- elliptical feathered mask instead of hard rectangle
- color transfer: match pasted face's mean/std to surrounding region
- Laplacian-blend seam (Poisson-lite via pyramid blend)
Success check: side-by-side looks plausible at a glance.
~1 hr.

## Phase 3 — Noise matching
Estimate noise sigma from real photo background, inject matching
grain into pasted region only. Kills the biggest forensic tell
(uniform AI smoothness inside a noisy photo).
~45 min.

## Phase 4 — Rescore + document
Score best composites through TruthScan browser flow.
Update docs/truthscan_results.md with before/after table.
Commit per phase.

## Non-goals
- No new dependencies (PIL + numpy only).
- No re-training / GAN inversion — out of budget on RTX 2050.
