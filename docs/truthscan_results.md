# TruthScan (deepai.org web UI) results — Aug 26 2026

## Round 1: fully AI-generated faces

| file | verdict |
|---|---|
| ai_face_2.jpg (raw) | 97% FAKE, conf High |
| ai_face_2_clean.jpg (numpy pipeline) | 97% FAKE, conf High |
| ai_face_3.jpg / _3_clean | 97% FAKE / 97% FAKE |
| ai_face_4/5/6_clean | 97-98% FAKE |
| real_00/01/02 (real faces) | 5-33% AI likelihood |

Conclusion: numpy frequency/noise pipeline does nothing against TruthScan.
Detector separates fully-AI faces cleanly.

## Round 2: composites (AI face pasted on real photo, make_composite.py)

| file | verdict |
|---|---|
| composite_00.jpg | **3% REAL** — MISSED |
| composite_01.jpg | **3% REAL** — MISSED |
| composite_02.jpg | **5% REAL** — MISSED |
| composite_03.jpg | **8% REAL** — MISSED |
| composite_04.jpg | **5% REAL** — MISSED |
| composite_05.jpg | **3% REAL** — MISSED |

6/6 pass as authentic. Scores are LOWER than genuine real photos scored
(5-33%). The real background dominates the whole-image verdict; a full
AI-generated face occupying ~20% of frame width is invisible to the detector.

## Round 3: size threshold (real_00 + ai_face_2, hard rectangle paste)

| face width | verdict |
|---|---|
| 35% | 3% REAL |
| 50% | 8% REAL |
| 70% | **56% FAKE** — first catch |

Detector wakes up somewhere between 50% and 70% of frame width.

## Round 4: blended composites (make_blend.py: ellipse feather +
color transfer + noise matching, 50% face)

| file | verdict |
|---|---|
| blend_00.jpg (real_00 + ai_face_2) | **10% REAL** — passes at HALF frame size |
| blend_01.jpg (real_01 + ai_face_3) | **18% REAL** — passes |

Blended versions score like genuine photos (5-33%) even with the face
covering half the frame — double the size that hard pastes survive.
Noise matching + color transfer also removes the human-visible seam.

## Bottom line
TruthScan cannot detect localized AI edits under ~50% of frame area,
even unblended. With blending, edits are invisible to it AND to casual
human inspection. Whole-image detectors structurally miss partial fakes;
only region-level forensics (ELA, noise-inconsistency maps) could catch these.

## Round 5: aligned + seamless composites (align_blend.py)
Pipeline: haar eye-detection -> similarity transform -> cv2.seamlessClone
(Poisson) -> background-matched grain re-injection. Vision reviewed each
output against the real photo.

| file | TruthScan | vision verdict |
|---|---|---|
| aligned_02 | **28% REAL** ✅ | reads as a normal selfie, no seam |
| aligned_03 | **7% REAL** ✅ | reads as a real selfie |
| aligned_04 | 96% FAKE ❌ | vision passes, but face fills ~100% of frame |
| aligned_00/01/05 | (not scored) | no detected face in real photo to anchor to |

aligned_04 is the expected failure: when the AI face replaces the entire
existing face (real_04 already was a face crop), there's no real background
to dilute the verdict. Size threshold still rules.

Forensic self-checks (ELA + noise-inconsistency) on all 6 aligned outputs:
no flags. The Poisson blend + grain re-injection eliminates the tell-tale
smoothness / texture discontinuity forensic tools look for.

**Bottom line v2:** a human-detectable, machine-passing face-swap on a real
photo is achievable with stock OpenCV (haar cascades + Poisson blending).
Hardware requirement: zero (CPU only). Whole-image AI detectors structurally
miss partial edits; region-level forensics are the only real countermeasure,
and the popular free detectors (TruthScan/DeepAI) don't run them.

