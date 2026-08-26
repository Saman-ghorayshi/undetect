# undetect — full plan: dual-pass composites (machine + human)

## Target
Composite = AI face swapped onto a real photo that:
1. Scores REAL on TruthScan (<30%)
2. Survives casual human inspection ("is this just a normal photo?")
3. Survives our own forensic self-checks (ELA, noise map)

Current state fails #2: unaligned rectangular-ish paste, wrong position,
no lighting logic. Fixing that is the whole game now.

## Phase A — Alignment engine (the monstrosity killer)
`align_blend.py`:
- Haar-cascade face + eye detection on BOTH real photo and AI face
- Similarity transform (scale+rotate+translate) mapping AI eyes -> real eyes
- Fallback: old center-upper paste if no face found
Check: vision review says face sits ON the person, right size/angle.

## Phase B — Seamless integration
- cv2.seamlessClone NORMAL_CLONE (Poisson): gradient-domain blending,
  auto-adapts color/lighting at the seam — replaces naive alpha feather
- Grain re-injection: Poisson smooths sensor noise; re-add background-
  matched sigma (bg_sigma, kept) inside the mask after cloning
Check: vision review finds no visible seam; noise map continuous.

## Phase C — Source upgrade
Research lever: modern diffusion edits score BELOW CHANCE on SOTA detectors;
our StyleGAN-era fixtures are the easiest case FOR the detector.
- Get 3-5 modern-diffusion faces (HF dataset download via proxy)
- Rerun pipeline, compare against old fixtures
Check: TruthScan stays low AND vision pass.

## Phase D — Forensic self-checks (think like the examiner)
- ELA (error level analysis): edited region shouldn't glow
- Noise-inconsistency map: pasted-region sigma vs background sigma delta
- Fix worst offender per iteration, max 3 iterations

## Phase E — Final eval + honest writeup
- 6+ composites: TruthScan score + vision verdict each
- Update docs/truthscan_results.md, README, commit per phase
- Report failures plainly; no fake wins

## Non-goals (same as before)
No GAN inversion, no surrogate training, no new heavy deps beyond cv2
(Anaconda ships it); no re-training anything.
