# undetect v3 — torch-based adversarial attack plan

## target machine
- Windows, 16GB RAM, 4GB VRAM GPU
- torch + torchvision (CUDA)
- this plan replaces the failed pure-numpy approach with gradient-based attacks

## what failed and why (read this first)

the existing codebase at the repo root has an 11-stage pure-numpy pipeline
(undetect.py, 732 lines) that does frequency-domain attacks + pixel-space
perturbations against AI image detectors. it was tested against DeepAI's
AI image detector API on 6 StyleGAN faces from thispersondoesnotexist.com.

result: detector score stayed at 97.5% AI across all 8 attack configurations,
including extreme settings (sigma_g=15, texture block=16, 256px downscale+upscale,
double pipeline, jpeg q40 x5). the CNN detector keys on deep structural features
that black-box numpy attacks cannot reach.

the frequency attacks do work at what they target: 67-76% mid-high band energy
reduction, measured by the diagnose() function. but that's not what the CNN
uses. this is consistent with research: ImageCLEF 2026 (arxiv 2607.25842)
achieved 90% evasion but needed torch + detector gradients (white-box PGD).

## the new approach: two-phase gradient attack

### phase 1: train a surrogate detector (white-box proxy)

the idea: we can't get DeepAI's model, but we can train a small CNN that
mimics its decision boundary. if our surrogate learns to classify
real vs AI faces similarly to DeepAI, then gradients from our surrogate
point in the direction that fools DeepAI too. this is called a "substitute
model attack" (papernot et al., arxiv 1602.02697).

**data collection:**
- AI faces: download 200-500 from thispersondoesnotexist.com
  (curl https://thispersondoesnotexist.com/random-person.jpeg, each visit
  gives a fresh 1024x1024 StyleGAN face)
- real faces: download 200-500 from a real face dataset
  options (no manual download needed):
    - AFLW (https://www.tugraz.at/institute/icg/research/team-bischof/lr/downloads/)
    - FFHQ real subset (filter from the NVIDIA flicker source)
    - or scrape from unsplash/pexels (or use the `picsum.photos/seed/N/1024/1024`
      trick — these are real photos, not AI)
    - simplest: use face-cropped photos from the LFW dataset
    (http://vis-www.cs.umass.edu/lfw/)
  target: ~300 real + ~300 AI, total 600 images. if download is slow,
  100+100 is enough to prove the concept.

**preprocessing:**
- all images resized to 256x256 (4GB VRAM can handle this, not 1024x1024 —
  a 1024x1024 CNN forward pass eats ~2.5GB activations, 256x256 eats ~150MB)
- normalized to [0,1] float32
- 80/20 train/val split
- augmentation: random flips, slight rotation (10deg), brightness jitter
- DATA LOADING NOTE: use ImageFolder structure:
    data/
      ai/      <- AI faces here
      real/    <- real faces here
  torch DataLoader, batch_size=32, num_workers=2

**surrogate model architecture:**
  small CNN, not ResNet. 4GB VRAM is tight. target ~2M params.
  ```
  Conv2d(3, 32, 3, padding=1) -> BN -> ReLU -> MaxPool2d(2)    # 256->128
  Conv2d(32, 64, 3, padding=1) -> BN -> ReLU -> MaxPool2d(2)   # 128->64
  Conv2d(64, 128, 3, padding=1) -> BN -> ReLU -> MaxPool2d(2)  # 64->32
  Conv2d(128, 256, 3, padding=1) -> BN -> ReLU -> MaxPool2d(2) # 32->16
  AdaptiveAvgPool2d(1) -> Flatten -> Linear(256, 1) -> Sigmoid
  ```
  binary classifier: output = probability image is AI-generated.
  this mirrors what DeepAI does (it's also a binary CNN).

**training:**
  - loss: BCEWithLogitsLoss
  - optimizer: Adam, lr=1e-3, weight_decay=1e-4
  - scheduler: ReduceLROnPlateau(patience=5, factor=0.5)
  - epochs: 30-50, early stopping on val loss (patience=10)
  - batch_size: 32 (at 256x256, this uses ~2.5GB VRAM — fits in 4GB)
  - target val accuracy: >90% (if the surrogate can't tell AI from real,
    its gradients won't guide us toward fooling DeepAI)

**validation against DeepAI:**
  - after training, run the surrogate on 10 AI faces and 10 real faces
  - also run those same 10 AI faces through DeepAI's API
  - check: does surrogate score correlate with DeepAI score?
    (both should score AI faces >90% and real faces <30%)
  - if correlation is bad, the surrogate isn't a good proxy — try:
    (a) more data, (b) deeper model, (c) different architecture (ResNet18)
  - API flow is documented in the existing codebase memory:
    POST image to api.deepai.org/ai-image-detector-upload, get id back,
    then POST {id: ...} to api.deepai.org/ai-image-detector-query,
    poll until status=done, result is 0-100 AI score

### phase 2: generate adversarial perturbations using the surrogate

now use the surrogate's gradients to craft perturbations that push the
surrogate toward predicting "real", hoping DeepAI follows.

**attack: PGD (Projected Gradient Descent)**
  - input: AI image x (256x256, [0,1])
  - objective: minimize surrogate(x + delta) where surrogate outputs P(AI)
    we want P(AI) to go toward 0
  - loss = surrogate(x + delta)  (we minimize this)
  - gradient: d(loss)/d(delta) via torch.autograd
  - update: delta = delta - lr * grad(delta), then project to epsilon ball
  - epsilon (perturbation budget): start at 8/255 (standard for visible-but-subtle),
    try 4/255 (imperceptible), 12/255, 16/255, 24/255
  - step size: epsilon/10 * 2 (standard PGD step)
  - iterations: 40 (standard), try 100 for stronger attack
  - projection: clip delta to [-epsilon, epsilon], clip (x+delta) to [0,1]

**critical: make perturbations survive JPEG (transferability)**
  DeepAI takes JPEG uploads. if our perturbation is fragile (destroyed by JPEG),
  it won't transfer. this is THE key problem. solution from ImageCLEF 2026:
  DiffJPEG-in-the-loop — make the JPEG compression differentiable and include
  it in the gradient computation.
  ```
  implementation: use the diffjpeg package (pip install diffjpeg) or implement
  a differentiable JPEG approximation:
    1. DCT (differentiable via torch DCT)
    2. quantization (soft quantization: replace round() with a differentiable
       approximation — tanh-based or straight-through estimator)
    3. IDCT
  put this between the perturbation and the surrogate:
    loss = surrogate(diffjpeg(x + delta))
  now gradients flow through JPEG, so PGD learns perturbations that survive it.
  ```
  if diffjpeg isn't available, a simpler proxy: differentiable Gaussian blur
  + differentiable resizing (F.interpolate with mode='bilinear'). this mimics
  the "lossy" nature of JPEG without being exact. less effective but
  still helps transferability vs. no robustness training.

**attack variants to try (ranked by expected effectiveness):**
  1. PGD on surrogate, JPEG-in-loop, epsilon=8/255, 40 steps  [baseline]
  2. PGD on surrogate, JPEG-in-loop, epsilon=16/255, 100 steps  [stronger]
  3. PGD + random resize + random pad (DI attack, arxiv 1903.05857)  [better transfer]
  4. PGD + ensemble of 3 surrogates (different seeds)  [best transfer]
  5. EOT (Expectation over Transformations, arxiv 1905.03109)  [handles resize/JPEG stochastically]

**the whole PGD loop in pseudocode:**
  ```python
  x = ai_image.clone().to(device)
  delta = torch.zeros_like(x, requires_grad=True)
  for step in range(40):
      x_adv = x + delta
      # differentiable JPEG (or proxy)
      x_jpeg = diffjpeg(x_adv)
      # surrogate scores it
      score = surrogate(x_jpeg)  # P(AI)
      loss = score.mean()  # minimize P(AI)
      grad = autograd.grad(loss, delta)
      delta = delta - lr * grad.sign()
      delta = delta.clamp(-epsilon, epsilon)
      delta = (x + delta).clamp(0, 1) - x
  x_adv = (x + delta).clamp(0, 1)
  ```

### phase 3: apply + test

**apply pipeline:**
  1. take original 1024x1024 AI face
  2. resize to 256x256 (bilinear)
  3. run PGD to get adversarial 256x256
  4. resize back to 1024x1024 (the perturbation transfers through resize)
  5. optionally run the existing numpy pipeline (undetect.py process_image)
     on top — the frequency attacks are orthogonal, they add defense in depth
  6. save as JPEG quality 92

**test against DeepAI:**
  - upload adversarial image to DeepAI API
  - score <50% = success (classifier flips to "likely real")
  - score <30% = strong success
  - test on all faces, not just one

**DeepAI API call (Python):**
  ```python
  import requests, time

  def deepai_score(image_path):
      # upload
      with open(image_path, 'rb') as f:
          resp = requests.post(
              'https://api.deepai.org/ai-image-detector-upload',
              files={'image': f},
              headers={'User-Agent': 'Mozilla/5.0',
                       'Referer': 'https://deepai.org/ai-image-detector'}
          )
      img_id = resp.json()['id']
      # poll
      for _ in range(30):
          time.sleep(3)
          resp = requests.post(
              'https://api.deepai.org/ai-image-detector-query',
              json={'id': img_id},
              headers={'User-Agent': 'Mozilla/5.0',
                       'Referer': 'https://deepai.org/ai-image-detector'}
          )
          data = resp.json()
          if data.get('status') == 'done':
              return data['result']  # 0-100, higher = more likely AI
      return -1  # timeout
  ```

## integration with existing codebase

the existing repo at the project root has:
- undetect.py — 11-stage pure-numpy pipeline (732 lines)
- tests/test_undetect.py — 55 tests (439 lines)
- plan.md — this project's plan (uncommitted)
- README.md — honest results documenting the failure
- requirements.txt — Pillow, numpy, scipy, piexif
- test_images/ — 6 AI faces + processed variants

NEW files to create:
- surrogate.py — surrogate CNN model + training loop
- pgd_attack.py — PGD adversarial perturbation generator
- diffjpeg.py — differentiable JPEG proxy (if diffjpeg package unavailable)
- data_prep.py — download + organize training data
- attack_pipeline.py — end-to-end: image -> PGD -> test against DeepAI

DO NOT rewrite undetect.py. the numpy pipeline stays as-is. it's a separate
defense layer that can be applied after PGD. the torch attack is additive.

## VRAM budget (4GB)
- surrogate model (2M params, 256x256 input): ~150MB activations per batch
- batch_size=32: ~2.5GB activations
- PGD (batch_size=1, 256x256): ~300MB (forward + backward + delta)
- PGD (batch_size=1, 512x512): ~1.2GB — possible but skip 1024x1024 (2.5GB+)
- diffjpeg: ~200MB extra per batch
- headroom: ~1GB for OS + CUDA context
- CONCLUSION: train on 256x256, attack on 256x256, resize back to 1024x1024 after

## success criteria
- DeepAI score drops from 97.5% to <50% on at least 3 of 6 test faces
- PSNR between original and adversarial >30dB (visible quality preserved)
- perturbations survive JPEG q92 upload (the DiffJPEG-in-loop handles this)

## if it doesn't work
- surrogate accuracy correlation with DeepAI is the bottleneck
- if surrogate >90% accuracy but PGD doesn't transfer, try:
  (a) ensemble of surrogates, (b) DI attack (random resize+pad), (c) higher epsilon
- if surrogate <90% accuracy, need more training data
- if nothing works, the result is still publishable: "surrogate-based PGD
  doesn't transfer to DeepAI's CNN" — that's also a finding

## references
- PGD: Madry et al., arxiv 1706.06083
- DI (Diverse Inputs): arxiv 1903.05857
- EOT: arxiv 1905.03109
- substitute model attack: Papernot et al., arxiv 1602.02697
- DiffJPEG-in-loop: ImageCLEF 2026, arxiv 2607.25842
- FBA2D (the frequency attack we already have): arxiv 2512.09264
- FGSM (simplest gradient attack, try first as baseline): arxiv 1412.6572
