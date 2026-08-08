"""
Test transfer of PGD attack from umm-maybe to verilens and capcheck.
"""
import os, sys, warnings
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageClassification, AutoImageProcessor

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

cache_dir = r'C:/Users/Samsha/.cache/huggingface/hub'

# Load all 3 models
models = {}
processors = {}

# umm-maybe
model_dir = os.path.join(cache_dir, 'models--umm-maybe--AI-image-detector')
local_path = os.path.join(model_dir, 'snapshots', 'c7e223baf11bc40528af364ba7bdea030ef42f9e')
models['umm'] = AutoModelForImageClassification.from_pretrained(local_path).to(device).eval()
processors['umm'] = AutoImageProcessor.from_pretrained(local_path)
print(f"umm: {sum(p.numel() for p in models['umm'].parameters())/1e6:.1f}M")

# verilens
model_dir = os.path.join(cache_dir, 'models--zotac-pc--verilens-deepfake-detector-v2')
snapshots = os.listdir(os.path.join(model_dir, 'snapshots'))
local_path = os.path.join(model_dir, 'snapshots', snapshots[0])
models['verilens'] = AutoModelForImageClassification.from_pretrained(local_path).to(device).eval()
processors['verilens'] = AutoImageProcessor.from_pretrained(local_path)
print(f"verilens: {sum(p.numel() for p in models['verilens'].parameters())/1e6:.1f}M")

# capcheck
model_dir = os.path.join(cache_dir, 'models--capcheck--ai-image-detection')
snapshots = os.listdir(os.path.join(model_dir, 'snapshots'))
local_path = os.path.join(model_dir, 'snapshots', snapshots[0])
models['capcheck'] = AutoModelForImageClassification.from_pretrained(local_path).to(device).eval()
processors['capcheck'] = AutoImageProcessor.from_pretrained(local_path)
print(f"capcheck: {sum(p.numel() for p in models['capcheck'].parameters())/1e6:.1f}M")

def preprocess_image(img_path, processor):
    img = Image.open(img_path).convert('RGB')
    inputs = processor(images=img, return_tensors='pt')
    return inputs['pixel_values']

def get_score(model, inputs):
    with torch.no_grad():
        inputs = inputs.to(device)
        logits = model(inputs).logits
        probs = F.softmax(logits, dim=-1)
        return probs[0, 1].item()  # AI class

# PGD attack on umm-maybe
def pgd_attack(model, inputs, eps=8/255, alpha=2/255, steps=10):
    inputs = inputs.clone().detach().to(device)
    target_class = 1
    adv_inputs = inputs.clone().detach().requires_grad_(True)
    for i in range(steps):
        logits = model(adv_inputs).logits
        loss = -logits[0, target_class]
        model.zero_grad()
        loss.backward()
        grad = adv_inputs.grad.data
        adv_inputs = adv_inputs.detach() + alpha * grad.sign()
        delta = torch.clamp(adv_inputs - inputs, min=-eps, max=eps)
        adv_inputs = torch.clamp(inputs + delta, min=0, max=1).detach().requires_grad_(True)
    return adv_inputs.detach()

# Test on all composite images
test_dir = r'C:/Users/Samsha/Documents/undetect/test_images_real/composite'
images = sorted([os.path.join(test_dir, f) for f in os.listdir(test_dir) if f.startswith('composite_') and f.endswith('.jpg')])

print(f"\nTest images: {len(images)}")

for img_path in images:
    fname = os.path.basename(img_path)
    print(f"\n--- {fname} ---")
    
    # Generate adversarial on umm
    inputs_umm = preprocess_image(img_path, processors['umm'])
    baseline_umm = get_score(models['umm'], inputs_umm)
    adv_inputs = pgd_attack(models['umm'], inputs_umm, eps=8/255, alpha=2/255, steps=10)
    adv_umm = get_score(models['umm'], adv_inputs)
    print(f"  umm:     baseline={baseline_umm:.4f} -> adv={adv_umm:.4f} (delta={adv_umm-baseline_umm:+.4f})")
    
    # Save adversarial image
    adv_img = adv_inputs[0].cpu().permute(1, 2, 0).numpy()
    adv_img = (adv_img * 255).astype(np.uint8)
    adv_pil = Image.fromarray(adv_img)
    
    # Test transfer to verilens
    import tempfile
    tmp_path = tempfile.mktemp(suffix='.jpg')
    adv_pil.save(tmp_path)
    inputs_ver = preprocess_image(tmp_path, processors['verilens'])
    os.unlink(tmp_path)
    
    baseline_ver = get_score(models['verilens'], preprocess_image(img_path, processors['verilens']))
    adv_ver = get_score(models['verilens'], inputs_ver)
    print(f"  verilens: baseline={baseline_ver:.4f} -> transfer={adv_ver:.4f} (delta={adv_ver-baseline_ver:+.4f})")
    
    # Test transfer to capcheck
    tmp_path = tempfile.mktemp(suffix='.jpg')
    adv_pil.save(tmp_path)
    inputs_cap = preprocess_image(tmp_path, processors['capcheck'])
    os.unlink(tmp_path)
    
    baseline_cap = get_score(models['capcheck'], preprocess_image(img_path, processors['capcheck']))
    adv_cap = get_score(models['capcheck'], inputs_cap)
    print(f"  capcheck: baseline={baseline_cap:.4f} -> transfer={adv_cap:.4f} (delta={adv_cap-baseline_cap:+.4f})")

print("\n=== DONE ===")