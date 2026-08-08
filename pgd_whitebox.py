"""
PGD white-box attack on 3 detectors, then test transfer between them.
Uses torch + torchattacks (PGD) on CPU.
"""
import os, sys, warnings, glob, csv, time
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageClassification, AutoImageProcessor
from torchattacks import PGD

# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Load all 3 detectors
models = {}
processors = {}

model_ids = {
    'umm': 'umm-maybe/AI-image-detector',
    'verilens': 'zotac-pc/verilens-deepfake-detector-v2',
    'capcheck': 'capcheck/ai-image-detection',
}

cache_dir = r'C:/Users/Samsha/.cache/huggingface/hub'

# Special case: umm-maybe has two snapshots, use the one with proper config
snapshot_map = {
    'umm-maybe/AI-image-detector': 'c7e223baf11bc40528af364ba7bdea030ef42f9e',
    'zotac-pc/verilens-deepfake-detector-v2': os.listdir(os.path.join(cache_dir, 'models--zotac-pc--verilens-deepfake-detector-v2', 'snapshots'))[0],
    'capcheck/ai-image-detection': os.listdir(os.path.join(cache_dir, 'models--capcheck--ai-image-detection', 'snapshots'))[0],
}

for name, model_id in model_ids.items():
    print(f"\nLoading {name} ({model_id})...")
    model_dir = os.path.join(cache_dir, f'models--{model_id.replace("/", "--")}')
    snapshot = snapshot_map[model_id]
    local_path = os.path.join(model_dir, 'snapshots', snapshot)
    
    model = AutoModelForImageClassification.from_pretrained(local_path)
    processor = AutoImageProcessor.from_pretrained(local_path)
    model.to(device)
    model.eval()
    
    models[name] = model
    processors[name] = processor
    print(f"  Params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

# Load test images
test_dir = r'C:/Users/Samsha/Documents/undetect/test_images_real/composite'
images = sorted(glob.glob(os.path.join(test_dir, 'composite_*.jpg')))
print(f"\nTest images: {len(images)}")

def preprocess_image(img_path, processor):
    img = Image.open(img_path).convert('RGB')
    inputs = processor(images=img, return_tensors='pt')
    return inputs['pixel_values']

def get_score(model, inputs):
    with torch.no_grad():
        inputs = inputs.to(device)
        logits = model(inputs).logits
        probs = F.softmax(logits, dim=-1)
        # AI class is usually index 1 (Fake/AI), but check
        if probs.shape[1] == 2:
            return probs[0, 1].item()  # AI/Fake class
        return probs[0].max().item()

# PGD attack function
def pgd_attack(model, inputs, eps=8/255, alpha=2/255, steps=20):
    """Run PGD attack on model to maximize AI class score."""
    inputs = inputs.clone().detach().to(device)
    # Target: maximize AI class (usually index 1)
    target_class = 1 if model.config.num_labels == 2 else 0
    
    adv_inputs = inputs.clone().detach().requires_grad_(True)
    for _ in range(steps):
        logits = model(adv_inputs).logits
        loss = -logits[0, target_class]  # Negative to maximize
        model.zero_grad()
        loss.backward()
        grad = adv_inputs.grad.data
        adv_inputs = adv_inputs.detach() + alpha * grad.sign()
        delta = torch.clamp(adv_inputs - inputs, min=-eps, max=eps)
        adv_inputs = torch.clamp(inputs + delta, min=0, max=1).detach().requires_grad_(True)
    
    return adv_inputs.detach()

print("\n=== WHITE-BOX PGD ATTACKS ===")
results = {}

for src_name, src_model in models.items():
    print(f"\n--- PGD on {src_name} (white-box) ---")
    src_processor = processors[src_name]
    
    for img_path in images[:3]:  # Test on first 3
        fname = os.path.basename(img_path)
        inputs = preprocess_image(img_path, src_processor)
        
        # Baseline
        baseline = get_score(src_model, inputs)
        
        # PGD attack
        adv_inputs = pgd_attack(src_model, inputs, eps=8/255, alpha=2/255, steps=20)
        adv_score = get_score(src_model, adv_inputs)
        
        print(f"  {fname}: baseline={baseline:.4f} -> adv={adv_score:.4f} (delta={adv_score-baseline:+.4f})")
        
        if src_name not in results:
            results[src_name] = {}
        results[src_name][fname] = {'baseline': baseline, 'adv': adv_score}

print("\n=== TRANSFER ATTACKS ===")
# Test transfer: attack on one, test on others
for src_name, src_model in models.items():
    src_processor = processors[src_name]
    
    for tgt_name, tgt_model in models.items():
        if src_name == tgt_name:
            continue
        tgt_processor = processors[tgt_name]
        
        print(f"\n--- Transfer {src_name} -> {tgt_name} ---")
        
        for img_path in images[:3]:
            fname = os.path.basename(img_path)
            
            # Generate adversarial on source
            inputs = preprocess_image(img_path, src_processor)
            adv_inputs = pgd_attack(src_model, inputs, eps=8/255, alpha=2/255, steps=20)
            
            # Test on target (need to re-preprocess with target processor)
            adv_img = adv_inputs[0].cpu().permute(1, 2, 0).numpy()
            adv_img = (adv_img * 255).astype(np.uint8)
            adv_pil = Image.fromarray(adv_img)
            
            # Save to temp and re-process with target processor
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
                adv_pil.save(f.name)
                tgt_inputs = preprocess_image(f.name, tgt_processor)
                os.unlink(f.name)
            
            # Score on target
            tgt_baseline = get_score(tgt_model, preprocess_image(img_path, tgt_processor))
            tgt_adv = get_score(tgt_model, tgt_inputs)
            
            print(f"  {fname}: baseline={tgt_baseline:.4f} -> transfer={tgt_adv:.4f} (delta={tgt_adv-tgt_baseline:+.4f})")

print("\n=== DONE ===")