"""
Quick PGD test: single model, single image, fewer steps.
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

# Load just umm-maybe (Swin)
cache_dir = r'C:/Users/Samsha/.cache/huggingface/hub'
model_dir = os.path.join(cache_dir, 'models--umm-maybe--AI-image-detector')
snapshot = 'c7e223baf11bc40528af364ba7bdea030ef42f9e'
local_path = os.path.join(model_dir, 'snapshots', snapshot)

print(f"Loading umm-maybe...")
model = AutoModelForImageClassification.from_pretrained(local_path)
processor = AutoImageProcessor.from_pretrained(local_path)
model.to(device)
model.eval()
print(f"  Params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

# Load one test image
test_dir = r'C:/Users/Samsha/Documents/undetect/test_images_real/composite'
img_path = os.path.join(test_dir, 'composite_00.jpg')

def preprocess_image(img_path, processor):
    img = Image.open(img_path).convert('RGB')
    inputs = processor(images=img, return_tensors='pt')
    return inputs['pixel_values']

def get_score(model, inputs):
    with torch.no_grad():
        inputs = inputs.to(device)
        logits = model(inputs).logits
        probs = F.softmax(logits, dim=-1)
        return probs[0, 1].item()  # AI class (label 1 = human, 0 = artificial)

inputs = preprocess_image(img_path, processor)
baseline = get_score(model, inputs)
print(f"Baseline score: {baseline:.4f}")

# PGD attack - fewer steps
def pgd_attack(model, inputs, eps=8/255, alpha=2/255, steps=10):
    inputs = inputs.clone().detach().to(device)
    target_class = 1  # maximize AI class
    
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
        if i % 5 == 0:
            score = get_score(model, adv_inputs)
            print(f"  Step {i}: {score:.4f}")
    
    return adv_inputs.detach()

print("\nRunning PGD (10 steps)...")
adv_inputs = pgd_attack(model, inputs, eps=8/255, alpha=2/255, steps=10)
adv_score = get_score(model, adv_inputs)
print(f"\nFinal: baseline={baseline:.4f} -> adv={adv_score:.4f} (delta={adv_score-baseline:+.4f})")

# Save adversarial image
adv_img = adv_inputs[0].cpu().permute(1, 2, 0).numpy()
adv_img = (adv_img * 255).astype(np.uint8)
adv_pil = Image.fromarray(adv_img)
adv_pil.save('adv_test.jpg')
print("Saved adversarial image: adv_test.jpg")

print("\n=== DONE ===")