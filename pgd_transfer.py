"""
PGD transfer experiment: attack one detector, test on the other.
Uses torchattacks PGD (white-box on source, black-box on target).
"""
import os, sys, warnings, glob, csv, time
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
warnings.filterwarnings('ignore')

import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import numpy as np

# PGD parameters
EPS = 8/255          # L_inf bound
ALPHA = 2/255        # step size
STEPS = 20           # iterations

def load_detector(repo_path, name):
    """Load model and processor from local snapshot."""
    proc = AutoImageProcessor.from_pretrained(repo_path)
    model = AutoModelForImageClassification.from_pretrained(repo_path)
    model.eval()
    # find AI class index
    ai_idx = next((i for i,l in model.config.id2label.items()
                   if any(k in str(l).lower() for k in ('fake','deepfake','ai','artificial')) 
                   and 'real' not in str(l).lower()), 0)
    return proc, model, ai_idx

def pgd_attack(model, proc, ai_idx, image, eps=EPS, alpha=ALPHA, steps=STEPS):
    """Run PGD on image to maximize AI class probability."""
    # preprocess
    inp = proc(image, return_tensors='pt')
    x = inp['pixel_values'].clone().detach().requires_grad_(True)
    orig = x.clone().detach()
    
    for _ in range(steps):
        logits = model(pixel_values=x).logits
        loss = -F.cross_entropy(logits, torch.tensor([ai_idx]))  # maximize AI prob
        model.zero_grad()
        loss.backward()
        
        # PGD step
        grad = x.grad.data.sign()
        x = x + alpha * grad
        x = torch.clamp(x, orig - eps, orig + eps)
        x = torch.clamp(x, 0, 1)  # valid pixel range
        x = x.detach().requires_grad_(True)
    
    return x.detach()

def tensor_to_pil(tensor):
    """Convert tensor (1,3,H,W) to PIL Image."""
    arr = tensor.squeeze(0).permute(1,2,0).cpu().numpy()
    arr = (arr * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def score(model, proc, ai_idx, image):
    """Get AI probability for an image."""
    inp = proc(image, return_tensors='pt')
    with torch.no_grad():
        probs = F.softmax(model(**inp).logits, dim=-1)[0]
    return float(probs[ai_idx])

def main():
    # Load both detectors
    print("Loading detectors...", flush=True)
    
    umm_path = 'C:/Users/Samsha/.cache/huggingface/hub/models--umm-maybe--AI-image-detector/snapshots/c7e223baf11bc40528af364ba7bdea030ef42f9e/'
    ver_path = 'C:/Users/Samsha/.cache/huggingface/hub/models--zotac-pc--verilens-deepfake-detector-v2/snapshots/aded63abc77f9f5ba30ca909fa3eb88383624a1e/'
    
    proc_u, model_u, ai_u = load_detector(umm_path, 'umm-maybe')
    proc_v, model_v, ai_v = load_detector(ver_path, 'verilens')
    
    print(f"umm-maybe: ai_idx={ai_u} ({model_u.config.id2label[ai_u]})")
    print(f"verilens: ai_idx={ai_v} ({model_v.config.id2label[ai_v]})")
    
    # Test images: the 6 composites (real + AI face)
    test_dir = 'test_images_real/composite'
    files = sorted(glob.glob(os.path.join(test_dir, 'composite_*.jpg')))
    print(f"\n{len(files)} test images\n", flush=True)
    
    results = []
    
    for f in files:
        fname = os.path.basename(f)
        print(f"--- {fname} ---", flush=True)
        img = Image.open(f).convert('RGB')
        
        # Baseline scores
        s_u_orig = score(model_u, proc_u, ai_u, img)
        s_v_orig = score(model_v, proc_v, ai_v, img)
        print(f"  baseline: umm={s_u_orig:.3f}, ver={s_v_orig:.3f}")
        
        # PGD on umm-maybe, test on both
        print("  PGD on umm-maybe...", flush=True)
        adv_u = pgd_attack(model_u, proc_u, ai_u, img)
        adv_img_u = tensor_to_pil(adv_u)
        
        s_u_umm = score(model_u, proc_u, ai_u, adv_img_u)
        s_v_umm = score(model_v, proc_v, ai_v, adv_img_u)
        print(f"    after PGD@umm: umm={s_u_umm:.3f} ({s_u_umm-s_u_orig:+.3f}), ver={s_v_umm:.3f} ({s_v_umm-s_v_orig:+.3f})")
        
        # PGD on verilens, test on both
        print("  PGD on verilens...", flush=True)
        adv_v = pgd_attack(model_v, proc_v, ai_v, img)
        adv_img_v = tensor_to_pil(adv_v)
        
        s_u_ver = score(model_u, proc_u, ai_u, adv_img_v)
        s_v_ver = score(model_v, proc_v, ai_v, adv_img_v)
        print(f"    after PGD@ver: umm={s_u_ver:.3f} ({s_u_ver-s_u_orig:+.3f}), ver={s_v_ver:.3f} ({s_v_ver-s_v_orig:+.3f})")
        
        results.append({
            'file': fname,
            'umm_orig': s_u_orig, 'ver_orig': s_v_orig,
            'umm_pgd_umm': s_u_umm, 'ver_pgd_umm': s_v_umm,
            'umm_pgd_ver': s_u_ver, 'ver_pgd_ver': s_v_ver,
        })
    
    # Save CSV
    out_csv = 'test_images_real/composite/pgd_transfer_results.csv'
    with open(out_csv, 'w', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['file', 'umm_orig', 'ver_orig', 
                    'umm_pgd_umm', 'ver_pgd_umm',
                    'umm_pgd_ver', 'ver_pgd_ver'])
        for r in results:
            w.writerow([r['file'], r['umm_orig'], r['ver_orig'],
                        r['umm_pgd_umm'], r['ver_pgd_umm'],
                        r['umm_pgd_ver'], r['ver_pgd_ver']])
    print(f"\nSaved to {out_csv}", flush=True)
    
    # Summary
    print("\n=== TRANSFER SUMMARY ===")
    for det in ['umm', 'ver']:
        for src in ['umm', 'ver']:
            orig = np.mean([r[f'{det}_orig'] for r in results])
            adv = np.mean([r[f'{det}_pgd_{src}'] for r in results])
            delta = adv - orig
            print(f"  PGD@{src} -> {det}: {orig:.3f} -> {adv:.3f} ({delta:+.3f})")

if __name__ == '__main__':
    main()