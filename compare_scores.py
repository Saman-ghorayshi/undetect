import csv
from collections import defaultdict
import os

def group_by_det(csv_path):
    by_det = defaultdict(dict)
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            # normalize path separators
            path = r['file'].replace('\\', '/')
            by_det[r['detector']][path] = float(r['ai_prob'])
    return by_det

orig_by = group_by_det('test_images_real/composite/scores.csv')
proc_by = group_by_det('test_images_real/processed/scores.csv')

for det in orig_by:
    print(f'=== {det} ===')
    deltas = []
    for f in sorted(orig_by[det].keys()):
        if f in proc_by[det]:
            o = orig_by[det][f]
            p = proc_by[det][f]
            d = p - o
            name = os.path.basename(f)
            deltas.append(d)
            print(f'  {name:30s}  {o:.3f} -> {p:.3f}  ({d:+.3f})')
    if deltas:
        print(f'  MEAN delta: {sum(deltas)/len(deltas):+.3f}')
    print()