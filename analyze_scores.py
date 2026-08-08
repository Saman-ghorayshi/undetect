"""Analyze detector score CSV: per-variant delta vs original."""
import csv, os, glob
from collections import defaultdict

ORIGINALS = [
    'test_images/ai_face.jpg',
    'test_images/ai_face_2.jpg',
    'test_images/ai_face_3.jpg',
    'test_images/ai_face_4.jpg',
    'test_images/ai_face_5.jpg',
    'test_images/ai_face_6.jpg',
]


def main():
    csv_path = 'test_images/detector_scores.csv'
    if not os.path.exists(csv_path):
        print(f'{csv_path} not found')
        return

    by_detector = defaultdict(list)
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            by_detector[row['detector']].append((row['file'], float(row['ai_prob'])))

    for det, rows in by_detector.items():
        origs = {}
        for p, s in rows:
            p_norm = p.replace('\\', '/')
            if p_norm in ORIGINALS:
                origs[os.path.splitext(os.path.basename(p))[0]] = float(s)
        deltas = []
        print(f'\n=== {det} ===')
        print(f'{"variant":40s} {"orig_mean":>10s} {"new_score":>10s} {"delta":>10s}')
        for path, score in rows:
            base = os.path.basename(path)
            stem = os.path.splitext(base)[0]
            # match against originals: pick longest matching orig stem
            # e.g. 'ai_face_2_clean' should match 'ai_face_2' (len 8), not 'ai_face' (len 7)
            # but exact match on 'ai_face_3' must beat prefix 'ai_face_'
            candidates = sorted(
                [(len(os.path.splitext(os.path.basename(o))[0]),
                  os.path.splitext(os.path.basename(o))[0])
                 for o in ORIGINALS], reverse=True)
            matched_orig = None
            for _, obase in candidates:
                if stem == obase:
                    matched_orig = obase
                    break
            if not matched_orig:
                best = (0, None)
                for olen, obase in candidates:
                    if stem.startswith(obase + '_') and olen > best[0]:
                        best = (olen, obase)
                matched_orig = best[1]
            if matched_orig:
                delta = score - origs[matched_orig]
                deltas.append((stem, origs[matched_orig], score, delta, matched_orig))
                print(f'{stem:40s} ({matched_orig:>10s}) {origs[matched_orig]:>10.3f} {score:>10.3f} {delta:>+10.3f}')

        # summary: rank by avg delta
        if deltas:
            print(f'\n  --- ranked by avg impact (lower = better attack) ---')
            by_variant = {}
            for stem, o, n, d, mo in deltas:
                # group by variant suffix (e.g. 'ai_face_medium' -> 'medium')
                parts = stem.split('_')
                # skip the 'ai', 'face', optional num prefix
                if len(parts) >= 3 and parts[0] == 'ai' and parts[1] == 'face':
                    if parts[2].isdigit():
                        variant = '_'.join(parts[3:])
                    else:
                        variant = '_'.join(parts[2:])
                else:
                    variant = stem
                by_variant.setdefault(variant, []).append(d)
            ranked = sorted(by_variant.items(), key=lambda x: sum(x[1])/len(x[1]))
            for v, ds in ranked:
                avg = sum(ds) / len(ds)
                print(f'    {v:35s} avg_delta={avg:+.3f}  (n={len(ds)})')


if __name__ == '__main__':
    main()
