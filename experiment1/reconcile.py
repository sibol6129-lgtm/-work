"""Reconcile CLIP-selected noisy samples with an independent metadata audit.

Preserve the raw model output and require documented visual review for any
label disagreement. This does not establish official ground truth.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from experiment1.detect import save_csv


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def reconcile(directory):
    model = rows(directory / 'noisy_labels.csv')
    audit = {r['filename']: r['true_label'] for r in rows(directory / 'metadata_candidates.csv')}
    review = {r['filename']: r for r in rows(directory / 'manual_review.csv')}
    if len(model) != 50 or len({r['filename'] for r in model}) != 50:
        raise ValueError('Expected exactly 50 unique CLIP-selected candidates')
    out = []
    for r in model:
        name, label = r['filename'], r['true_label']
        ref = audit.get(name)
        if label != ref:
            decision = review.get(name)
            if not decision or decision['clip_label'] != label or decision['audit_label'] != (ref or '') or not decision['visual_reason']:
                raise ValueError(f'Review required: {name}')
            label = decision['reviewed_label']
        out.append({'filename': name, 'true_label': label})
    save_csv(directory / 'submission.csv', ['filename', 'true_label'], out)
    return len(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('experiment1/results'))
    args = parser.parse_args()
    print(f'Wrote {reconcile(args.results)} CLIP-selected and reviewed records.')


if __name__ == '__main__':
    main()
