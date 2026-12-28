"""CLIP noisy-label ranking and an independent metadata consistency audit.

Run from the repository root: python -m experiment1.detect --archive PATH
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from PIL import Image, ImageOps
import numpy as np
from experiment2.models import NeuralBackend, normalize


class TransformersClipBackend:
    """Direct Hugging Face CLIP; supports the original OpenAI model and local weights."""

    def __init__(self, model_name, device, batch_size):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.batch_size = batch_size
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
        # Store a public model identifier in result metadata rather than a local private path.
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.clip_name = getattr(self.model.config, '_name_or_path', None) or model_name
        if Path(model_name).is_dir():
            self.clip_name = 'openai/clip-vit-base-patch32 (local cached checkpoint)' if self.model.config.projection_dim == 512 and self.model.config.vision_config.patch_size == 32 else 'local CLIP checkpoint'

    def _encode(self, items, text):
        all_vectors = []
        for offset in range(0, len(items), self.batch_size):
            batch = items[offset:offset + self.batch_size]
            kwargs = {'text': batch, 'padding': True, 'truncation': True} if text else {'images': batch}
            inputs = self.processor(**kwargs, return_tensors='pt').to(self.device)
            with self.torch.inference_mode():
                output = self.model.get_text_features(**inputs) if text else self.model.get_image_features(**inputs)
            if not isinstance(output, self.torch.Tensor):
                output = output.pooler_output
            all_vectors.append(output.detach().float().cpu().numpy())
        return normalize(np.concatenate(all_vectors, axis=0))

    def clip_text(self, texts):
        return self._encode(texts, True)

    def images(self, images):
        return self._encode(images, False)


class Dataset:
    def __init__(self, archive=None, annotations=None, images=None):
        self.outer = self.inner = None
        if archive:
            self.outer = zipfile.ZipFile(archive)
            members = [x for x in self.outer.namelist() if not x.startswith("__MACOSX/")]
            info = [x for x in members if PurePosixPath(x).name == "experiment_1_infos.json"]
            inner = [x for x in members if PurePosixPath(x).name == "Experiment1_Image.zip"]
            if len(info) != 1 or len(inner) != 1:
                raise ValueError("Expected the course JSON and nested image ZIP.")
            records = json.loads(self.outer.read(info[0]))
            self.inner = zipfile.ZipFile(io.BytesIO(self.outer.read(inner[0])))
            self.image_paths = {}
            for name in self.inner.namelist():
                if name.startswith("__MACOSX/") or name.endswith("/"):
                    continue
                basename = PurePosixPath(name).name
                if basename.startswith("."):
                    continue
                if basename in self.image_paths:
                    raise ValueError(f"Duplicate image name: {basename}")
                self.image_paths[basename] = name
        else:
            if not annotations or not images:
                raise ValueError("Provide --archive or both --annotations and --images.")
            records = json.loads(Path(annotations).read_text(encoding="utf-8-sig"))
            self.image_paths = {p.name: p for p in Path(images).iterdir() if p.is_file()}
        self.records = []
        for rec in records:
            name = rec.get("filename", rec.get("image_name"))
            label = rec.get("annotation_cls", rec.get("label"))
            if not isinstance(name, str) or not isinstance(label, str):
                raise ValueError(f"Invalid annotation: {rec}")
            if Path(name).name != name or name not in self.image_paths:
                raise ValueError(f"Image missing or unsafe: {name}")
            self.records.append((name, label.strip()))
        if len(set(n for n, _ in self.records)) != len(self.records):
            raise ValueError("Duplicate annotation filenames.")

    def image(self, filename):
        path = self.image_paths[filename]
        source = io.BytesIO(self.inner.read(path)) if self.inner else path
        with Image.open(source) as im:
            return ImageOps.exif_transpose(im).convert("RGB")

    def close(self):
        if self.inner:
            self.inner.close()
        if self.outer:
            self.outer.close()


def save_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def audit(records):
    """Metadata baseline only: WNID-style prefixes, not pixels or CLIP."""
    groups = defaultdict(Counter)
    for name, label in records:
        m = re.fullmatch(r"(n\d{8})_.+\.(?:jpe?g|png)", name, re.I)
        if not m:
            raise ValueError(f"Not an ImageNet-style filename: {name}")
        groups[m.group(1)].update([label])
    mapping = {}
    for synset, counts in sorted(groups.items()):
        ordered = counts.most_common()
        if len(ordered) > 1 and ordered[0][1] == ordered[1][1]:
            raise ValueError(f"Tied plurality in group {synset}: {counts}")
        mapping[synset] = ordered[0][0]
    rows = []
    for name, label in records:
        synset = name.split("_", 1)[0]
        inferred = mapping[synset]
        if inferred != label:
            counter = groups[synset]
            rows.append({"filename": name, "original_label": label, "inferred_label": inferred,
                         "group": synset, "votes": counter[inferred], "group_size": counter.total(),
                         "strict_majority": counter[inferred] * 2 > counter.total()})
    rows.sort(key=lambda r: r["filename"])
    report = {
        "images": len(records), "annotation_classes": len({a for _, a in records}),
        "prefix_groups": len(groups), "distinct_plurality_labels": len(set(mapping.values())),
        "mixed_groups": sum(len(c) > 1 for c in groups.values()),
        "inferred_noisy_count": len(rows),
        "groups_without_strict_majority": [
            {"group": k, "counts": dict(v)} for k, v in sorted(groups.items())
            if v[mapping[k]] * 2 <= v.total()
        ],
        "method": "filename-prefix plurality audit; independent of image pixels",
    }
    return rows, report


def run_audit(data, output):
    rows, summary = audit(data.records)
    save_csv(output / "metadata_candidates.csv", ["filename", "true_label"],
             [{"filename": r["filename"], "true_label": r["inferred_label"]} for r in rows])
    save_csv(output / "metadata_audit_details.csv",
             ["filename", "original_label", "inferred_label", "group", "votes", "group_size", "strict_majority"], rows)
    (output / "metadata_audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return rows


def class_features(backend, labels):
    prompts, ranges = [], []
    for label in labels:
        synonyms = [t.strip() for t in label.split(",") if t.strip()][:4]
        start = len(prompts)
        for term in synonyms:
            prompts.extend([f"a photo of a {term}.", f"a photo of the {term}.", f"a close-up photo of a {term}."])
        ranges.append((start, len(prompts)))
    features = backend.clip_text(prompts)
    return normalize([features[a:b].mean(axis=0) for a, b in ranges])


def detect(data, output, k, batch_size, device, clip_model=None):
    labels = sorted({label for _, label in data.records})
    label_to_index = {label: i for i, label in enumerate(labels)}
    if len(labels) < 2 or not 0 < k <= len(data.records):
        raise ValueError("Need at least two categories and valid --top-k.")
    backend = TransformersClipBackend(clip_model, device, batch_size) if clip_model else NeuralBackend(device, batch_size)
    prototypes = class_features(backend, labels)
    results = []
    for start in range(0, len(data.records), batch_size):
        batch = data.records[start:start + batch_size]
        images = [data.image(name) for name, _ in batch]
        try:
            similarities = backend.images(images) @ prototypes.T
        finally:
            for im in images:
                im.close()
        for (name, given), row in zip(batch, similarities):
            annotation_idx = label_to_index[given]
            other = row.copy()
            other[annotation_idx] = -np.inf
            best_other_idx = int(other.argmax())
            best_idx = int(row.argmax())
            margin = float(other[best_other_idx] - row[annotation_idx])
            results.append({
                "filename": name, "original_label": given, "predicted_label": labels[best_idx],
                "alternative_label": labels[best_other_idx],
                "annotation_similarity": float(row[annotation_idx]),
                "alternative_similarity": float(other[best_other_idx]), "margin": margin,
                "top1_agrees_with_annotation": bool(best_idx == annotation_idx)
            })
        print(f"CLIP images: {min(start + len(batch), len(data.records))}/{len(data.records)}", flush=True)
    results.sort(key=lambda r: (-r["margin"], r["filename"]))
    save_csv(output / "all_scores.csv", list(results[0]), results)
    selected = results[:k]
    # Top-k selection uses known noise count; alternative is always distinct.
    save_csv(output / "noisy_labels.csv", ["filename", "true_label"],
             [{"filename": r["filename"], "true_label": r["alternative_label"]} for r in selected])
    summary = {"method": "CLIP prompt ensemble; top-k cosine margin",
               "model": backend.clip_name, "images": len(results), "categories": len(labels),
               "k": k, "positive_margin": sum(r["margin"] > 0 for r in results),
               "kth_margin": selected[-1]["margin"]}
    try:
        references, _ = audit(data.records)
    except ValueError:
        references = []
    if references:
        ref = {r["filename"]: r["inferred_label"] for r in references}
        pred = {r["filename"]: r["alternative_label"] for r in selected}
        common = ref.keys() & pred.keys()
        summary.update({"audit_overlap": len(common),
                        "audit_label_agreement": sum(ref[n] == pred[n] for n in common),
                        "audit_reference_is_not_verified_ground_truth": True})
    output.mkdir(parents=True, exist_ok=True)
    (output / "clip_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path)
    p.add_argument("--annotations", type=Path)
    p.add_argument("--images", type=Path)
    p.add_argument("--output", type=Path, default=Path("experiment1/results"))
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--clip-model", help="Optional direct transformers CLIP model ID or local checkpoint directory; default uses SentenceTransformers CLIP")
    p.add_argument("--mode", choices=["clip", "audit"], default="clip")
    args = p.parse_args()
    if args.batch_size <= 0:
        p.error("--batch-size must be positive")
    data = Dataset(args.archive, args.annotations, args.images)
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        if args.mode == "audit":
            run_audit(data, args.output)
        else:
            detect(data, args.output, args.top_k, args.batch_size, args.device, args.clip_model)
    finally:
        data.close()


if __name__ == "__main__":
    main()
