"""Reproducible integration demonstration using generated, non-copyrighted fixtures."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]


def pdf(path, title, pages):
    path.parent.mkdir(parents=True, exist_ok=True)
    c = Canvas(str(path))
    c.setTitle(title)
    for text in pages:
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, 790, title)
        c.setFont("Helvetica", 11)
        for i, line in enumerate(text.splitlines()):
            c.drawString(50, 760 - i * 18, line)
        c.showPage()
    c.save()


def fixtures(base):
    papers = base / "papers"
    images = base / "images"
    images.mkdir(parents=True, exist_ok=True)
    pdf(papers / "paper_a.pdf", "Visual recognition", [
        "Computer vision image classification object detection segmentation.\n"
        "Visual recognition uses convolutional models for detection and segmentation."
    ])
    pdf(papers / "paper_b.pdf", "Language processing", [
        "Introduction to natural language processing and text representation.",
        "Transformer transformer transformer attention language model text NLP.\n"
        "Self attention combines token representations using query key and value."
    ])
    pdf(papers / "paper_c.pdf", "Learning policies", [
        "Reinforcement learning reward policy actions agent learning environment.\n"
        "Reinforcement learning optimizes rewards and selects policies."
    ])
    # Pure-color geometric fixtures, not COCO data.
    for n, color in enumerate([(240, 20, 20), (15, 45, 240), (20, 230, 30)], start=1):
        im = Image.new("RGB", (128, 128), color)
        draw = ImageDraw.Draw(im)
        draw.rectangle((35, 35, 92, 92), outline=(250, 250, 250), width=3)
        im.save(images / f"sample_{n}.png")
    return papers, images


def run(backend, base):
    papers, images = fixtures(base)
    db = base / "index.sqlite3"
    out = []
    env = dict(os.environ, PYTHONIOENCODING="utf-8")

    def call(*args):
        cli = [sys.executable, "main.py", "--backend", backend, "--db", str(db), *map(str, args)]
        shown = "python " + " ".join(cli[1:]).replace(str(base), "<DEMO_DIR>")
        res = subprocess.run(cli, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
        out.append("$ " + shown)
        if res.stderr.strip():
            out.append(res.stderr.strip().replace(str(base), "<DEMO_DIR>"))
        if res.returncode:
            raise RuntimeError(f"Command failed ({res.returncode}): {shown}\n{res.stderr}")
        value = json.loads(res.stdout)

        def anonymize(v):
            if isinstance(v, str):
                return v.replace(str(base.resolve()), "<DEMO_DIR>").replace(str(base), "<DEMO_DIR>")
            if isinstance(v, list):
                return [anonymize(x) for x in v]
            if isinstance(v, dict):
                return {k: anonymize(x) for k, x in v.items()}
            return v

        out.append(json.dumps(anonymize(value), indent=2, ensure_ascii=False))
        return value

    assert call("index_papers", papers)["indexed"] == 3
    assert call("index_papers", papers)["unchanged"] == 3
    found = call("search_paper", "transformer attention language model", "--top-k", 2)
    assert Path(found[0]["path"]).name == "paper_b.pdf"
    assert found[0]["page"] == 2
    names = call("search_paper", "transformer attention", "--top-k", 1, "--files-only")
    assert len(names) == 1 and Path(names[0]).name == "paper_b.pdf"
    assert call("index_images", images)["indexed"] == 3
    # 'red square' also exercises original CLIP space in neural mode.
    result = call("search_image", "red square", "--top-k", 3)
    assert Path(result[0]["path"]).name == "sample_1.png"
    incoming = base / "incoming"
    incoming.mkdir()
    shutil.copy2(papers / "paper_a.pdf", incoming / "new_paper.pdf")
    preview = call("add_paper", incoming / "new_paper.pdf", "--topics", "CV,NLP,RL", "--dry-run")
    assert (incoming / "new_paper.pdf").exists() and preview["topic"] == "CV"
    added = call("add_paper", incoming / "new_paper.pdf", "--topics", "CV,NLP,RL")
    assert Path(added["target"]).parent.name == "CV" and Path(added["target"]).exists()
    # Duplicate basename, different input: must not overwrite first result.
    shutil.copy2(papers / "paper_a.pdf", incoming / "new_paper.pdf")
    duplicate = call("add_paper", incoming / "new_paper.pdf", "--topics", "CV,NLP,RL")
    assert Path(duplicate["target"]).name == "new_paper_1.pdf"
    messy = base / "messy"
    messy.mkdir()
    for p in papers.glob("*.pdf"):
        shutil.copy2(p, messy / p.name)
    batch = call("organize_papers", messy, "--topics", "CV,NLP,RL")
    assert {x["topic"] for x in batch} == {"CV", "NLP", "RL"}
    tree = sorted(str(p.relative_to(messy)).replace("\\", "/") for p in messy.rglob("*.pdf"))
    out.append("Actual reorganized PDF tree:\n" + "\n".join(tree))
    moved_search = call("search_paper", "transformer attention language model", "--top-k", 5)
    assert all(Path(r["path"]).is_file() for r in moved_search)
    out.append("PASS: six required commands; page retrieval, persistence, dry-run, collision protection and post-move search.")
    return "\n\n".join(out) + "\n", {"backend": backend, "assertions": "passed",
                                               "sample_papers": 3, "sample_images": 3,
                                               "organized_files": tree,
                                               "paper_top1": Path(found[0]["path"]).name,
                                               "paper_page": found[0]["page"],
                                               "image_top1": Path(result[0]["path"]).name,
                                               "neural_inference": backend == "neural"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["demo", "neural"], default="demo")
    parser.add_argument("--output", type=Path, default=ROOT / "experiment2" / "results")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="mm_demo_") as temp:
        log, summary = run(args.backend, Path(temp))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"{args.backend}_demo.log").write_text(log, encoding="utf-8")
    (args.output / f"{args.backend}_demo_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
