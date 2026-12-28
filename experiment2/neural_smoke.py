"""Exercise genuine pretrained-model inference on small generated fixtures.

This smoke test is not a benchmark on the teacher's data. It does not invent
accuracy or quietly fall back to the offline backend.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from experiment1.detect import class_features
from experiment2.agent import Agent, parse_topics
from experiment2.demo import fixtures
from experiment2.models import NeuralBackend
from experiment2.store import VectorStore


def run(device):
    backend = NeuralBackend(device, 8)
    with tempfile.TemporaryDirectory(prefix="mm_neural_") as tmp:
        root = Path(tmp)
        papers, images = fixtures(root)
        db = VectorStore(root / "index.sqlite3")
        agent = Agent(backend, db)
        try:
            p_count = agent.index_papers(papers)
            i_count = agent.index_images(images)
            assert p_count["indexed"] == i_count["indexed"] == 3
            assert p_count["failed"] == i_count["failed"] == 0
            p_results = agent.search_paper("transformer attention language model", 3)
            i_results = agent.search_image("a red square", 3)
            zh_results = agent.search_image("红色方块", 3)
            assert len(p_results) == len(i_results) == len(zh_results) == 3
            labels = ["red square", "blue square", "green square"]
            text_vecs = class_features(backend, labels)
            with Image.open(images / "sample_1.png") as im:
                image_vec = backend.images([im.convert("RGB")])
            scores = (image_vec @ text_vecs.T)[0]
            assert np.isfinite(scores).all() and len(scores) == 3
            incoming = root / "incoming"
            incoming.mkdir()
            shutil.copy2(papers / "paper_a.pdf", incoming / "new.pdf")
            topics = parse_topics("CV,NLP,RL")
            added = agent.add_paper(incoming / "new.pdf", topics)
            assert Path(added["target"]).is_file()
            messy = root / "messy"
            messy.mkdir()
            for p in papers.glob("*.pdf"):
                shutil.copy2(p, messy / p.name)
            organized = agent.organize_papers(messy, topics)
            assert len(organized) == 3 and all("error" not in r for r in organized)
            assert all(Path(r["target"]).is_file() for r in organized)

            def summarize(rows):
                return [{"filename": Path(r["path"]).name, "score": r["score"],
                         **({"page": r["page"]} if "page" in r else {})} for r in rows]

            return {"status": "passed", "scope": "generated fixture smoke test, not course benchmark",
                    "text_model": backend.text_name, "image_model": backend.clip_name,
                    "image_query_model": backend.image_query_name,
                    "indexed_papers": p_count, "indexed_images": i_count,
                    "paper_search": summarize(p_results), "image_search_english": summarize(i_results),
                    "image_search_chinese": summarize(zh_results),
                    "clip_prompt_scores": dict(zip(labels, map(float, scores))),
                    "added_topic": added["topic"],
                    "organized_topics": {Path(r["target"]).name: r["topic"] for r in organized}}
        finally:
            db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path, default=Path("experiment2/results/neural_smoke.json"))
    args = parser.parse_args()
    report = run(args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
