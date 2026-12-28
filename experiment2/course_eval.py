"""Produce honest course-data evaluation records from downloaded public datasets."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from experiment2.agent import Agent, files_in, IMG_EXTENSIONS
from experiment2.models import NeuralBackend
from experiment2.store import VectorStore


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/experiment2'))
    p.add_argument('--output', type=Path, default=Path('experiment2/results/course_eval.json'))
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = p.parse_args()
    papers, images = args.data / 'papers', args.data / 'images'
    paper_count = len(files_in(papers, {'.pdf'})) if papers.is_dir() else 0
    image_count = len(files_in(images, IMG_EXTENSIONS)) if images.is_dir() else 0
    with tempfile.TemporaryDirectory(prefix='course_eval_') as tmp:
        db = VectorStore(Path(tmp) / 'index.sqlite3')
        agent = Agent(NeuralBackend(args.device, 16), db)
        report = {'expected_papers': 50, 'expected_images': 128,
                  'downloaded_papers': paper_count, 'downloaded_images': image_count,
                  'paper_index': agent.index_papers(papers) if paper_count else None,
                  'image_index': agent.index_images(images) if image_count else None,
                  'paper_search': {}, 'image_search': {},
                  'note': 'Actual retrieval scores, not accuracy; no relevance ground truth.'}

        def summarize(rows):
            return [{'filename': Path(r['path']).name, 'page': r['page'],
                     'cosine_score': r['score']} for r in rows]

        try:
            if paper_count:
                for query in ['vision-language alignment and contrastive learning',
                              'transformer attention mechanism', 'diffusion models', '多模态语义对齐']:
                    report['paper_search'][query] = summarize(agent.search_paper(query, 5))
            if image_count:
                for query in ['a dog on the grass', 'a person riding a bicycle', '一辆汽车', 'a dining table']:
                    report['image_search'][query] = summarize(agent.search_image(query, 5))
        finally:
            db.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False, indent=2))
    complete = (paper_count == 50 and image_count == 128 and
                report['paper_index']['failed'] == report['image_index']['failed'] == 0)
    return 0 if complete else 1


if __name__ == '__main__':
    raise SystemExit(main())
