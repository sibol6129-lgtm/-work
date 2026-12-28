"""Fetch the teacher-provided arXiv IDs and COCO128 archive.

Downloads are local-only; no papers/images are committed to GitHub.
"""
from __future__ import annotations

import argparse
import re
import shutil
import zipfile
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

COCO = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"


def download(url, path, expected=None):
    if path.exists() and path.stat().st_size:
        if expected:
            with path.open("rb") as f:
                if f.read(len(expected)) == expected:
                    return "cached"
        else:
            return "cached"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        with urlopen(Request(url, headers={"User-Agent": "CourseMultimodalML/1.0"}), timeout=60) as response, tmp.open("wb") as dest:
            shutil.copyfileobj(response, dest)
        if expected:
            with tmp.open("rb") as f:
                if f.read(len(expected)) != expected:
                    raise ValueError("Unexpected file signature (possibly an error page)")
        tmp.replace(path)
        return "downloaded"
    finally:
        if tmp.exists():
            tmp.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("data/experiment2"))
    p.add_argument("--limit-papers", type=int, default=50)
    p.add_argument("--skip-images", action="store_true")
    p.add_argument("--skip-papers", action="store_true")
    args = p.parse_args()
    if not 1 <= args.limit_papers <= 50:
        p.error("--limit-papers must be in [1, 50]")
    failed = []
    if not args.skip_papers:
        entries = Path(__file__).with_name("papers.tsv").read_text(encoding="utf-8").splitlines()
        for row in entries[:args.limit_papers]:
            paper_id, title = row.split("\t", 1)
            name = re.sub(r"[^a-zA-Z0-9_-]+", "_", title).strip("_")[:100]
            target = args.output / "papers" / f"{paper_id}_{name}.pdf"
            try:
                print(paper_id, download(f"https://arxiv.org/pdf/{paper_id}", target, b"%PDF"))
            except Exception as exc:
                failed.append((paper_id, str(exc)))
                print("FAILED", paper_id, str(exc))
    if not args.skip_images:
        try:
            archive = args.output / "coco128.zip"
            print("COCO128", download(COCO, archive, b"PK"))
            saved = 0
            output = args.output / "images"
            output.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive) as z:
                seen = set()
                for member in z.namelist():
                    path = PurePosixPath(member)
                    if (len(path.parts) >= 3 and path.parts[-3:-1] == ("images", "train2017")
                            and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
                            and path.name not in seen and path.name not in {".", ".."}):
                        with z.open(member) as src, (output / path.name).open("wb") as dest:
                            shutil.copyfileobj(src, dest)
                        seen.add(path.name)
                        saved += 1
            print(f"COCO128: {saved} images extracted")
            if saved != 128:
                failed.append(("COCO128", f"expected 128 images, extracted {saved}"))
        except Exception as exc:
            failed.append(("COCO128", str(exc)))
    print(f"Complete, failures={len(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
