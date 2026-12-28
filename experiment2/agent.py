"""PDF page-aware retrieval, content classification, and text-to-image search."""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from pypdf import PdfReader
from experiment2.models import normalize

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
TOPIC_HINTS = {
    "cv": "computer vision image classification object detection segmentation visual recognition 计算机视觉 图像分割 目标检测",
    "nlp": "natural language processing text language model transformer machine translation 自然语言处理 语言模型 文本",
    "rl": "reinforcement learning reward policy actions agent 强化学习 策略 奖励",
    "multimodal": "multimodal vision language image text cross-modal alignment 多模态 图文对齐",
    "generative": "generation generative models diffusion GAN VAE 生成模型 扩散模型",
    "robotics": "robotics embodied intelligence robot manipulation control 机器人 具身智能",
}


def files_in(root, extensions):
    root = Path(root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    paths = []
    for p in root.rglob("*"):
        if p.is_file() and not p.is_symlink() and p.suffix.lower() in extensions:
            resolved = p.resolve()
            if resolved.is_relative_to(root):
                paths.append(resolved)
    return sorted(set(paths))


def chunks(text, max_chars=650, overlap=100):
    """Robust character windows keep Chinese and English supported."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    step = max_chars - overlap
    items = []
    pos = 0
    while pos < len(text):
        piece = text[pos:pos + max_chars].strip()
        if piece:
            items.append(piece)
        if pos + max_chars >= len(text):
            break
        pos += step
    return items


def read_pdf(path):
    reader = PdfReader(str(path), strict=False)
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("Encrypted PDF cannot be indexed.")
    title = (reader.metadata.title or "").strip() if reader.metadata else ""
    # Add the title as context, not as a filename-only matching heuristic.
    result = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for piece in chunks(text):
            result.append((i, (title + " | " if title else "") + piece))
    if not result:
        raise ValueError("No extractable text. Run OCR before indexing scanned PDFs.")
    return result


def parse_topics(raw):
    words = [s.strip() for s in raw.split(",") if s.strip()]
    if not words or len({w.casefold() for w in words}) != len(words):
        raise ValueError("Provide distinct comma-separated topics.")
    for w in words:
        # Topics are used as folder names; no path separators or Windows device names.
        if w in {".", ".."} or re.search(r'[/\\:*?"<>|\x00-\x1f]', w) or w.endswith((".", " ")):
            raise ValueError(f"Unsafe topic folder name: {w}")
        if re.fullmatch(r"(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", w, re.I):
            raise ValueError(f"Reserved topic folder: {w}")
    return words


def classify(backend, segments, topics):
    descriptions = [topic + " " + TOPIC_HINTS.get(topic.casefold(), "") for topic in topics]
    query_vectors = backend.text(descriptions)
    # First 16 chunks include title, abstract, introduction; average avoids one noisy sentence.
    doc_vectors = backend.text([text for _, text in segments[:16]])
    centroid = normalize(doc_vectors.mean(axis=0))[0]
    scores = query_vectors @ centroid
    order = sorted(range(len(topics)), key=lambda i: (-float(scores[i]), topics[i]))
    return topics[order[0]], float(scores[order[0]]), [
        (topics[i], float(scores[i])) for i in order]


def safe_move(source, root, topic):
    source, root = Path(source).resolve(), Path(root).resolve()
    dest_dir = root / topic
    if dest_dir.is_symlink() or dest_dir.resolve().parent != root:
        raise ValueError("Target topic path must remain inside output directory.")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / source.name
    if source == dest.resolve():
        return source
    i = 1
    while dest.exists() or dest.is_symlink():
        dest = dest_dir / f"{source.stem}_{i}{source.suffix}"
        i += 1
    # Never overwrite an existing destination.
    shutil.move(str(source), str(dest))
    return dest.resolve()


class Agent:
    def __init__(self, backend, store):
        self.backend = backend
        self.store = store

    def index_paper(self, path, force=False, segments=None):
        path = Path(path).resolve()
        model = self.backend.key("paper")
        if not force and self.store.unchanged("paper", model, path):
            return False
        segments = segments if segments is not None else read_pdf(path)
        vectors = self.backend.text([text for _, text in segments])
        self.store.replace("paper", model, path, segments, vectors)
        return True

    def index_papers(self, root, force=False):
        indexed = skipped = failed = 0
        for path in files_in(root, {".pdf"}):
            try:
                if self.index_paper(path, force):
                    indexed += 1
                else:
                    skipped += 1
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"ERROR {path.name}: {exc}", file=sys.stderr)
                failed += 1
        return {"indexed": indexed, "unchanged": skipped, "failed": failed}

    def index_images(self, root, force=False, batch_size=16):
        indexed = skipped = failed = 0
        model = self.backend.key("image")
        pending = []
        for path in files_in(root, IMG_EXTENSIONS):
            if not force and self.store.unchanged("image", model, path):
                skipped += 1
            else:
                pending.append(path)
        for start in range(0, len(pending), batch_size):
            paths, images = [], []
            for path in pending[start:start + batch_size]:
                try:
                    with Image.open(path) as im:
                        images.append(ImageOps.exif_transpose(im).convert("RGB"))
                    paths.append(path)
                except (OSError, ValueError) as exc:
                    print(f"ERROR {path.name}: {exc}", file=sys.stderr)
                    failed += 1
            if not images:
                continue
            try:
                vectors = self.backend.images(images)
                for path, vector in zip(paths, vectors):
                    self.store.replace("image", model, path, [(None, "")], [vector])
                    indexed += 1
            finally:
                for im in images:
                    im.close()
        return {"indexed": indexed, "unchanged": skipped, "failed": failed}

    def search_paper(self, query, top_k):
        vector = self.backend.text([query])[0]
        return self.store.search("paper", self.backend.key("paper"), vector, top_k)

    def search_image(self, query, top_k):
        vector = self.backend.image_queries([query])[0]
        return self.store.search("image", self.backend.key("image"), vector, top_k)

    def add_paper(self, path, topics, root=None, dry_run=False):
        path = Path(path).resolve()
        if path.suffix.lower() != ".pdf" or not path.is_file():
            raise ValueError("Expected a readable PDF file")
        root = Path(root).resolve() if root else path.parent
        segments = read_pdf(path)
        topic, score, ranking = classify(self.backend, segments, topics)
        if dry_run:
            return {"source": str(path), "topic": topic, "score": score,
                    "target": str(root / topic / path.name), "dry_run": True, "ranking": ranking}
        moved = safe_move(path, root, topic)
        if path != moved:
            self.store.remove_path(path)
        # Existing PDF text is reused; the DB path follows the moved file.
        self.index_paper(moved, force=True, segments=segments)
        return {"source": str(path), "topic": topic, "score": score,
                "target": str(moved), "dry_run": False, "ranking": ranking}

    def organize_papers(self, root, topics, dry_run=False):
        root = Path(root).resolve()
        # Snapshot before moving; a moved file cannot be reprocessed in the same run.
        items = files_in(root, {".pdf"})
        results = []
        for path in items:
            try:
                results.append(self.add_paper(path, topics, root, dry_run))
            except (OSError, ValueError, RuntimeError) as exc:
                results.append({"source": str(path), "error": str(exc)})
        return results
