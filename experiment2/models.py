"""Lazy model loading. Neural mode is the real assignment implementation.

The explicit demo backend is deterministic and does NOT claim neural semantics.
It is only for offline wiring and regression tests, never a fallback on errors.
"""
from __future__ import annotations

import hashlib
import os
import re
import numpy as np


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class NeuralBackend:
    def __init__(self, device="auto", batch_size=16):
        self.device = device
        self.batch_size = batch_size
        self.text_name = os.environ.get(
            "MM_TEXT_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        self.clip_name = os.environ.get("MM_CLIP_MODEL", "sentence-transformers/clip-ViT-B-32")
        self.image_query_name = os.environ.get(
            "MM_CLIP_QUERY_MODEL", "sentence-transformers/clip-ViT-B-32-multilingual-v1"
        )
        self.loaded = {}

    def key(self, kind):
        return "neural:" + (self.text_name if kind == "paper" else
                            self.clip_name + "+" + self.image_query_name)

    def _load(self, name):
        if name not in self.loaded:
            try:
                import torch
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("Install requirements.txt before neural runs.") from exc
            device = self.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                self.loaded[name] = SentenceTransformer(name, device=device)
            except Exception as exc:
                raise RuntimeError(
                    f"Cannot load {name}. Check network/model cache and device ({device})."
                ) from exc
        return self.loaded[name]

    def _encode(self, model, inputs):
        if not inputs:
            raise ValueError("Empty model input")
        return normalize(self._load(model).encode(
            list(inputs), batch_size=self.batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False
        ))

    def text(self, texts):
        return self._encode(self.text_name, texts)

    def images(self, images):
        return self._encode(self.clip_name, images)

    def image_queries(self, texts):
        return self._encode(self.image_query_name, texts)

    def clip_text(self, texts):
        """English prompts in the original CLIP image/text embedding space."""
        return self._encode(self.clip_name, texts)


class DemoBackend:
    """Offline fixtures: hashed tokens for PDF text, RGB vectors for color images."""
    DIM = 1024

    def key(self, kind):
        return "demo:hash1024" if kind == "paper" else "demo:rgb3"

    def text(self, texts):
        vectors = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())
            for token in tokens:
                index = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big") % self.DIM
                vectors[i, index] += 1
        return normalize(vectors)

    def images(self, images):
        return normalize([np.asarray(im.convert("RGB").resize((32, 32)), dtype=np.float32)
                          .mean(axis=(0, 1)) for im in images])

    def image_queries(self, texts):
        vectors = []
        for text in texts:
            text = text.lower()
            v = [float(any(s in text for s in words)) for words in
                 (("red", "红"), ("green", "绿"), ("blue", "蓝"))]
            if not any(v):
                raise ValueError("Offline demo only supports red/green/blue color queries.")
            vectors.append(v)
        return normalize(vectors)


def create_backend(name, device="auto", batch_size=16):
    if name == "demo":
        return DemoBackend()
    if name == "neural":
        return NeuralBackend(device, batch_size)
    raise ValueError(f"Unknown backend: {name}")
