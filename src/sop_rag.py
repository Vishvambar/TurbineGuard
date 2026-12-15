"""Offline-capable hybrid SOP retriever (BM25 + TF-IDF + optional dense embedder)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class DenseEmbedder(Protocol):
    """Optional dense embedding interface for hybrid retrieval."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return (N, D) float array of L2-normalized embeddings."""
        ...


@dataclass(frozen=True)
class SOPChunk:
    """Single markdown section chunk with mandatory citation metadata."""

    source_file: str
    section_title: str
    section_slug: str
    text: str

    @property
    def citation(self) -> str:
        return f"[{self.source_file}#{self.section_slug}]"


def _slugify(title: str) -> str:
    slug = re.sub(r"[^a-z0-9\s-]", "", title.lower()).strip()
    return re.sub(r"[\s-]+", "-", slug)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def load_sop_chunks(sops_dir: str | Path = "docs/sops") -> list[SOPChunk]:
    """Parse markdown SOP files into section-level chunks."""
    base = Path(sops_dir)
    if not base.exists():
        raise FileNotFoundError(f"SOP directory not found: {base}")

    chunks: list[SOPChunk] = []
    for md_file in sorted(base.glob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        lines = content.splitlines()
        doc_title = ""
        current_section = "overview"
        buffer: list[str] = []

        for line in lines:
            if line.startswith("# ") and not doc_title:
                doc_title = line[2:].strip()
                buffer.append(doc_title)
            elif line.startswith("## "):
                if buffer and current_section != "overview":
                    chunks.append(
                        SOPChunk(
                            source_file=md_file.name,
                            section_title=current_section,
                            section_slug=_slugify(current_section),
                            text=f"{doc_title}\n## {current_section}\n" + "\n".join(buffer),
                        )
                    )
                current_section = line[3:].strip()
                buffer = []
            else:
                if line.strip():
                    buffer.append(line.strip())

        if buffer:
            chunks.append(
                SOPChunk(
                    source_file=md_file.name,
                    section_title=current_section,
                    section_slug=_slugify(current_section),
                    text=f"{doc_title}\n## {current_section}\n" + "\n".join(buffer),
                )
            )
    return chunks


class HybridSOPRetriever:
    """Hybrid BM25 + TF-IDF (+ optional dense embedder) retriever with mandatory citations."""

    def __init__(
        self,
        sops_dir: str | Path = "docs/sops",
        embedder: DenseEmbedder | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.sops_dir = Path(sops_dir)
        self.chunks = load_sop_chunks(self.sops_dir)
        if not self.chunks:
            raise ValueError(f"No SOP chunks loaded from {self.sops_dir}")

        self.embedder = embedder
        self.k1 = k1
        self.b = b

        # BM25 index
        self._doc_tokens = [_tokenize(c.text) for c in self.chunks]
        self._doc_lens = [len(t) for t in self._doc_tokens]
        self._avgdl = sum(self._doc_lens) / max(1, len(self._doc_lens))
        self._tf = [Counter(t) for t in self._doc_tokens]
        df: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            for tok in set(tokens):
                df[tok] += 1
        n_docs = len(self.chunks)
        self._idf = {
            tok: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for tok, freq in df.items()
        }

        # TF-IDF index (1-2 grams)
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b[a-zA-Z0-9_]+\b",
            lowercase=True,
        )
        self._tfidf_matrix = self._vectorizer.fit_transform([c.text for c in self.chunks])

        # Optional dense index
        self._dense_matrix = (
            self.embedder.embed([c.text for c in self.chunks])
            if self.embedder is not None
            else None
        )

    def _bm25_scores(self, query: str) -> np.ndarray:
        q_tokens = _tokenize(query)
        scores = np.zeros(len(self.chunks), dtype=float)
        for tok in q_tokens:
            if tok not in self._idf:
                continue
            idf = self._idf[tok]
            for idx, tf_map in enumerate(self._tf):
                freq = tf_map.get(tok, 0)
                if freq == 0:
                    continue
                dl = self._doc_lens[idx]
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                scores[idx] += idf * (freq * (self.k1 + 1.0)) / denom
        max_s = float(np.max(scores))
        return scores / max_s if max_s > 0 else scores

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, object]]:
        """Retrieve top_k SOP chunks ranked by hybrid score with mandatory citations."""
        bm25 = self._bm25_scores(query)
        q_vec = self._vectorizer.transform([query])
        tfidf_sim = cosine_similarity(q_vec, self._tfidf_matrix).ravel()

        if self._dense_matrix is not None and self.embedder is not None:
            q_dense = self.embedder.embed([query])
            dense_sim = (q_dense @ self._dense_matrix.T).ravel()
            combined = 0.45 * bm25 + 0.30 * tfidf_sim + 0.25 * dense_sim
        else:
            combined = 0.60 * bm25 + 0.40 * tfidf_sim

        top_indices = np.argsort(combined)[::-1][:top_k]
        results: list[dict[str, object]] = []
        for idx in top_indices:
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "source_file": chunk.source_file,
                    "section": chunk.section_title,
                    "citation": chunk.citation,
                    "score": round(float(combined[int(idx)]), 4),
                    "text": chunk.text,
                }
            )
        return results

    def recommend_actions(
        self,
        alarm_level: str,
        drifting_sensors: list[str] | None = None,
        top_k: int = 3,
        query_override: str | None = None,
    ) -> dict[str, object]:
        """Return cited maintenance inspection steps for an alarm and drifting sensors."""
        sensors = drifting_sensors or []
        if query_override:
            query = query_override
        elif sensors:
            sensor_str = " ".join(sensors)
            query = (
                f"{alarm_level} anomaly drifting sensors {sensor_str} "
                "recommended corrective actions diagnostic checks"
            )
        else:
            query = (
                f"{alarm_level} turbine degradation exhaust temperature pressure "
                "recommended corrective actions"
            )

        hits = self.retrieve(query, top_k=top_k)
        citations = [str(h["citation"]) for h in hits]
        return {
            "query": query,
            "alarm_level": alarm_level,
            "citations": citations,
            "recommendations": hits,
        }

