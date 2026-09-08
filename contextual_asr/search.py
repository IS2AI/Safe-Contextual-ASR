"""Exact search over catalog vectors, and the retrieval metrics of the paper.

Scores are max-over-slot inner products. Two search modes exist:

* ``search_catalog``  every query against the whole catalog (unrestricted retrieval);
* ``search_pools``    every query against its own candidate pool (the official LibriSpeech
  protocol, where each utterance comes with an ``N``-entry list).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .io import read_json, read_jsonl, write_json

CUTOFFS = (1, 5, 10, 50)


# --------------------------------------------------------------------------- catalog on disk
@dataclass
class Catalog:
    """Entry vectors plus the identifier and the normalised term of every entry."""

    vectors: np.ndarray                      # float32 or float16 [entries, dim]
    entity_ids: list[str]
    terms: list[str]                         # normalised surface used to bridge external lists
    names: list[str] = field(default_factory=list)
    _term_index: dict[str, int] | None = None

    @classmethod
    def load(cls, directory: str | Path) -> "Catalog":
        directory = Path(directory)
        vectors = np.load(directory / "vectors.npy", mmap_mode="r")
        entries = read_jsonl(directory / "entries.jsonl")
        if len(entries) != len(vectors):
            raise ValueError(f"{directory}: {len(entries)} entries but {len(vectors)} vectors")
        return cls(
            vectors=vectors,
            entity_ids=[row["entity_id"] for row in entries],
            terms=[row["term"] for row in entries],
            names=[row.get("name", row["term"]) for row in entries],
        )

    def save(self, directory: str | Path, extra: dict | None = None) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", np.asarray(self.vectors))
        with (directory / "entries.jsonl").open("w", encoding="utf-8") as handle:
            import json

            for entity_id, term, name in zip(self.entity_ids, self.terms, self.names or self.terms):
                handle.write(json.dumps({"entity_id": entity_id, "term": term, "name": name}, ensure_ascii=False) + "\n")
        write_json(directory / "summary.json", {"entries": len(self.entity_ids), "dim": int(self.vectors.shape[-1]), **(extra or {})})

    def __len__(self) -> int:
        return len(self.entity_ids)

    def row_of_term(self, term: str) -> int | None:
        if self._term_index is None:
            self._term_index = {}
            for index, value in enumerate(self.terms):
                self._term_index.setdefault(value, index)
        return self._term_index.get(term)


# --------------------------------------------------------------------------- search
@torch.inference_mode()
def search_catalog(
    queries: np.ndarray,
    catalog_vectors: np.ndarray,
    k: int,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-``k`` over the whole catalog. ``queries`` is ``[n, dim]`` or ``[n, slots, dim]``."""
    device = torch.device(device)
    k = min(k, len(catalog_vectors))
    catalog = torch.as_tensor(np.asarray(catalog_vectors), device=device, dtype=torch.float32)
    scores_out, rows_out = [], []
    for start in range(0, len(queries), batch_size):
        values = torch.as_tensor(np.asarray(queries[start:start + batch_size]), device=device, dtype=torch.float32)
        if values.ndim == 2:
            scores = values @ catalog.T
        elif values.ndim == 3:
            scores = torch.einsum("qsd,bd->qsb", values, catalog).amax(dim=1)
        else:
            raise ValueError(f"unexpected query shape {tuple(values.shape)}")
        top_scores, top_rows = scores.topk(k, dim=1)
        scores_out.append(top_scores.cpu().numpy())
        rows_out.append(top_rows.cpu().numpy())
    return np.concatenate(scores_out), np.concatenate(rows_out)


@torch.inference_mode()
def search_pools(
    queries: np.ndarray,
    pools: list[list[int]],
    catalog_vectors: np.ndarray,
    k: int,
    device: str | torch.device = "cpu",
    batch_size: int = 8,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Exact ranking of each query's own candidate pool (rows into the catalog).

    Returns per-query score and catalog-row arrays sorted by descending score, length ``min(k,
    len(pool))``.
    """
    device = torch.device(device)
    catalog = torch.as_tensor(np.asarray(catalog_vectors), device=device, dtype=torch.float32)
    scores_out: list[np.ndarray] = []
    rows_out: list[np.ndarray] = []
    for start in range(0, len(queries), batch_size):
        batch_pools = pools[start:start + batch_size]
        values = torch.as_tensor(np.asarray(queries[start:start + len(batch_pools)]), device=device, dtype=torch.float32)
        if values.ndim == 2:
            values = values[:, None, :]
        width = max(map(len, batch_pools))
        padded = torch.zeros((len(batch_pools), width), dtype=torch.long, device=device)
        mask = torch.zeros((len(batch_pools), width), dtype=torch.bool, device=device)
        for offset, pool in enumerate(batch_pools):
            if not pool:
                raise ValueError("empty candidate pool")
            padded[offset, : len(pool)] = torch.as_tensor(pool, dtype=torch.long, device=device)
            mask[offset, : len(pool)] = True
        scores = torch.einsum("bsd,bcd->bsc", values, catalog[padded]).amax(dim=1).masked_fill(~mask, -torch.inf)
        top = min(k, width)
        top_scores, positions = scores.topk(top, dim=1)
        top_scores = top_scores.cpu().numpy()
        positions = positions.cpu().numpy()
        for offset, pool in enumerate(batch_pools):
            keep = min(top, len(pool))
            scores_out.append(top_scores[offset, :keep])
            rows_out.append(np.asarray([pool[int(p)] for p in positions[offset, :keep]], dtype=np.int64))
    return scores_out, rows_out


# --------------------------------------------------------------------------- metrics
def bias_recall(rankings: list[list[str]], golds: list[list[str]], cutoffs=CUTOFFS) -> dict:
    """Per-mention recall (BiasRecall@k) and per-utterance full recall over queries with gold."""
    biased = [(rank, gold) for rank, gold in zip(rankings, golds) if gold]
    mentions = sum(len(set(gold)) for _, gold in biased)
    report = {"queries": len(rankings), "queries_with_gold": len(biased), "gold_mentions": mentions}
    for cutoff in cutoffs:
        hits = sum(len(set(gold) & set(rank[:cutoff])) for rank, gold in biased)
        full = sum(set(gold) <= set(rank[:cutoff]) for rank, gold in biased)
        report[f"BiasRecall@{cutoff}"] = hits / mentions if mentions else 0.0
        report[f"FullRecall@{cutoff}"] = full / len(biased) if biased else 0.0
    return report
