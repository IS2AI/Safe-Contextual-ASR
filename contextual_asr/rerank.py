"""Knowledge-graph coherence reranking of an acoustic candidate list.

Given the acoustic top-``N1`` list with scores ``s`` and an undirected entity graph, every
candidate ``n`` gets a confidence ``conf(n) = exp(clip((s_n - s_max) / tau, -20, 0))``, every
candidate ``e`` collects the confidence of its in-list neighbours, degree-normalised,

    c(e) = sum_{n in list ∩ N(e), n != e} conf(n) / sqrt(deg(e) deg(n)),

and the final order is by ``z(s) + w z(c)`` with z-scores taken over the list. Candidates with
no in-list neighbour have zero raw coherence and keep their acoustic order among themselves;
the stage never adds candidates. Paper setting: ``N1=500, tau=0.05, w=0.25``, output top-10.

The control graph is a degree-preserving endpoint shuffle of the real graph: a deterministic
permutation of the node labels applied to both endpoints of every edge.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .io import iter_jsonl

Graph = dict[str, set[str]]


# --------------------------------------------------------------------------- reranking
def zscores(values: list[float]) -> list[float]:
    if not values:
        return []
    mean = sum(values) / len(values)
    scale = math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
    if scale < 1e-12:
        return [0.0] * len(values)
    return [(value - mean) / scale for value in values]


def coherence_values(ids: list[str], scores: dict[str, float], graph: Graph, tau: float = 0.05) -> dict[str, float]:
    if not ids:
        return {}
    top = max(scores[value] for value in ids)
    confidence = {value: math.exp(max(-20.0, min(0.0, (scores[value] - top) / tau))) for value in ids}
    members = set(ids)
    result = {}
    for entity_id in ids:
        degree = max(len(graph.get(entity_id, ())), 1)
        result[entity_id] = sum(
            confidence[neighbor] / math.sqrt(degree * max(len(graph.get(neighbor, ())), 1))
            for neighbor in graph.get(entity_id, ())
            if neighbor in members and neighbor != entity_id
        )
    return result


def coherence_rerank(ids: list[str], scores: dict[str, float], graph: Graph, weight: float = 0.25, tau: float = 0.05) -> list[str]:
    """Return ``ids`` reordered by ``z(acoustic) + weight * z(coherence)``; ties by acoustic score."""
    ids = list(dict.fromkeys(ids))
    acoustic_z = dict(zip(ids, zscores([scores[value] for value in ids])))
    coherence = coherence_values(ids, scores, graph, tau)
    graph_z = dict(zip(ids, zscores([coherence[value] for value in ids])))
    return sorted(ids, key=lambda value: (-(acoustic_z[value] + weight * graph_z[value]), -scores[value], value))


def rerank_ranking(entity_ids: list[str], acoustic_scores: list[float], graph: Graph, n1: int = 500, k: int = 10, weight: float = 0.25, tau: float = 0.05) -> list[str]:
    """Convenience: take the acoustic top-``n1`` of a ranking and return the reranked top-``k``."""
    ids = entity_ids[:n1]
    scores = {entity_id: float(score) for entity_id, score in zip(ids, acoustic_scores[:n1])}
    return coherence_rerank(ids, scores, graph, weight, tau)[:k]


# --------------------------------------------------------------------------- graphs
def load_graph(path: str | Path) -> tuple[Graph, set[tuple[str, str]]]:
    """Read a neighbours file (``{"entity_id": ..., "neighbors": [{"target_id": ...}, ...]}`` per
    line) into an undirected adjacency and its undirected edge set."""
    graph: Graph = defaultdict(set)
    edges: set[tuple[str, str]] = set()
    for row in iter_jsonl(path):
        source = str(row["entity_id"])
        graph[source]
        for neighbor in row.get("neighbors", []):
            target = str(neighbor["target_id"] if isinstance(neighbor, dict) else neighbor)
            if source == target:
                continue
            graph[source].add(target)
            graph[target].add(source)
            edges.add(tuple(sorted((source, target))))
    return dict(graph), edges


def stable_permutation(values: list[str], seed: int, namespace: str = "swc-global") -> dict[str, str]:
    ordered = sorted(values)
    ranked = sorted(ordered, key=lambda value: hashlib.sha256(f"{seed}\x1f{namespace}\x1f{value}".encode("utf-8")).digest())
    return dict(zip(ordered, ranked))


def shuffled_graph(graph: Graph, edges: set[tuple[str, str]], seed: int = 20260820, namespace: str = "swc-global") -> Graph:
    """Degree-preserving endpoint shuffle: relabel nodes by a deterministic permutation."""
    nodes = sorted(graph)
    permutation = stable_permutation(nodes, seed, namespace)
    shuffled: Graph = defaultdict(set)
    for left, right in edges:
        new_left, new_right = permutation[left], permutation[right]
        shuffled[new_left].add(new_right)
        shuffled[new_right].add(new_left)
    for node in nodes:
        shuffled[node]
    shuffled = dict(shuffled)
    if sorted(len(graph.get(n, ())) for n in nodes) != sorted(len(shuffled.get(n, ())) for n in nodes):
        raise AssertionError("endpoint shuffle did not preserve the degree multiset")
    return shuffled


def graph_stats(graph: Graph, edges: set[tuple[str, str]]) -> dict:
    return {"nodes": len(graph), "undirected_edges": len(edges), "nodes_with_edges": sum(bool(v) for v in graph.values())}


# --------------------------------------------------------------------------- metrics
def per_mention_recall(rankings: list[list[str]], gold_groups: list[list[set[str]]], k: int) -> dict:
    """Micro recall over annotated entity mentions: a mention counts as retrieved when any of its
    accepted ids is in the top-``k``."""
    hits = 0
    total = 0
    per_row = []
    for ranking, groups in zip(rankings, gold_groups):
        chosen = set(ranking[:k])
        row_hits = [bool(chosen & group) for group in groups]
        hits += sum(row_hits)
        total += len(row_hits)
        per_row.append((sum(row_hits), len(row_hits)))
    return {"k": k, "mention_hits": hits, "mentions": total, "recall_percent": 100.0 * hits / total if total else 0.0, "per_row": per_row}


def paired_bootstrap(a_hits: list[tuple[int, int]], b_hits: list[tuple[int, int]], samples: int = 10000, seed: int = 20260907) -> dict:
    """Paired utterance bootstrap of the per-mention recall difference (b minus a), in points."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a_hits, dtype=np.float64)
    b = np.asarray(b_hits, dtype=np.float64)
    n = len(a)
    point = 100.0 * (b[:, 0].sum() / b[:, 1].sum() - a[:, 0].sum() / a[:, 1].sum())
    draws = np.empty(samples)
    for index in range(samples):
        pick = rng.integers(0, n, size=n)
        sa, sb = a[pick], b[pick]
        draws[index] = 100.0 * (sb[:, 0].sum() / sb[:, 1].sum() - sa[:, 0].sum() / sa[:, 1].sum())
    return {"difference_pp": float(point), "ci95_pp": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))], "samples": samples, "seed": seed, "n": n}
