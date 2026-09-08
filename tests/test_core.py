"""CPU unit tests: search, rerank, prompts, repetition guard, scorer parsing, manifest builder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from contextual_asr.prompt import kimi_prompt, qwen_audio_source, voxtral_prompt
from contextual_asr.rerank import coherence_rerank, coherence_values, load_graph, per_mention_recall, shuffled_graph
from contextual_asr.score import guard_repetition_loop, normalize_librispeech, parse_is21_output
from contextual_asr.search import bias_recall, search_catalog, search_pools


def unit(rows: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((rows, dim)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_search_catalog_matches_brute_force():
    catalog = unit(300, 16, 1)
    queries = unit(7, 16, 2)[:, None, :].repeat(4, axis=1)  # 4 identical slots
    scores, rows = search_catalog(queries, catalog, k=5)
    expected = np.argsort(-(queries[:, 0] @ catalog.T), axis=1)[:, :5]
    assert (rows == expected).all()
    assert np.allclose(scores, np.take_along_axis(queries[:, 0] @ catalog.T, expected, axis=1), atol=1e-5)


def test_search_pools_ranks_within_pool_only():
    catalog = unit(50, 8, 3)
    queries = unit(2, 8, 4)
    pools = [[1, 5, 9, 13], [2, 4]]
    scores, rows = search_pools(queries, pools, catalog, k=10)
    assert set(rows[0].tolist()) == {1, 5, 9, 13} and len(rows[1]) == 2
    assert all(bool(np.all(np.diff(s) <= 1e-6)) for s in scores)


def test_bias_recall_counts_mentions():
    report = bias_recall([["a", "b", "c"], ["x"]], [["a", "z"], []], cutoffs=(1, 2))
    assert report["gold_mentions"] == 2 and report["BiasRecall@1"] == 0.5 and report["BiasRecall@2"] == 0.5


def test_coherence_prefers_connected_candidate():
    # Twenty candidates on an even score ladder; the acoustic leader C has no in-list neighbour,
    # the runners-up A and B are connected to each other.
    ids = ["C", "A", "B"] + [f"D{i}" for i in range(17)]
    scores = {name: 0.90 - 0.001 * index for index, name in enumerate(ids)}
    graph = {"A": {"B"}, "B": {"A"}}
    values = coherence_values(ids, scores, graph)
    assert values["C"] == 0.0 and values["A"] > 0 and values["B"] > 0
    order = coherence_rerank(ids, scores, graph, weight=0.25)
    assert order[0] == "A" and order[1] == "B" and order[2] == "C"
    assert order[3:] == ids[3:]  # unsupported candidates keep their acoustic order


def test_shuffle_preserves_degrees(tmp_path: Path):
    path = tmp_path / "graph.jsonl"
    rows = [{"entity_id": "Q1", "neighbors": [{"target_id": "Q2"}, {"target_id": "Q3"}]}, {"entity_id": "Q2", "neighbors": [{"target_id": "Q3"}]}, {"entity_id": "Q4", "neighbors": []}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    graph, edges = load_graph(path)
    shuffled = shuffled_graph(graph, edges, seed=1)
    assert sorted(len(v) for v in graph.values()) == sorted(len(v) for v in shuffled.values())


def test_per_mention_recall():
    report = per_mention_recall([["a", "b"], ["c"]], [[{"a"}, {"x"}], [{"c"}]], k=2)
    assert report["mention_hits"] == 2 and report["mentions"] == 3


def test_prompts():
    assert kimi_prompt([]) .startswith("Transcribe the audio in full.")
    assert "- Fauchelevent" in kimi_prompt(["Fauchelevent", "Fauchelevent"])
    assert "session vocabulary" in voxtral_prompt(["x"]) and voxtral_prompt([]).endswith("nothing else.")
    assert qwen_audio_source("/a.wav", ["x", "y"]).startswith("<audio>/a.wav</audio>Possible spellings: x; y.")


def test_repetition_guard_and_normalisation():
    looped = "the cat sat " + "on the mat " * 12
    guard = guard_repetition_loop(looped)
    assert guard.fired and guard.removed_tokens > 0
    assert not guard_repetition_loop("we went home and then we went home").fired
    assert normalize_librispeech("Jean-Valjean's  FAUCHELEVENT!") == "jean valjean's fauchelevent"


def test_parse_is21_output():
    text = "WER: error_rate=2.0731, ref_words=52576, subs=819, ins=99, dels=172\nU-WER: error_rate=1.476, ref_words=46815, subs=437, ins=99, dels=155\nB-WER: error_rate=6.9259, ref_words=5761, subs=382, ins=0, dels=17"
    metrics = parse_is21_output(text)
    assert metrics["B-WER"]["error_rate_percent"] == pytest.approx(6.9259)
