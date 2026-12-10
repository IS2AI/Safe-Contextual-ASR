from pathlib import Path
from string import ascii_lowercase

import numpy as np
import pytest

from contextual_asr.cli import main
from contextual_asr.io import read_jsonl, write_json, write_jsonl
from contextual_asr.retriever import RetrieverHeads
from contextual_asr.score import unspoken_list_word_count
from contextual_asr.search import Catalog


def test_unspoken_list_words():
    assert unspoken_list_word_count("amy eve", "amy amy beth beth other", ["Amy", "amy", "beth", "eve"]) == 3
    assert unspoken_list_word_count("amy", "amy amy", []) == 0


def test_training_recipes(tmp_path: Path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("jellyfish")
    shards = tmp_path / "shards"
    shards.mkdir()
    # Speaker 10 falls into the paper's held-out bucket. Its words still belong to the training catalog.
    vocabulary = " ".join("name" + a + b for a in "abcd" for b in ascii_lowercase)
    for i, (speaker, text) in enumerate([(1, "Alice"), (1, "the"), (10, vocabulary)]):
        row = {"id": f"{speaker}-2-{i:04}", "speaker_id": speaker, "chapter_id": 2, "text": text, "audio": {"bytes": b"fixture"}}
        pq.write_table(pa.Table.from_pylist([row]), shards / f"{i}.parquet")

    def prepare(name, *args):
        dest = tmp_path / name
        main(["prepare-adapter-data", "--parquet-dir", str(shards), "--output", str(dest), *args])
        return read_jsonl(dest / "train.jsonl")

    correct = prepare("correct", "--paper-recipe", "LoRA-C", "--limit", "2")
    mixed = prepare("mixed", "--paper-recipe", "LoRA-M")
    assert [r["example_id"] for r in correct] == [r["example_id"] for r in mixed] == ["ls360_1-2-0000", "ls360_1-2-0001"]
    assert [r["condition"] for r in correct] == ["correct", "none"]
    assert "alice" in correct[0]["context_names"] and len(correct[0]["context_names"]) == 56
    assert correct[1]["context_names"] == []
    assert mixed[0]["condition"] == "wrong" and "alice" not in mixed[0]["context_names"]
    original = prepare("default")
    assert len(original) == 3 and len(original[0]["context_names"]) == 5


def test_retrieval_creates_and_reuses_query_cache(tmp_path: Path):
    features = tmp_path / "features"
    features.mkdir()
    write_json(features / "summary.json", {})
    np.save(features / "sequence_features.npy", np.ones((1, 2, 4), dtype=np.float32))
    np.save(features / "sequence_lengths.npy", np.array([2]))
    write_jsonl(features / "metadata.jsonl", [{"example_id": "speech", "split": "test", "rare_words": ["alice"]}])
    catalog = tmp_path / "catalog"
    Catalog(np.eye(4, dtype=np.float32), list("abcd"), ["alice", "bob", "cleo", "dan"]).save(catalog)
    checkpoint = tmp_path / "heads.pt"
    RetrieverHeads(input_dim=4, hidden_dim=4, output_dim=4, query_slots=2).save_checkpoint(checkpoint)
    cache = tmp_path / "cache" / "queries.npy"
    args = ["retrieve", "--query-features", str(features), "--catalog", str(catalog),
            "--checkpoint", str(checkpoint), "--queries-cache", str(cache), "--device", "cpu"]
    main([*args, "--output", str(tmp_path / "short"), "--top-k", "2"])
    assert cache.is_file()
    checkpoint.unlink()  # A cache hit can complete without the encoder checkpoint.
    main([*args, "--output", str(tmp_path / "long"), "--top-k", "4"])
    short = read_jsonl(tmp_path / "short/retrieval.jsonl")[0]["candidates"]
    long = read_jsonl(tmp_path / "long/retrieval.jsonl")[0]["candidates"]
    assert len(long) == 4 and short == long[:2]
