"""The LibriSpeech manifest builder on a synthetic two-utterance list set."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from contextual_asr.data.librispeech import entity_id_of, prepare_librispeech, wrong_lists
from contextual_asr.io import read_jsonl


def _write_lists(root: Path) -> None:
    ref = root / "ref"
    ref.mkdir(parents=True)
    rows = [("1-2-0001", "hello fauchelevent", ["fauchelevent"], ["fauchelevent", "abbut", "aaronic"]), ("1-2-0002", "plain speech", [], ["zed", "abbut"])]
    for split in ("test-clean", "test-other"):
        for size in (100, 500, 1000, 2000):
            with (ref / f"{split}.biasing_{size}.tsv").open("w") as handle:
                for utt, text, rare, pool in rows:
                    handle.write(f"{utt}\t{text}\t{json.dumps(rare)}\t{json.dumps(pool)}\n")
    (root / "words").mkdir()
    (root / "words" / "all_rare_words.txt").write_text("fauchelevent\nabbut\naaronic\nzed\nawa\nawa'\n")


def test_prepare_and_wrong_lists(tmp_path: Path):
    lists = tmp_path / "lists"
    _write_lists(lists)
    audio = tmp_path / "audio"
    for split in ("test-clean", "test-other"):
        for utt in ("1-2-0001", "1-2-0002"):
            path = audio / split / "1" / "2" / f"{utt}.flac"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, np.zeros(1600, dtype=np.float32), 16000)
    summary = prepare_librispeech(lists, audio, tmp_path / "out")
    names = read_jsonl(tmp_path / "out" / "names.jsonl")
    assert summary["catalog_words"] == 5 and len(names) == 5  # awa and awa' share one entry
    assert names[0]["entity_id"] == entity_id_of(names[0]["name"])
    manifest = read_jsonl(tmp_path / "out" / "test-other_n2000.jsonl")
    assert manifest[0]["pool"] == ["fauchelevent", "abbut", "aaronic"]
    retrieval = tmp_path / "retrieval.jsonl"
    retrieval.write_text("".join(json.dumps({"example_id": r["example_id"], "candidates": [{"name": w} for w in r["pool"]]}) + "\n" for r in manifest))
    report = wrong_lists(tmp_path / "out" / "test-other_n2000.jsonl", retrieval, tmp_path / "wrong.jsonl")
    wrong = read_jsonl(tmp_path / "wrong.jsonl")
    assert report["accidental_gold_overlap_rows"] == 0 and wrong[0]["donor_example_id"] == "1-2-0002"
