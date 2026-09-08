"""Retriever training data for LibriSpeech: queries from train-960 with their rare-word
positives, and the entry manifest of the rendered catalog.

Positives are the official rare words (``words/all_rare_words.txt`` of the is21 lists) that occur
in a training transcript and have a rendering in the catalog; utterances without one are dropped.
Speakers are split deterministically into ``train`` and ``val`` (5 %); no evaluation file is read.
The resulting manifests feed ``features.extract_features`` (queries at up to 768 tokens, entries
at up to 128) and then ``train.retriever.train_retriever``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from ..io import read_jsonl, write_json, write_jsonl
from ..score import normalize_librispeech

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def speaker_split(speaker_id: str | int, validation_ratio: float, seed: int) -> str:
    value = hashlib.sha256(f"{seed}:{speaker_id}".encode("utf-8")).digest()
    return "val" if int.from_bytes(value[:8], "big") / 2**64 < validation_ratio else "train"


def entry_manifest(renders: str | Path, output: str | Path) -> dict[str, str]:
    """Entry manifest rows from a catalog ``renders.jsonl``; returns term -> entity id."""
    rows = []
    term_to_id: dict[str, str] = {}
    for row in read_jsonl(renders):
        term = normalize_librispeech(row.get("name") or row.get("canonical_name") or "")
        if not term or term in term_to_id:
            continue
        term_to_id[term] = str(row["entity_id"])
        rows.append({"example_id": f"entry_{len(rows):06d}", "benchmark_split": "entries", "entity_id": str(row["entity_id"]), "name": row.get("name"), "term": term, "audio_path": row["audio_path"]})
    write_jsonl(output, rows)
    return term_to_id


def query_manifest(
    parquet_dirs: dict[str, str | Path],
    rare_words: str | Path,
    term_to_id: dict[str, str],
    output_dir: str | Path,
    *,
    validation_ratio: float = 0.05,
    seed: int = 20260721,
) -> dict:
    import pyarrow.parquet as pq

    rare = {line.strip().casefold().replace("’", "'") for line in Path(rare_words).read_text(encoding="utf-8").splitlines() if line.strip()}
    output_dir = Path(output_dir)
    audio_root = output_dir / "audio"
    rows = []
    stats: Counter = Counter()
    for split_name, directory in parquet_dirs.items():
        paths = sorted(Path(directory).glob("*.parquet"))
        if not paths:
            raise FileNotFoundError(f"no parquet shards in {directory}")
        for path in paths:
            for row in pq.read_table(path, columns=["audio", "text", "speaker_id", "chapter_id", "id"]).to_pylist():
                stats["source_rows"] += 1
                tokens = [t.casefold() for t in WORD_RE.findall(row["text"].replace("’", "'"))]
                positives = list(dict.fromkeys(t for t in tokens if t in rare and normalize_librispeech(t) in term_to_id))
                if not positives:
                    stats["without_positive"] += 1
                    continue
                speaker = str(row["speaker_id"])
                destination = audio_root / split_name / speaker / f"{row['id']}.flac"
                if not destination.exists():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    audio_bytes = (row.get("audio") or {}).get("bytes")
                    if not audio_bytes:
                        raise ValueError(f"embedded audio missing for {row['id']}")
                    destination.write_bytes(audio_bytes)
                split = speaker_split(speaker, validation_ratio, seed)
                rows.append({
                    "example_id": f"ls960_{split_name}_{row['id']}",
                    "benchmark_split": split,
                    "speaker_id": speaker,
                    "audio_path": str(destination),
                    "reference_text": normalize_librispeech(row["text"]),
                    "positive_entity_ids": [term_to_id[normalize_librispeech(t)] for t in positives],
                    "positive_terms": positives,
                })
                stats[f"{split}_queries"] += 1
                stats[f"{split}_positive_mentions"] += len(positives)
    train_speakers = {r["speaker_id"] for r in rows if r["benchmark_split"] == "train"}
    val_speakers = {r["speaker_id"] for r in rows if r["benchmark_split"] == "val"}
    if train_speakers & val_speakers:
        raise RuntimeError("speaker leakage between train and val")
    write_jsonl(output_dir / "query_manifest.jsonl", rows)
    summary = {"queries": len(rows), "train_speakers": len(train_speakers), "val_speakers": len(val_speakers), "validation_ratio": validation_ratio, "seed": seed, **stats}
    write_json(output_dir / "summary.json", summary)
    return summary
