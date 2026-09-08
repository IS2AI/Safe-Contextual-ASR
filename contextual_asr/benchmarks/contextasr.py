"""ContextASR-Bench (Speech-EN) with Voxtral: four prompt conditions, scored by the benchmark's
own pipeline.

Conditions: ``none`` (plain instruction), ``fine`` (benchmark entity list), ``wrong`` (another
utterance's entity list from the same domain, own entities removed), ``retrieved`` (names from a
retrieval output; no domain sentence, like ``none``). The dataset is ``MrSupW/ContextASR-Bench``;
``data_dir`` holds ``ContextASR-Speech_English.jsonl`` and the audio; ``evaluation_code`` is the
benchmark's ``code/evaluation`` directory.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path

from ..decode import candidate_names
from ..io import read_jsonl, write_json
from ..prompt import contextasr_prompt
from ..score import score_contextasr


def wrong_contexts(rows: list[dict]) -> dict[str, list[str]]:
    """Rotate entity lists within domain (offset 17), removing the utterance's own entities."""
    ordered_all = sorted(rows, key=lambda r: r["uniq_id"])
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["domain_label"]].append(row)
    wrong = {}
    for members in groups.values():
        ordered = sorted(members, key=lambda r: r["uniq_id"])
        offset = 17 if len(ordered) > 17 else 1
        for index, row in enumerate(ordered):
            own = {str(v).casefold() for v in row["entity_list"]}
            candidates: list[str] = []
            for step in range(len(ordered) - 1):
                donor = ordered[(index + offset + step) % len(ordered)]
                candidates = [v for v in donor["entity_list"] if str(v).casefold() not in own]
                if candidates:
                    break
            if not candidates:
                start = ordered_all.index(row)
                for step in range(1, len(ordered_all)):
                    donor = ordered_all[(start + step) % len(ordered_all)]
                    candidates = [v for v in donor["entity_list"] if str(v).casefold() not in own]
                    if candidates:
                        break
            wrong[row["uniq_id"]] = candidates
    return wrong


def build_prompt(row: dict, condition: str, retrieval: dict | None, wrong: dict[str, list[str]], top_k: int) -> str:
    if condition == "none":
        return contextasr_prompt([])
    if condition == "retrieved":
        return contextasr_prompt(candidate_names(retrieval.get(row["uniq_id"]) if retrieval else None, top_k))
    names = row["entity_list"] if condition == "fine" else wrong[row["uniq_id"]]
    return contextasr_prompt(names, domain=row["domain_label"])


def run_contextasr(runtime, data_dir: str | Path, output: str | Path, conditions: list[str], *, retrieval: str | Path | None = None, top_k: int = 50, batch_size: int = 4, shard: int = 0, num_shards: int = 1, limit: int | None = None) -> dict:
    data_dir = Path(data_dir)
    rows = read_jsonl(data_dir / "ContextASR-Speech_English.jsonl")
    if limit:
        rows = rows[:limit]
    rows = rows[shard::num_shards]
    predictions = {r["uniq_id"]: r for r in read_jsonl(retrieval)} if retrieval else None
    wrong = wrong_contexts(read_jsonl(data_dir / "ContextASR-Speech_English.jsonl")) if "wrong" in conditions else {}
    output = Path(output)
    summary = {}
    for condition in conditions:
        cell = output / f"{condition}_shard{shard}of{num_shards}"
        cell.mkdir(parents=True, exist_ok=True)
        results = cell / "results.jsonl"
        done = {json.loads(l)["uniq_id"] for l in results.open()} if results.exists() else set()
        todo = [r for r in rows if r["uniq_id"] not in done]
        started = time.time()
        with results.open("a", encoding="utf-8") as handle:
            for start in range(0, len(todo), batch_size):
                batch = todo[start:start + batch_size]
                items = [(data_dir / r["audio"], build_prompt(r, condition, predictions, wrong, top_k)) for r in batch]
                outputs = runtime.transcribe_prompts(items)
                for row, (text, tokens, seconds) in zip(batch, outputs):
                    handle.write(json.dumps({"uniq_id": row["uniq_id"], "asr_text": text, "prompt_tokens": tokens, "seconds": seconds}, ensure_ascii=False) + "\n")
                handle.flush()
                if (start // batch_size) % 25 == 0:
                    print(f"{condition}: {start + len(batch)}/{len(todo)}", flush=True)
        summary[condition] = {"rows": len(rows), "new": len(todo), "seconds": time.time() - started}
    write_json(output / f"run_shard{shard}of{num_shards}.json", summary)
    return summary


def pack_and_score(data_dir: str | Path, output: str | Path, evaluation_code: str | Path) -> dict:
    """Merge every condition's shards into the benchmark format and run its scoring scripts."""
    data_dir, output = Path(data_dir), Path(output)
    rows = {r["uniq_id"]: {**r, "asr_info": {}} for r in read_jsonl(data_dir / "ContextASR-Speech_English.jsonl")}
    labels: set[str] = set()
    for cell in sorted(output.glob("*_shard*of*")):
        label = re.sub(r"_shard\d+of\d+$", "", cell.name)
        labels.add(label)
        for row in read_jsonl(cell / "results.jsonl"):
            if row["uniq_id"] in rows:
                rows[row["uniq_id"]]["asr_info"][label] = {"asr_text": row["asr_text"]}
    incomplete = {label: sum(label in r["asr_info"] for r in rows.values()) for label in labels}
    incomplete = {k: v for k, v in incomplete.items() if v != len(rows)}
    if incomplete:
        raise ValueError(f"refusing to score incomplete conditions (expected {len(rows)} rows): {incomplete}")
    merged = output / "merged.jsonl"
    with merged.open("w", encoding="utf-8") as handle:
        for row in rows.values():
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    table = score_contextasr(evaluation_code, merged, output)
    print(json.dumps(table, indent=2))
    return table
