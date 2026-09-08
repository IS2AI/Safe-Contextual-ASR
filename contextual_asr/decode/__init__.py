"""Decoding with a speech LLM and its rank-16 adapter.

Every backbone module exposes ``Runtime(model, device, max_new_tokens, adapter)`` with a
``transcribe(audio_path, names) -> (hypothesis, prompt_tokens, seconds)`` method (Voxtral also
batches). ``run_decode`` drives a manifest through a runtime with resumable output and the same
result schema for all backbones.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from ..io import read_jsonl, resolve, write_json
from ..score import guard_repetition_loop, normalize_librispeech

BACKBONES = ("voxtral", "qwen_audio", "kimi_audio")


def load_runtime(backbone: str, model: str | Path, device: str, max_new_tokens: int, adapter: str | Path | None, **kwargs):
    if backbone == "voxtral":
        from .voxtral import VoxtralRuntime

        return VoxtralRuntime(model, device, max_new_tokens, adapter, **kwargs)
    if backbone == "qwen_audio":
        from .qwen_audio import QwenAudioRuntime

        return QwenAudioRuntime(model, device, max_new_tokens, adapter, **kwargs)
    if backbone == "kimi_audio":
        from .kimi_audio import KimiAudioRuntime

        return KimiAudioRuntime(model, device, max_new_tokens, adapter, **kwargs)
    raise ValueError(f"unknown backbone {backbone!r}; choose from {BACKBONES}")


def candidate_names(prediction: dict | None, k: int) -> list[str]:
    """Names of the top-``k`` retrieved candidates from a retrieval output row."""
    if prediction is None or k <= 0:
        return []
    items = prediction.get("candidates") or prediction.get("top_entities") or []
    names = [str(item.get("name") or item.get("word") or "").strip() for item in items[:k]]
    return [name for name in names if name]


def run_decode(
    runtime,
    manifest: str | Path,
    output: str | Path,
    *,
    retrieval: str | Path | None = None,
    top_k: int = 50,
    root: Path | None = None,
    start: int = 0,
    limit: int | None = None,
    batch_size: int = 1,
    log_every: int = 25,
) -> dict:
    """Decode every manifest row (optionally a slice) with the names of its retrieval row.

    Writes ``results.jsonl`` (resumable, manifest order) and ``summary.json`` under ``output``.
    """
    rows = read_jsonl(manifest)[start:]
    if limit is not None:
        rows = rows[:limit]
    predictions = {}
    if retrieval:
        predictions = {str(row["example_id"]): row for row in read_jsonl(retrieval)}
        missing = [str(row["example_id"]) for row in rows if str(row["example_id"]) not in predictions]
        if missing:
            raise ValueError(f"retrieval output lacks {len(missing)} manifest rows; first: {missing[0]}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results_path = output / "results.jsonl"
    done = read_jsonl(results_path) if results_path.exists() else []
    for index, result in enumerate(done):
        if index >= len(rows) or result["example_id"] != rows[index]["example_id"]:
            raise ValueError("existing results.jsonl is not a prefix of this manifest slice; use a new output directory")
    pending = rows[len(done):]
    started = time.perf_counter()
    with results_path.open("a", encoding="utf-8") as handle:
        for batch_start in range(0, len(pending), batch_size):
            batch = pending[batch_start:batch_start + batch_size]
            names = [candidate_names(predictions.get(str(row["example_id"])), top_k) if retrieval else [] for row in batch]
            items = [(resolve(row.get("audio_path") or row["audio"], root), context) for row, context in zip(batch, names)]
            outputs = runtime.transcribe_batch(items) if hasattr(runtime, "transcribe_batch") else [runtime.transcribe(*item) for item in items]
            for row, context, (hypothesis, prompt_tokens, seconds) in zip(batch, names, outputs):
                guard = guard_repetition_loop(hypothesis)
                result = {
                    "example_id": row["example_id"],
                    "split": row.get("split") or row.get("benchmark_split"),
                    "reference_text": row.get("reference_text", ""),
                    "hypothesis": guard.text,
                    "raw_hypothesis": hypothesis if guard.fired else None,
                    "normalized_hypothesis": normalize_librispeech(guard.text),
                    "names": context,
                    "prompt_tokens": int(prompt_tokens),
                    "seconds": float(seconds),
                    "repetition_guard_fired": guard.fired,
                }
                done.append(result)
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
            count = len(done)
            if batch_start == 0 or (batch_start // batch_size) % log_every == 0:
                print(f"decoded {count}/{len(rows)}  last: {done[-1]['normalized_hypothesis'][:60]!r}", flush=True)
    summary = {
        "backbone": type(runtime).__name__,
        "model": str(getattr(runtime, "model_name", "")),
        "adapter": str(getattr(runtime, "adapter_path", "")) or None,
        "examples": len(done),
        "retrieval": str(retrieval) if retrieval else None,
        "top_k": top_k if retrieval else 0,
        "elapsed_seconds": time.perf_counter() - started,
        "mean_seconds_per_example": sum(r["seconds"] for r in done) / max(1, len(done)),
        "mean_prompt_tokens": sum(r["prompt_tokens"] for r in done) / max(1, len(done)),
        "repetition_guard_fired": sum(bool(r["repetition_guard_fired"]) for r in done),
    }
    write_json(output / "summary.json", summary)
    return summary
