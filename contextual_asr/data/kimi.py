"""Kimi-Audio training data: the adapter manifest in Kimi's conversation format, plus the
semantic audio tokens that Kimi-Audio's official fine-tuning code expects.

Both steps need a clone of https://github.com/MoonshotAI/Kimi-Audio (``source``) and the model
directory (``moonshotai/Kimi-Audio-7B-Instruct``), whose ``glm-4-voice-tokenizer`` produces the
tokens.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ..io import read_jsonl, resolve, write_json


def to_kimi_manifest(manifest: str | Path, output: str | Path, root: Path | None = None) -> dict:
    rows = read_jsonl(manifest)
    conditions: dict[str, int] = {}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            condition = row.get("condition", "unknown")
            conditions[condition] = conditions.get(condition, 0) + 1
            handle.write(json.dumps({
                "example_id": row["example_id"],
                "condition": condition,
                "task_type": "understanding",
                "conversation": [
                    {"role": "user", "message_type": "text", "content": row["prompt"]},
                    {"role": "user", "message_type": "audio", "content": str(resolve(row["audio_path"], root))},
                    {"role": "assistant", "message_type": "text", "content": row["training_target"]},
                ],
            }, ensure_ascii=False) + "\n")
    summary = {"rows": len(rows), "conditions": conditions, "output": str(output)}
    write_json(output.with_suffix(".summary.json"), summary)
    return summary


def add_semantic_tokens(source: str | Path, model: str | Path, manifest: str | Path, output: str | Path, *, device: str = "cuda:0", batch_size: int = 64, limit: int | None = None) -> dict:
    import torch

    sys.path.insert(0, str(Path(source).resolve()))
    from kimia_infer.models.tokenizer.glm4_tokenizer import Glm4Tokenizer
    from kimia_infer.models.tokenizer.glm4_utils import extract_speech_token

    device_t = torch.device(device)
    torch.cuda.set_device(device_t)
    rows = read_jsonl(manifest)
    if limit is not None:
        rows = rows[:limit]
    output = Path(output)
    done_rows = read_jsonl(output) if output.exists() else []
    if [r["example_id"] for r in rows[: len(done_rows)]] != [r["example_id"] for r in done_rows]:
        raise ValueError("existing output is not an ordered prefix of the input manifest")
    tokenizer = Glm4Tokenizer(str(Path(model) / "glm-4-voice-tokenizer")).to(device_t).eval()
    pending = rows[len(done_rows):]
    written = len(done_rows)
    with output.open("a" if done_rows else "w", encoding="utf-8") as handle:
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            audio_messages = []
            for row in batch:
                messages = [m for m in row["conversation"] if m.get("message_type") == "audio"]
                if len(messages) != 1:
                    raise ValueError(f"expected one audio message for {row['example_id']}")
                audio_messages.append(messages[0])
            with torch.inference_mode():
                tokens = extract_speech_token(tokenizer.whisper_model, tokenizer.feature_extractor, [m["content"] for m in audio_messages])
            for row, message, values in zip(batch, audio_messages, tokens):
                message["audio_tokens"] = values
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
            handle.flush()
            print(f"tokenized {written}/{len(rows)}", flush=True)
    summary = {"rows": written, "complete": written == len(rows), "output": str(output)}
    write_json(output.with_suffix(".summary.json"), summary)
    return summary
