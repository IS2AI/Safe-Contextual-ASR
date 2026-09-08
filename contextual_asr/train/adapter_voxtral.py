"""Rank-16 LoRA on the language side of Voxtral-Small, trained on a manifest of
``{"example_id", "audio_path", "prompt", "training_target"}`` rows (see ``data.adapter_data``).

Paper settings: rank 16, alpha 32, dropout 0.05, attention and MLP projections of every language
layer, audio tower and projector frozen, one epoch, learning rate 1e-4, gradient accumulation 8,
cosine schedule with 3 % warm-up, loss on the assistant transcript tokens only.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import torch

from ..io import read_jsonl, resolve, write_json

TARGET_REGEX = (
    r"language_model\.model\.layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))"
)


def _example(processor, row: dict, eos_token_id: int, root: Path | None):
    audio_path = resolve(row["audio_path"], root)
    user = [{"role": "user", "content": [{"type": "audio", "path": str(audio_path)}, {"type": "text", "text": row["prompt"]}]}]
    prompt = processor.apply_chat_template(user, return_tensors="pt")
    full = processor.apply_chat_template(user + [{"role": "assistant", "content": row["training_target"]}], return_tensors="pt", continue_final_message=True)
    prompt_length = prompt.input_ids.shape[1]
    input_ids = full.input_ids
    if input_ids.shape[1] <= prompt_length or not torch.equal(input_ids[:, :prompt_length], prompt.input_ids):
        raise ValueError(f"chat-template prefix mismatch for {row['example_id']}")
    if eos_token_id is not None and input_ids[0, -1].item() != eos_token_id:
        input_ids = torch.cat([input_ids, torch.tensor([[eos_token_id]], dtype=input_ids.dtype)], dim=1)
        full["attention_mask"] = torch.cat([full.attention_mask, torch.ones((1, 1), dtype=full.attention_mask.dtype)], dim=1)
    full["input_ids"] = input_ids
    labels = input_ids.clone()
    labels[:, :prompt_length] = -100
    full["labels"] = labels
    return dict(full)


def train_voxtral_adapter(
    manifest: str | Path,
    model: str,
    output: str | Path,
    *,
    device: str = "cuda:0",
    epochs: int = 1,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.03,
    gradient_accumulation: int = 8,
    max_grad_norm: float = 1.0,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    seed: int = 7,
    limit: int | None = None,
    max_steps: int | None = None,
    save_every: int = 500,
    root: Path | None = None,
) -> dict:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, VoxtralForConditionalGeneration

    random.seed(seed)
    torch.manual_seed(seed)
    device_t = torch.device(device)
    rows = read_jsonl(manifest)
    random.Random(seed).shuffle(rows)
    if limit:
        rows = rows[:limit]
    processor = AutoProcessor.from_pretrained(model)
    net = VoxtralForConditionalGeneration.from_pretrained(model, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    net = get_peft_model(net, LoraConfig(r=lora_rank, lora_alpha=lora_alpha, lora_dropout=lora_dropout, bias="none", task_type="CAUSAL_LM", target_modules=TARGET_REGEX))
    net.to(device_t)
    net.config.use_cache = False
    net.gradient_checkpointing_enable()
    net.enable_input_require_grads()
    net.train()
    trainable = [p for n, p in net.named_parameters() if p.requires_grad]
    if any("language_model" not in n for n, p in net.named_parameters() if p.requires_grad):
        raise RuntimeError("LoRA targets leaked outside the language model")
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)
    total_steps = epochs * math.ceil(len(rows) / gradient_accumulation)
    if max_steps:
        total_steps = min(total_steps, max_steps)
    warmup = max(1, round(total_steps * warmup_ratio))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / warmup if s < warmup else max(0.0, 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = {"manifest": str(manifest), "model": model, "rows": len(rows), "epochs": epochs, "learning_rate": learning_rate, "gradient_accumulation": gradient_accumulation, "lora_rank": lora_rank, "lora_alpha": lora_alpha, "lora_dropout": lora_dropout, "seed": seed, "total_steps": total_steps, "trainable_parameters": sum(p.numel() for p in trainable), "target_regex": TARGET_REGEX}
    write_json(output / "training_config.json", config)
    eos = net.config.text_config.eos_token_id
    step = micro = 0
    running = 0.0
    started = time.time()
    log = (output / "train_log.jsonl").open("a", encoding="utf-8")
    stop = False
    for epoch in range(1, epochs + 1):
        for index, row in enumerate(rows, 1):
            batch = {k: (v.to(device_t, dtype=torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v.to(device_t) if torch.is_tensor(v) else v) for k, v in _example(processor, row, eos, root).items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = net(**batch, use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at {row['example_id']}")
            (loss / gradient_accumulation).backward()
            running += loss.item()
            micro += 1
            if micro % gradient_accumulation and index != len(rows):
                continue
            torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            record = {"step": step, "epoch": epoch, "loss": running / micro, "lr": scheduler.get_last_lr()[0], "elapsed_seconds": time.time() - started}
            log.write(json.dumps(record) + "\n")
            log.flush()
            running, micro = 0.0, 0
            if step == 1 or step % 10 == 0:
                print(json.dumps(record), flush=True)
            if save_every and step % save_every == 0:
                net.save_pretrained(output / f"checkpoint-{step}")
            if step >= total_steps:
                stop = True
                break
        if stop:
            break
    log.close()
    net.save_pretrained(output / "adapter")
    processor.save_pretrained(output / "adapter")
    summary = {"steps": step, "elapsed_seconds": time.time() - started, "adapter": str(output / "adapter"), "max_gpu_memory_gb": torch.cuda.max_memory_allocated(device_t) / 2**30}
    write_json(output / "summary.json", summary)
    return summary
