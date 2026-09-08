"""Rank-16 LoRA on the Qwen-Audio (base) decoder, audio tower frozen.

Qwen-Audio is not a chat model: the training source is ``<audio>path</audio>`` followed by the
compact spelling instruction and the ASR prefix (``prompt.qwen_audio_source``); the target is the
normalised transcript followed by ``<|endoftext|>``. Paper settings: rank 16, alpha 32, dropout
0.05, attention (c_attn, c_proj) and MLP (w1, w2, c_proj) of every layer, one epoch, learning rate
5e-5, batch 16, cosine schedule with 3 % warm-up.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import torch

from ..decode.qwen_audio import audio_info_for, move_audio_info, patch_qwen_audio_source
from ..features import load_qwen_audio_module
from ..io import read_jsonl, resolve, write_json
from ..prompt import qwen_audio_source

TARGET_REGEX = r"transformer\.h\.\d+\.(?:attn\.(?:c_attn|c_proj)|mlp\.(?:w1|w2|c_proj))"


def _names(row: dict) -> list[str]:
    return [str(name).strip() for name in row.get("context_names", []) if str(name).strip()]


def _batch(tokenizer, rows: list[dict], audio_module, root: Path | None):
    sources, texts, infos = [], [], []
    for row in rows:
        path = resolve(row["audio_path"], root).resolve()
        source = qwen_audio_source(str(path), _names(row))
        sources.append(source)
        texts.append(source + str(row["training_target"]).strip() + "<|endoftext|>")
        infos.append(audio_info_for(path, audio_module))
    inputs = tokenizer(texts, audio_info=infos, return_tensors="pt", padding=True)
    labels = inputs["input_ids"].clone()
    labels[inputs["attention_mask"] == 0] = -100
    for index, (source, info) in enumerate(zip(sources, infos)):
        prompt_length = int(tokenizer(source, audio_info=info, return_tensors="pt")["attention_mask"].sum())
        occupied = torch.nonzero(inputs["attention_mask"][index], as_tuple=False).flatten()
        start = int(occupied[0]) if len(occupied) else 0
        if len(occupied) <= prompt_length:
            raise ValueError(f"no target tokens for {rows[index]['example_id']}")
        labels[index, start:start + prompt_length] = -100
    inputs["labels"] = labels
    return dict(inputs), infos


def train_qwen_audio_adapter(
    manifest: str | Path,
    model: str | Path,
    output: str | Path,
    *,
    device: str = "cuda:0",
    epochs: int = 1,
    batch_size: int = 16,
    gradient_accumulation: int = 1,
    learning_rate: float = 5e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.03,
    max_grad_norm: float = 1.0,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    seed: int = 20260817,
    limit: int | None = None,
    max_steps: int | None = None,
    save_every: int = 250,
    root: Path | None = None,
) -> dict:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(seed)
    torch.manual_seed(seed)
    device_t = torch.device(device)
    rows = read_jsonl(manifest)
    random.Random(seed).shuffle(rows)
    if limit:
        rows = rows[:limit]
    patch_qwen_audio_source(model)
    tokenizer = AutoTokenizer.from_pretrained(str(model), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.decode([tokenizer.eod_id])
    net = AutoModelForCausalLM.from_pretrained(str(model), trust_remote_code=True, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    audio_module = load_qwen_audio_module(model)
    net = get_peft_model(net, LoraConfig(r=lora_rank, lora_alpha=lora_alpha, lora_dropout=lora_dropout, bias="none", task_type="CAUSAL_LM", target_modules=TARGET_REGEX))
    net.to(device_t)
    net.config.use_cache = False
    net.gradient_checkpointing_enable()
    net.enable_input_require_grads()
    net.train()
    trainable = [p for n, p in net.named_parameters() if p.requires_grad]
    if any("transformer.audio" in n for n, p in net.named_parameters() if p.requires_grad):
        raise RuntimeError("audio tower unexpectedly trainable")
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)
    total_steps = math.ceil(math.ceil(len(rows) / batch_size) / gradient_accumulation) * epochs
    if max_steps:
        total_steps = min(total_steps, max_steps)
    warmup = max(1, round(total_steps * warmup_ratio))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / warmup if s < warmup else max(0.0, 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "training_config.json", {"manifest": str(manifest), "model": str(model), "rows": len(rows), "epochs": epochs, "batch_size": batch_size, "gradient_accumulation": gradient_accumulation, "learning_rate": learning_rate, "lora_rank": lora_rank, "lora_alpha": lora_alpha, "lora_dropout": lora_dropout, "seed": seed, "total_steps": total_steps, "trainable_parameters": sum(p.numel() for p in trainable), "target_regex": TARGET_REGEX})
    step = micro = 0
    running = 0.0
    started = time.time()
    log = (output / "train_log.jsonl").open("a", encoding="utf-8")
    stop = False
    for epoch in range(1, epochs + 1):
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start:start + batch_size]
            batch, infos = _batch(tokenizer, batch_rows, audio_module, root)
            batch = {k: v.to(device_t) if torch.is_tensor(v) else v for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = net(**batch, audio_info=[move_audio_info(i, device_t) for i in infos], use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss near {batch_rows[-1]['example_id']}")
            (loss / gradient_accumulation).backward()
            running += float(loss.detach())
            micro += 1
            if micro < gradient_accumulation and start + len(batch_rows) < len(rows):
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
    tokenizer.save_pretrained(output / "adapter")
    summary = {"steps": step, "elapsed_seconds": time.time() - started, "adapter": str(output / "adapter"), "max_gpu_memory_gb": torch.cuda.max_memory_allocated(device_t) / 2**30}
    write_json(output / "summary.json", summary)
    return summary
