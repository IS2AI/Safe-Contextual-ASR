"""Rank-16 LoRA on the shared language transformer of Kimi-Audio-7B-Instruct.

Uses Kimi-Audio's official ``LazySupervisedDataset`` and loss (audio + text streams); the
Whisper encoder, VQ adaptor, audio-only layers, heads and base weights stay frozen. Paper
settings: rank 16, alpha 32, dropout 0.05, one epoch, learning rate 5e-5, 32 examples per
optimiser step, cosine schedule with 3 % warm-up. Single-GPU version of the paper's trainer
(the paper used the same code with data parallelism).
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import torch

from ..io import read_jsonl, write_json

TARGET_REGEX = r"model\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))"


def _official_loss(outputs, labels) -> torch.Tensor:
    audio_logits, text_logits = outputs.logits
    audio_labels, text_labels, audio_mask, text_mask = labels
    audio_loss = torch.nn.functional.cross_entropy(audio_logits.view(-1, audio_logits.shape[-1]), audio_labels.view(-1), reduction="none")
    text_loss = torch.nn.functional.cross_entropy(text_logits.view(-1, text_logits.shape[-1]), text_labels.view(-1), reduction="none")
    return (audio_loss * audio_mask.view(-1)).sum() / (audio_mask.sum() + 1e-4) + (text_loss * text_mask.view(-1)).sum() / (text_mask.sum() + 1e-4)


def train_kimi_adapter(
    manifest: str | Path,
    model: str | Path,
    source: str | Path,
    output: str | Path,
    *,
    device: str = "cuda:0",
    epochs: int = 1,
    learning_rate: float = 5e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.03,
    gradient_accumulation: int = 32,
    max_grad_norm: float = 1.0,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    seed: int = 20260821,
    limit: int | None = None,
    max_steps: int | None = None,
    save_every: int = 500,
) -> dict:
    sys.path.insert(0, str(Path(source).resolve()))
    from finetune_codes.datasets import LazySupervisedDataset
    from kimia_infer.models.tokenizer.whisper_Lv3.whisper import WhisperEncoder
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(seed)
    torch.manual_seed(seed)
    device_t = torch.device(device)
    torch.cuda.set_device(device_t)
    rows = read_jsonl(manifest)
    random.Random(seed).shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
    for row in rows:
        for message in row["conversation"]:
            if message.get("message_type") == "audio" and "audio_tokens" not in message:
                raise ValueError("manifest has no semantic audio tokens; run data.kimi.add_semantic_tokens first")
    from ..decode.kimi_audio import language_model_without_flash_attention

    with language_model_without_flash_attention():
        net = AutoModelForCausalLM.from_pretrained(str(model), trust_remote_code=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    from ..decode.kimi_audio import ensure_generation_mixin

    ensure_generation_mixin(net)
    net = get_peft_model(net, LoraConfig(r=lora_rank, lora_alpha=lora_alpha, lora_dropout=lora_dropout, bias="none", task_type="CAUSAL_LM", target_modules=TARGET_REGEX))
    net.to(device_t)
    net.config.use_cache = False
    net.gradient_checkpointing_enable()
    net.enable_input_require_grads()
    net.train()
    whisper = WhisperEncoder(str(Path(model) / "whisper-large-v3"), mel_batch_size=20, unfreeze_online_whisper_model=False).to(device=device_t, dtype=torch.bfloat16).eval()
    for parameter in whisper.parameters():
        parameter.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(str(model), trust_remote_code=True)
    dataset = LazySupervisedDataset(rows, whisper_model=whisper, text_tokenizer=tokenizer, max_len=8192, kimia_token_offset=net.config.kimia_token_offset)
    trainable = [p for n, p in net.named_parameters() if p.requires_grad]
    if any("model.layers" not in n or "lora_" not in n for n, p in net.named_parameters() if p.requires_grad):
        raise RuntimeError("invalid Kimi LoRA targets")
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)
    total_steps = epochs * math.ceil(len(rows) / gradient_accumulation)
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)
    warmup = max(1, round(total_steps * warmup_ratio))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / warmup if s < warmup else max(0.0, 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "training_config.json", {"manifest": str(manifest), "model": str(model), "rows": len(rows), "epochs": epochs, "learning_rate": learning_rate, "gradient_accumulation": gradient_accumulation, "lora_rank": lora_rank, "lora_alpha": lora_alpha, "lora_dropout": lora_dropout, "seed": seed, "total_steps": total_steps, "trainable_parameters": sum(p.numel() for p in trainable), "target_regex": TARGET_REGEX})
    total_rows = epochs * len(rows)
    cursor = step = 0
    started = time.time()
    log = (output / "train_log.jsonl").open("a", encoding="utf-8")
    while cursor < total_rows and step < total_steps:
        running = torch.zeros((), device=device_t)
        for micro in range(gradient_accumulation):
            item = dict(dataset[(cursor + micro) % len(rows)])
            waveform = item.pop("whisper_input_feature")[0]
            labels = tuple(v.to(device_t) for v in item.pop("labels"))
            batch = {k: v.to(device_t) for k, v in item.items()}
            with torch.no_grad():
                continuous = whisper(waveform)
                continuous = continuous.reshape(continuous.shape[0], continuous.shape[1] // 4, continuous.shape[2] * 4)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = _official_loss(net(**batch, whisper_input_feature=[continuous], use_cache=False, return_dict=True), labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at cursor {cursor + micro}")
            (loss / gradient_accumulation).backward()
            running += loss.detach().float()
        torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        cursor = min(total_rows, cursor + gradient_accumulation)
        record = {"step": step, "epoch": cursor / len(rows), "loss": float(running.item()) / gradient_accumulation, "lr": scheduler.get_last_lr()[0], "elapsed_seconds": time.time() - started}
        log.write(json.dumps(record) + "\n")
        log.flush()
        if step == 1 or step % 10 == 0:
            print(json.dumps(record), flush=True)
        if save_every and step % save_every == 0:
            net.save_pretrained(output / f"checkpoint-{step}")
    log.close()
    net.save_pretrained(output / "adapter")
    summary = {"steps": step, "elapsed_seconds": time.time() - started, "adapter": str(output / "adapter"), "max_gpu_memory_gb": torch.cuda.max_memory_allocated(device_t) / 2**30}
    write_json(output / "summary.json", summary)
    return summary
