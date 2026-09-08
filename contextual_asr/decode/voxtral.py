"""Voxtral-Small-24B-2507 (Mistral) with an optional PEFT adapter; batched greedy decoding."""

from __future__ import annotations

import time
from pathlib import Path

import torch

from ..prompt import voxtral_prompt


class VoxtralRuntime:
    def __init__(self, model: str | Path, device: str = "cuda:0", max_new_tokens: int = 160, adapter: str | Path | None = None, *, batch_size: int = 4) -> None:
        from transformers import AutoProcessor, VoxtralForConditionalGeneration

        self.model_name = str(model)
        self.adapter_path = str(adapter) if adapter else ""
        self.device = torch.device(device)
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.model = VoxtralForConditionalGeneration.from_pretrained(self.model_name, dtype=torch.bfloat16, device_map=device)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(adapter))
        self.model.eval()

    def prompt(self, names: list[str]) -> str:
        return voxtral_prompt(names)

    def _generate(self, items: list[tuple[Path, list[str]]]) -> list[tuple[str, int, float]]:
        return self._generate_prompts([(path, self.prompt(names)) for path, names in items])

    def transcribe_prompts(self, items: list[tuple[Path, str]]) -> list[tuple[str, int, float]]:
        """Decode with caller-supplied prompt text (used by benchmarks with their own templates)."""
        try:
            return self._generate_prompts(items)
        except torch.cuda.OutOfMemoryError:
            if len(items) == 1:
                raise
            torch.cuda.empty_cache()
            half = len(items) // 2
            return self.transcribe_prompts(items[:half]) + self.transcribe_prompts(items[half:])

    def _generate_prompts(self, items: list[tuple[Path, str]]) -> list[tuple[str, int, float]]:
        prompts = [prompt for _, prompt in items]
        conversations = [[{"role": "user", "content": [{"type": "audio", "path": str(path)}, {"type": "text", "text": prompt}]}] for (path, _), prompt in zip(items, prompts)]
        started = time.perf_counter()
        inputs = self.processor.apply_chat_template(conversations, return_tensors="pt", padding=True).to(self.device, dtype=torch.bfloat16)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False, num_beams=1)
        generated = output[:, inputs.input_ids.shape[1]:]
        responses = self.processor.batch_decode(generated, skip_special_tokens=True)
        per_item = (time.perf_counter() - started) / len(items)
        tokens = [len(self.processor.tokenizer(prompt, add_special_tokens=False)["input_ids"]) for prompt in prompts]
        return [(response.strip(), count, per_item) for response, count in zip(responses, tokens)]

    def transcribe_batch(self, items: list[tuple[Path, list[str]]]) -> list[tuple[str, int, float]]:
        try:
            return self._generate(items)
        except torch.cuda.OutOfMemoryError:
            if len(items) == 1:
                raise
            torch.cuda.empty_cache()
            half = len(items) // 2
            return self.transcribe_batch(items[:half]) + self.transcribe_batch(items[half:])

    def transcribe(self, path: Path, names: list[str]) -> tuple[str, int, float]:
        return self.transcribe_batch([(path, names)])[0]
