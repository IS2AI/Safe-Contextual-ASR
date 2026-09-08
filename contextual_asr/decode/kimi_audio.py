"""Kimi-Audio-7B-Instruct through the official ``kimia_infer`` package, with an optional PEFT
adapter on the language model; greedy (temperature 0) decoding.

Needs a clone of https://github.com/MoonshotAI/Kimi-Audio (``source``) and the model directory
downloaded from the Hugging Face hub (``moonshotai/Kimi-Audio-7B-Instruct``).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

from ..prompt import kimi_prompt


import contextlib


@contextlib.contextmanager
def language_model_without_flash_attention():
    """Load Kimi's language model on the standard attention path.

    Kimi-Audio's Whisper tokenizer needs the ``flash_attn`` package, but its language-model code
    switches to a flash-attention branch whenever the package is importable, and that branch is
    incompatible with the rotary-embedding helper of Transformers >= 4.50 (the paper's decodes
    used the standard path). Hide flash attention from the availability check while the model
    module is imported and built; the tokenizer keeps using it.
    """
    import transformers.utils as utils

    original = utils.is_flash_attn_2_available
    utils.is_flash_attn_2_available = lambda *args, **kwargs: False
    try:
        yield
    finally:
        utils.is_flash_attn_2_available = original


def ensure_generation_mixin(model) -> None:
    """Kimi-Audio's model class predates Transformers 4.50, where ``PreTrainedModel`` stopped
    inheriting ``GenerationMixin``; PEFT expects the mixin's methods on the base model. Kimi's own
    decoding loop does not use them, so mixing the class in is enough."""
    from transformers import GenerationMixin

    if not hasattr(type(model), "prepare_inputs_for_generation"):
        model.__class__ = type(type(model).__name__, (type(model), GenerationMixin), {})


class KimiAudioRuntime:
    def __init__(self, model: str | Path, device: str = "cuda:0", max_new_tokens: int = 256, adapter: str | Path | None = None, *, source: str | Path) -> None:
        self.model_name = str(model)
        self.adapter_path = str(adapter) if adapter else ""
        self.device = torch.device(device)
        self.max_new_tokens = max_new_tokens
        torch.cuda.set_device(self.device)
        sys.path.insert(0, str(Path(source).resolve()))
        import kimia_infer.api.kimia as kimia_api
        from kimia_infer.api.kimia import KimiAudio

        kimia_api.tqdm.tqdm = lambda iterable, *args, **kwargs: iterable  # no per-example progress bars
        with language_model_without_flash_attention():
            self.runtime = KimiAudio(self.model_name, load_detokenizer=False)
        if adapter:
            from peft import PeftConfig, PeftModel

            # A task-agnostic PeftModel forwards every argument untouched to Kimi's own forward,
            # which its decoding loop drives directly (the causal-LM wrapper of recent PEFT
            # versions rewrites position and cache arguments and breaks that loop).
            config = PeftConfig.from_pretrained(str(adapter))
            config.task_type = None
            self.runtime.alm = PeftModel.from_pretrained(self.runtime.alm, str(adapter), config=config).eval()

    def transcribe(self, path: Path, names: list[str]) -> tuple[str, int, float]:
        prompt = kimi_prompt(names)
        messages = [
            {"role": "user", "message_type": "text", "content": prompt},
            {"role": "user", "message_type": "audio", "content": str(path)},
        ]
        tokens = len(self.runtime.prompt_manager.text_tokenizer.encode(prompt, bos=False, eos=False))
        started = time.perf_counter()
        _, hypothesis = self.runtime.generate(
            messages,
            output_type="text",
            audio_temperature=0.0,
            audio_top_k=5,
            text_temperature=0.0,
            text_top_k=5,
            audio_repetition_penalty=1.0,
            audio_repetition_window_size=64,
            text_repetition_penalty=1.0,
            text_repetition_window_size=16,
            max_new_tokens=self.max_new_tokens,
        )
        return hypothesis, tokens, time.perf_counter() - started
