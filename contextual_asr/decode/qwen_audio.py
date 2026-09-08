"""Qwen-Audio (base) with an optional PEFT adapter; greedy decoding, one utterance at a time.

The public Qwen-Audio code predates the Transformers cache classes and the stream-generator
import it uses is lazy-loaded here; two small source patches are applied to the checkpoint's
``modeling_qwen.py`` on first use (identical to the ones used for the paper).
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from ..features import load_qwen_audio_module, prepare_qwen_audio
from ..prompt import qwen_audio_source

_LEGACY_IMPORT = "        from transformers_stream_generator.main import NewGenerationMixin, StreamGenerationConfig\n"
_LAZY_IMPORT = (
    '        stream_module = importlib.import_module("transformers_stream_generator.main")\n'
    "        NewGenerationMixin = stream_module.NewGenerationMixin\n"
    "        StreamGenerationConfig = stream_module.StreamGenerationConfig\n"
)
_LEGACY_INSERT = (
    "        hidden_states = self.drop(hidden_states)\n"
    "        if audios is not None:\n"
    "            for idx, (i, a, b) in enumerate(audio_pos):\n"
    "                hidden_states[i][a : b+1] = audios[idx]\n"
)
_SAFE_INSERT = (
    "        hidden_states = self.drop(hidden_states)\n"
    "        if audios is not None:\n"
    "            hidden_states = hidden_states.clone()\n"
    "            for idx, (i, a, b) in enumerate(audio_pos):\n"
    "                hidden_states[i][a : b+1] = audios[idx]\n"
)


def patch_qwen_audio_source(model_path: str | Path) -> bool:
    """Make the checkpoint's ``modeling_qwen.py`` importable on current Transformers and safe for
    gradient checkpointing. Returns whether anything changed."""
    path = Path(model_path) / "modeling_qwen.py"
    text = path.read_text(encoding="utf-8")
    patched = text.replace(_LEGACY_IMPORT, _LAZY_IMPORT, 1).replace(_LEGACY_INSERT, _SAFE_INSERT, 1)
    if "import importlib" not in patched and _LAZY_IMPORT in patched:
        patched = "import importlib\n" + patched
    if patched == text:
        return False
    path.write_text(patched, encoding="utf-8")
    return True


def audio_info_for(path: Path, audio_module) -> dict:
    mel, after_cnn, tokens, _ = prepare_qwen_audio(path, audio_module)
    return {
        "input_audios": mel.unsqueeze(0),
        "input_audio_lengths": torch.tensor([[after_cnn, tokens]], dtype=torch.int32),
        "audio_span_tokens": [tokens + 2],
        "audio_urls": [str(path)],
    }


def move_audio_info(info: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in info.items():
        if torch.is_tensor(value):
            value = value.to(device=device, dtype=torch.bfloat16 if value.is_floating_point() else value.dtype)
        moved[key] = value
    return moved


class QwenAudioRuntime:
    def __init__(self, model: str | Path, device: str = "cuda:0", max_new_tokens: int = 128, adapter: str | Path | None = None) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = str(model)
        self.adapter_path = str(adapter) if adapter else ""
        self.device = torch.device(device)
        self.max_new_tokens = max_new_tokens
        patch_qwen_audio_source(model)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.decode([self.tokenizer.eod_id])
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, trust_remote_code=True, dtype=torch.bfloat16, low_cpu_mem_usage=True)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(adapter))
        self.model.to(self.device).eval()
        self.audio_module = load_qwen_audio_module(model)

    def transcribe(self, path: Path, names: list[str]) -> tuple[str, int, float]:
        path = Path(path).resolve()
        source = qwen_audio_source(str(path), names)
        info = audio_info_for(path, self.audio_module)
        inputs = self.tokenizer(source, audio_info=info, return_tensors="pt").to(self.device)
        length = inputs["input_ids"].shape[1]
        started = time.perf_counter()
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            generated = self.model.generate(
                **inputs,
                audio_info=move_audio_info(info, self.device),
                do_sample=False,
                use_cache=False,
                max_new_tokens=self.max_new_tokens,
                eos_token_id=self.tokenizer.eod_id,
                pad_token_id=self.tokenizer.eod_id,
            )
        seconds = time.perf_counter() - started
        new_tokens = generated[0, length:].detach().cpu().tolist()
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True, errors="ignore").strip()
        return text, int(length), seconds
