"""Prompt templates, exactly as used for the paper's decodes.

Each backbone has its own template with the same content: an instruction to transcribe, the
candidate spellings, and (for the chat-style backbones) a return-only line. The wording differs
slightly between backbones because each adapter was trained with the template its backbone
decodes with; the templates are reproduced verbatim here.
"""

from __future__ import annotations

HEAD = "Transcribe the audio in full. Return the complete spoken sentence exactly, with natural punctuation."
TAIL = "Return only the complete transcript, nothing else."


def _unique(names: list[str]) -> list[str]:
    return list(dict.fromkeys(name.strip() for name in names if name and name.strip()))


def kimi_prompt(names: list[str]) -> str:
    """Kimi-Audio (and the LibriSpeech-360 adapter training data of all backbones)."""
    names = _unique(names)
    if not names:
        return f"{HEAD}\n\n{TAIL}"
    bullets = "\n".join(f"- {name}" for name in names)
    return (
        f"{HEAD}\n\n"
        "If — and only if — a word you hear matches one of these names or rare terms, use its exact "
        "spelling. If an item below was not spoken, do not add it. When unsure, transcribe the word "
        "the way it sounds.\n"
        f"{bullets}\n\n{TAIL}"
    )


def voxtral_prompt(names: list[str]) -> str:
    """Voxtral: the flat session-vocabulary template used for every Voxtral decode."""
    names = _unique(names)
    if not names:
        return f"{HEAD} {TAIL}"
    bullets = "\n".join(f"- {name}" for name in names)
    return (
        f"{HEAD}\n\n"
        "The session vocabulary contains the following proper-name spellings. "
        "If — and only if — a word you hear matches one of them, use its exact spelling. "
        "If a name below was not spoken, do not add it. When unsure, transcribe the word the way it sounds.\n"
        f"{bullets}\n\n{TAIL}"
    )


QWEN_ASR_PREFIX = "<|startoftranscript|><|en|><|transcribe|><|en|><|notimestamps|><|wo_itn|>"


def qwen_audio_instruction(names: list[str]) -> str:
    """Qwen-Audio (base): a compact instruction placed between the audio tag and the ASR prefix."""
    names = _unique(names)
    if not names:
        return ""
    return "Possible spellings: " + "; ".join(names) + ". Use one only if it is spoken. "


def qwen_audio_source(audio_path: str, names: list[str]) -> str:
    return f"<audio>{audio_path}</audio>{qwen_audio_instruction(names)}{QWEN_ASR_PREFIX}"


def contextasr_prompt(names: list[str], domain: str | None = None) -> str:
    """ContextASR-Bench prompt family: none / coarse (domain) / fine (names)."""
    prompt = "Transcribe the English audio to text."
    if domain:
        prompt += f" This audio belongs to the {domain} field."
    if names:
        prompt += " It may contain the following words or phrases: " + ", ".join(_unique(names)) + "."
    return prompt


TEMPLATES = {"kimi": kimi_prompt, "voxtral": voxtral_prompt}
