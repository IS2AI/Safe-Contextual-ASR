"""Adapter training data from LibriSpeech train-clean-360.

In mixed-list training, a hash assigns none / correct / wrong / confusable at
30 / 40 / 20 / 10 percent before fallbacks:

* ``none``        no list in the prompt;
* ``correct``     up to two rare words of the transcript plus distractors;
* ``wrong``       distractors absent from the transcript;
* ``confusable``  a correct list where one distractor is a phonetic near-neighbour of a gold word.

The Table II recipes use 20–80 names per nonempty list and hold out development speakers.
LoRA-C uses a correct list on every utterance with a rare word. The default mixed-list
recipe uses five names and includes all speakers.

The training target is always the normalised transcript. Rare words are transcript tokens of at
least four letters that occur at most 20 times in the training transcripts; the evaluation lists
are never read. The prompt is the Kimi/LibriSpeech-360 template (``prompt.kimi_prompt``); the
Voxtral trainer uses the same manifest, the Qwen-Audio trainer reads ``context_names`` and builds
its own compact instruction.

Input: the Hugging Face Parquet conversion of ``train.clean.360`` (columns ``audio``, ``text``,
``speaker_id``, ``chapter_id``, ``id``); audio is written out as FLAC.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..io import write_json
from ..prompt import kimi_prompt

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
CONDITIONS = ((30, "none"), (70, "correct"), (90, "wrong"), (100, "confusable"))
STOPWORDS = {
    "about", "after", "again", "against", "almost", "also", "among", "another", "because", "been",
    "before", "being", "between", "both", "could", "does", "doing", "down", "during", "each",
    "either", "enough", "every", "from", "further", "had", "has", "have", "having", "here", "hers",
    "him", "himself", "into", "itself", "just", "more", "most", "much", "must", "never", "only",
    "other", "ours", "over", "same", "should", "some", "such", "than", "that", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "under",
    "until", "very", "was", "were", "what", "when", "where", "which", "while", "who", "whom",
    "whose", "will", "with", "would", "your", "yours", "the", "and", "for", "not", "you", "but",
    "his", "her", "she", "its",
}


def _stable_int(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("\0".join(map(str, parts)).encode("utf-8")).digest()[:8], "big")


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in WORD_RE.findall(text)]


def _phonetic_keys(term: str, *, split_tokens: bool = False) -> list[str]:
    try:
        import jellyfish
    except ImportError as error:  # pragma: no cover
        raise ImportError("pip install jellyfish (needed for the confusable condition)") from error
    if split_tokens:
        parts = term.split("'")
        metaphone = "".join(jellyfish.metaphone(part) for part in parts)
        soundex = jellyfish.soundex("".join(parts))
        return [f"{kind}:{key}" for kind, key in (("metaphone", metaphone), ("soundex", soundex)) if key]
    return [f"metaphone:{jellyfish.metaphone(term)}", f"soundex:{jellyfish.soundex(term)}"]


def _stable_order(values: list[str], example_id: str, purpose: str) -> list[str]:
    return sorted(values, key=lambda value: (_stable_int(example_id, purpose, value), value))


def _pad(selected: list[str], vocabulary: list[str], forbidden: set[str], example_id: str, limit: int) -> list[str]:
    result = list(dict.fromkeys(selected))
    size = len(vocabulary)
    if len(result) < limit and size:
        index = _stable_int(example_id, "distractor-start") % size
        stride = 1 if size == 1 else 1 + _stable_int(example_id, "distractor-stride") % (size - 1)
        while math.gcd(stride, size) != 1:
            stride = stride % size + 1
        for _ in range(size):
            value = vocabulary[index]
            index = (index + stride) % size
            if value in forbidden or value in result:
                continue
            result.append(value)
            if len(result) == limit:
                break
    return _stable_order(result[:limit], example_id, "candidate-position")


def _context(example_id: str, text: str, assigned: str, vocabulary: list[str], rare_terms: set[str], confusables: dict[str, list[str]], limit: int) -> tuple[str, list[str], list[str]]:
    transcript = set(_tokens(text))
    gold = _stable_order(list(transcript & rare_terms), example_id, "gold")[:2]
    if assigned == "none":
        return "none", [], gold
    if assigned == "wrong":
        names = _pad([], vocabulary, transcript, example_id, limit)
        return ("wrong", names, gold) if names else ("none", [], gold)
    if not gold:
        return "none", [], []
    if assigned == "confusable":
        confuser = next((c for g in gold for c in _stable_order(confusables.get(g, []), example_id, "confusable") if c not in transcript), None)
        if confuser:
            return "confusable", _pad(gold + [confuser], vocabulary, set(), example_id, limit), gold
        assigned = "correct"
    return assigned, _pad(gold, vocabulary, set(), example_id, limit), gold


def prepare_adapter_data(parquet_dir: str | Path, output_dir: str | Path, *, min_term_length: int = 4, max_term_frequency: int = 20, context_size: int = 5, limit: int | None = None, paper_recipe: str | None = None) -> dict:
    import pyarrow.parquet as pq

    if paper_recipe not in (None, "LoRA-M", "LoRA-C"):
        raise ValueError("paper_recipe must be LoRA-M or LoRA-C")
    paths = sorted(Path(parquet_dir).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no parquet shards in {parquet_dir}")
    texts = []
    for path in paths:
        texts.extend(pq.read_table(path, columns=["text"]).column("text").to_pylist())
        if not paper_recipe and limit and len(texts) >= limit:
            break
    counts = Counter(token for text in texts for token in _tokens(text))
    vocabulary = sorted(t for t, c in counts.items() if len(t) >= min_term_length and c <= max_term_frequency and t not in STOPWORDS)
    if len(vocabulary) < 5:
        raise RuntimeError("rare-term vocabulary too small")
    rare_terms = set(vocabulary)
    by_key: dict[str, list[str]] = defaultdict(list)
    if paper_recipe != "LoRA-C":
        for term in vocabulary:
            for key in _phonetic_keys(term, split_tokens=paper_recipe == "LoRA-M"):
                by_key[key].append(term)
    confusable: dict[str, set[str]] = defaultdict(set)
    for members in by_key.values():
        if len(members) >= 2:
            for term in members:
                confusable[term].update(m for m in members if m != term)
    confusables = {t: sorted(v) for t, v in confusable.items()}

    output_dir = Path(output_dir)
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "train.jsonl"
    assigned_counts, effective_counts = Counter(), Counter()
    written = 0
    with manifest.open("w", encoding="utf-8") as handle:
        for path in paths:
            table = pq.read_table(path, columns=["audio", "text", "speaker_id", "chapter_id", "id"])
            for row in table.to_pylist():
                if limit and written >= limit:
                    break
                if paper_recipe and _stable_int(20260814, row["speaker_id"]) % 20 == 0:
                    continue  # Held-out development speakers for both Table II recipes.
                example_id = f"ls360_{row['id']}"
                if paper_recipe == "LoRA-C":
                    assigned = "correct"
                else:
                    bucket = _stable_int("ls360-condition-v1", example_id) % 100
                    assigned = next(condition for upper, condition in CONDITIONS if bucket < upper)
                list_size = context_size
                if paper_recipe:
                    list_size = 20 + _stable_int("ls360-context-size-v1", example_id) % 61
                effective, names, gold = _context(example_id, row["text"], assigned, vocabulary, rare_terms, confusables, list_size)
                audio_bytes = (row.get("audio") or {}).get("bytes")
                if not audio_bytes:
                    raise RuntimeError(f"missing embedded audio: {row['id']}")
                audio_path = audio_dir / str(row["speaker_id"]) / str(row["chapter_id"]) / f"{row['id']}.flac"
                audio_path.parent.mkdir(parents=True, exist_ok=True)
                if not audio_path.exists() or audio_path.stat().st_size != len(audio_bytes):
                    audio_path.write_bytes(audio_bytes)
                handle.write(json.dumps({
                    "example_id": example_id,
                    "speaker_id": row["speaker_id"],
                    "chapter_id": row["chapter_id"],
                    "condition": effective,
                    "assigned_condition": assigned,
                    "audio_path": str(audio_path),
                    "prompt": kimi_prompt(names),
                    "context_names": names,
                    "gold_terms": gold,
                    "training_target": " ".join(row["text"].lower().split()),
                }, ensure_ascii=False) + "\n")
                assigned_counts[assigned] += 1
                effective_counts[effective] += 1
                written += 1
            if limit and written >= limit:
                break
    summary = {"rows": written, "rare_vocabulary": len(vocabulary), "assigned_conditions": dict(assigned_counts), "effective_conditions": dict(effective_counts), "context_size": context_size, "phonetic_groups": sum(len(m) >= 2 for m in by_key.values())}
    if paper_recipe:
        summary.update(paper_recipe=paper_recipe, context_size=[20, 80])
    write_json(output_dir / "summary.json", summary)
    return summary
