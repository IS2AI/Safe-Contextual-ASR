"""Scoring with the official tools, never re-implemented.

* LibriSpeech biasing: the is21 scorer ``score.py`` from facebookresearch/fbai-speech
  (WER, U-WER, B-WER), run as a subprocess on a hypotheses TSV.
* ContextASR-Bench: the benchmark's own ``prepare_asr_result_for_metrics.py`` and
  ``calculate_metrics.py``.

Also the LibriSpeech text normalisation applied to hypotheses before scoring, and a periodic
repetition guard applied to raw decoder output (outcome-blind: it never looks at a reference).
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?|\d+", re.UNICODE)


def normalize_librispeech(text: str) -> str:
    """Lowercase, split hyphens/underscores, keep word tokens; matches the paper's scoring path."""
    text = (text or "").replace("-", " ").replace("_", " ").casefold().replace("’", "'")
    return " ".join(WORD_RE.findall(text))


# --------------------------------------------------------------------------- repetition guard
@dataclass(frozen=True)
class RepetitionGuard:
    text: str
    fired: bool
    removed_tokens: int
    ngram: int | None


def guard_repetition_loop(text: str, *, min_repeated_tokens: int = 12, min_occurrences: int = 4, max_ngram: int = 8) -> RepetitionGuard:
    """Truncate a periodic decode loop: at least four consecutive copies of an n-gram spanning at
    least twelve tokens; the first three copies are kept."""
    raw = (text or "").split()
    normalized = ["".join(WORD_RE.findall(token.replace("’", "'"))).casefold() or token.casefold() for token in raw]
    for end in range(1, len(normalized) + 1):
        for size in range(1, min(max_ngram, end // min_occurrences) + 1):
            occurrences = max(min_occurrences, (min_repeated_tokens + size - 1) // size)
            span = size * occurrences
            if end < span:
                continue
            unit = normalized[end - size:end]
            if all(normalized[end - size * (r + 1):end - size * r] == unit for r in range(1, occurrences)):
                cut = end - size * (occurrences - 3)
                return RepetitionGuard(" ".join(raw[:cut]), True, len(raw) - cut, size)
    return RepetitionGuard(text, False, 0, None)


# --------------------------------------------------------------------------- is21 scorer
def unspoken_list_word_count(reference: str, hypothesis: str, names: list[str]) -> int:
    """Count excess occurrences of prompted words in a normalized LibriSpeech hypothesis."""
    spoken = Counter(reference.split())
    written = Counter(hypothesis.split())
    return sum(max(0, written[word] - spoken[word]) for word in {name.casefold() for name in names})


_SCORE_LINE = re.compile(r"^(WER|U-WER|B-WER): error_rate=([^,]+), ref_words=(\d+), subs=(\d+), ins=(\d+), dels=(\d+)$")


def parse_is21_output(text: str) -> dict:
    metrics = {}
    for line in text.splitlines():
        match = _SCORE_LINE.match(line.strip())
        if match:
            metrics[match.group(1)] = {
                "error_rate_percent": float(match.group(2)),
                "reference_words": int(match.group(3)),
                "substitutions": int(match.group(4)),
                "insertions": int(match.group(5)),
                "deletions": int(match.group(6)),
            }
    if set(metrics) != {"WER", "U-WER", "B-WER"}:
        raise ValueError(f"could not parse the official scorer output:\n{text}")
    return metrics


def score_is21(scorer: str | Path, reference_tsv: str | Path, hypotheses: dict[str, str], output_dir: str | Path, lenient: bool = False) -> dict:
    """Run the official is21 scorer. ``hypotheses`` maps utterance id to a normalised hypothesis."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hyp_path = output_dir / "hypotheses.tsv"
    with hyp_path.open("w", encoding="utf-8") as handle:
        for utterance_id, hypothesis in hypotheses.items():
            handle.write(f"{utterance_id}\t{hypothesis}\n")
    command = [sys.executable, str(scorer), "--refs", str(reference_tsv), "--hyps", str(hyp_path)]
    if lenient:
        command.append("--lenient")
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    text = (completed.stdout + "\n" + completed.stderr).strip()
    (output_dir / "official_score.txt").write_text(text + "\n", encoding="utf-8")
    return parse_is21_output(text)


# --------------------------------------------------------------------------- ContextASR scorer
def score_contextasr(evaluation_code: str | Path, merged_jsonl: str | Path, output_dir: str | Path) -> dict:
    """Run the benchmark's two scoring scripts and aggregate exactly like its viewer (micro I/D/S over T)."""
    import json
    from collections import defaultdict

    evaluation_code = Path(evaluation_code)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared = output_dir / "prepared.jsonl"
    scored = output_dir / "scored.jsonl"
    for script, source, target in (
        ("prepare_asr_result_for_metrics.py", Path(merged_jsonl), prepared),
        ("calculate_metrics.py", prepared, scored),
    ):
        subprocess.run([sys.executable, script, str(source.resolve()), str(target.resolve())], cwd=evaluation_code, check=True)
    totals: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    with scored.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            for label, info in row["asr_info"].items():
                for metric in ("wer_info", "ne_wer_info"):
                    for key in ("I", "D", "S", "T"):
                        totals[label][f"{metric}.{key}"] += info[metric][key]
                totals[label]["ne_fnr.H"] += info["ne_fnr_info"]["H"]
                totals[label]["ne_fnr.T"] += info["ne_fnr_info"]["T"]
    table = {}
    for label, agg in sorted(totals.items()):
        table[label] = {
            "WER": 100 * (agg["wer_info.I"] + agg["wer_info.D"] + agg["wer_info.S"]) / agg["wer_info.T"],
            "NE-WER": 100 * (agg["ne_wer_info.I"] + agg["ne_wer_info.D"] + agg["ne_wer_info.S"]) / agg["ne_wer_info.T"],
            "NE-FNR": 100 * (1 - agg["ne_fnr.H"] / agg["ne_fnr.T"]),
        }
    (output_dir / "table.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    return table
