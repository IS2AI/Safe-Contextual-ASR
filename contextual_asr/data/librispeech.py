"""LibriSpeech biasing protocol (Le et al., Interspeech 2021): manifests from the official lists.

Inputs:

* the LibriSpeech test sets (``test-clean``, ``test-other``) from OpenSLR 12, as FLAC;
* the official biasing lists from https://github.com/facebookresearch/fbai-speech
  (``is21_deep_bias/ref/<split>.biasing_<N>.tsv``: utterance id, reference, rare words, bias list).

Outputs (in ``output``):

* ``<split>_n<N>.jsonl``   one row per utterance: ``example_id``, ``split``, ``audio_path``,
  ``reference_text``, ``rare_words`` (gold), ``pool`` (the N candidate words);
* ``names.jsonl``          every distinct candidate word of every list with a stable ``entity_id``
  (this is the 209,361-word catalog of the paper);
* ``wrong_<split>_n<N>.jsonl`` the wrong-list protocol: each utterance receives another
  utterance's retrieved top-k, chosen so that none of its own rare words are in it (built from a
  retrieval output by :func:`wrong_lists`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..io import read_jsonl, write_json, write_jsonl
from ..score import normalize_librispeech

SIZES = (100, 500, 1000, 2000)
SPLITS = ("test-clean", "test-other")


def entity_id_of(word: str) -> str:
    """Stable id from the normalised spelling (the scheme of the released catalog)."""
    normalized = normalize_librispeech(word)
    return "rare_" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def read_reference(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            columns = line.rstrip("\n").split("\t")
            if len(columns) != 4:
                raise ValueError(f"{path}:{number}: expected 4 columns, found {len(columns)}")
            utterance_id, text, rare_json, bias_json = columns
            rows.append({
                "utterance_id": utterance_id,
                "reference_text": text,
                "rare_words": list(dict.fromkeys(json.loads(rare_json))),
                "bias_words": list(dict.fromkeys(json.loads(bias_json))),
            })
    return rows


def audio_path_for(audio_root: Path, split: str, utterance_id: str) -> Path:
    speaker, chapter, _ = utterance_id.split("-", 2)
    return audio_root / split / speaker / chapter / f"{utterance_id}.flac"


def prepare_librispeech(lists_dir: str | Path, audio_root: str | Path, output: str | Path) -> dict:
    """Build the manifests and the catalog name list. Checks that every audio file exists."""
    lists_dir, audio_root, output = Path(lists_dir), Path(audio_root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = {"lists": str(lists_dir), "splits": {}}
    words: set[str] = set()
    for split in SPLITS:
        by_size = {size: read_reference(lists_dir / "ref" / f"{split}.biasing_{size}.tsv") for size in SIZES}
        base = [(r["utterance_id"], r["reference_text"], r["rare_words"]) for r in by_size[SIZES[0]]]
        for size, rows in by_size.items():
            contract = [(r["utterance_id"], r["reference_text"], r["rare_words"]) for r in rows]
            if contract != base:
                raise ValueError(f"reference contract differs across N for {split} at N={size}")
            manifest = []
            for row in rows:
                if not set(row["rare_words"]) <= set(row["bias_words"]):
                    raise ValueError(f"{split}/{row['utterance_id']}: rare words absent from the bias list")
                words.update(row["bias_words"])
                path = audio_path_for(audio_root, split, row["utterance_id"])
                if not path.exists():
                    raise FileNotFoundError(path)
                manifest.append({
                    "example_id": row["utterance_id"],
                    "split": split,
                    "audio_path": str(path),
                    "reference_text": row["reference_text"],
                    "rare_words": row["rare_words"],
                    "pool": row["bias_words"],
                })
            write_jsonl(output / f"{split}_n{size}.jsonl", manifest)
        rows = by_size[SIZES[0]]
        summary["splits"][split] = {
            "utterances": len(rows),
            "utterances_with_rare_words": sum(bool(r["rare_words"]) for r in rows),
            "rare_word_mentions": sum(len(r["rare_words"]) for r in rows),
            "pool_sizes": {str(size): sum(len(r["bias_words"]) for r in by_size[size]) / len(rows) for size in SIZES},
        }
    # The catalog is the official rare-word inventory plus every list candidate, one entry per
    # normalised spelling (a handful of words differ only by a trailing apostrophe).
    inventory = lists_dir / "words" / "all_rare_words.txt"
    if inventory.exists():
        words.update(line.strip() for line in inventory.read_text(encoding="utf-8").splitlines() if line.strip())
    names, seen = [], set()
    for word in sorted(words):
        term = normalize_librispeech(word)
        if not term or term in seen:
            continue
        seen.add(term)
        names.append({"entity_id": entity_id_of(word), "name": word, "term": term})
    write_jsonl(output / "names.jsonl", names)
    summary["catalog_words"] = len(names)
    summary["distinct_surface_forms"] = len(words)
    summary["reference_tsv"] = {f"{split}_n{size}": str(lists_dir / "ref" / f"{split}.biasing_{size}.tsv") for split in SPLITS for size in SIZES}
    write_json(output / "summary.json", summary)
    return summary


# --------------------------------------------------------------------------- wrong lists
def _stable_offset(example_id: str, size: int) -> int:
    digest = hashlib.sha256((example_id + "|wrong-list-v1").encode()).digest()
    return 1 + int.from_bytes(digest[:8], "big") % max(1, size - 1)


def _donor(index: int, rows: list[dict]) -> int:
    target = rows[index]
    own = {str(word).casefold() for word in target.get("rare_words", [])}
    size = len(rows)
    first = _stable_offset(str(target["example_id"]), size)
    for attempt in range(size - 1):
        candidate = (index + first + attempt) % size
        if candidate == index:
            continue
        donor_words = {str(word).casefold() for word in rows[candidate].get("pool", [])}
        if own.isdisjoint(donor_words):
            return candidate
    raise RuntimeError(f"no safe wrong-list donor for {target['example_id']}")


def wrong_lists(manifest: str | Path, retrieval: str | Path, output: str | Path, top_k: int = 50) -> dict:
    """Give every utterance another utterance's retrieved list, with no gold overlap.

    ``retrieval`` is a retrieval output (``example_id`` + ``candidates``). The result has the same
    schema, so it can be passed to the decoder as if it were retrieval output.
    """
    rows = read_jsonl(manifest)
    predictions = {str(row["example_id"]): row for row in read_jsonl(retrieval)}
    wrong = []
    overlap = 0
    for index, row in enumerate(rows):
        donor = rows[_donor(index, rows)]
        copied = dict(predictions[str(donor["example_id"])])
        copied.update({"example_id": row["example_id"], "donor_example_id": donor["example_id"]})
        top = {str(item.get("name") or item.get("word", "")).casefold() for item in copied.get("candidates", copied.get("top_entities", []))[:top_k]}
        overlap += bool(top & {str(word).casefold() for word in row.get("rare_words", [])})
        wrong.append(copied)
    write_jsonl(output, wrong)
    return {"rows": len(wrong), "top_k": top_k, "accidental_gold_overlap_rows": overlap, "output": str(output)}
