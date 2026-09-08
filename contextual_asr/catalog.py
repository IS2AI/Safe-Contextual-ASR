"""Build a catalog from a list of names: render each name with TTS, extract frozen-encoder
features, encode with the entry head, and store one vector per entity.

Input: a JSONL with ``entity_id`` and ``name`` per line (optionally ``tts_text``). Output
directory:

* ``audio/<entity_id>.wav``   16 kHz mono renderings (Kokoro, one voice);
* ``renders.jsonl``           manifest of renderings (input row plus ``audio_path``);
* ``features/``               packed feature store of the renderings (max 128 tokens each);
* ``vectors.npy``, ``entries.jsonl``, ``summary.json``   the searchable catalog.

The normalised ``term`` of every entry is what external lists are bridged on (see
``contextual_asr.score.normalize_librispeech``). The paper's LibriSpeech catalog is the 209,361
words of the union of the official candidate pools rendered with the Kokoro ``af_heart`` voice.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .features import FeatureStore, extract_features
from .io import read_jsonl, write_json, write_jsonl
from .retriever import RetrieverHeads, aggregate_by_entity, encode
from .score import normalize_librispeech
from .search import Catalog

TTS_RATE = 24_000
TARGET_RATE = 16_000


def render_names(
    names: str | Path,
    output_dir: str | Path,
    *,
    voice: str = "af_heart",
    device: str = "cuda:0",
    log_every: int = 500,
) -> Path:
    """Render every name to ``output_dir/audio`` with Kokoro; resumable. Returns the manifest path."""
    import soundfile as sf
    from kokoro import KPipeline
    from torchaudio.transforms import Resample

    rows = read_jsonl(names)
    output_dir = Path(output_dir)
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "renders.jsonl"
    done = {row["entity_id"] for row in read_jsonl(manifest)} if manifest.exists() else set()
    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device=device)
    resampler = Resample(TTS_RATE, TARGET_RATE)
    written = failed = 0
    with manifest.open("a" if manifest.exists() else "w", encoding="utf-8") as handle:
        for index, row in enumerate(rows, 1):
            entity_id = str(row["entity_id"])
            if entity_id in done:
                continue
            path = audio_dir / f"{entity_id}.wav"
            try:
                if not path.exists():
                    chunks = [torch.as_tensor(np.asarray(audio), dtype=torch.float32).flatten() for _, _, audio in pipeline(row.get("tts_text") or row["name"], voice=voice, speed=1.0)]
                    if not chunks:
                        raise RuntimeError("no audio returned")
                    sf.write(str(path), resampler(torch.cat(chunks)).numpy(), TARGET_RATE)
                handle.write(json.dumps({**row, "entity_id": entity_id, "audio_path": str(path), "voice": voice}, ensure_ascii=False) + "\n")
                handle.flush()
                written += 1
            except Exception as error:  # one bad name must not stop a long render
                failed += 1
                (output_dir / "render_errors.jsonl").open("a", encoding="utf-8").write(json.dumps({"entity_id": entity_id, "name": row.get("name"), "error": repr(error)}) + "\n")
            if index % log_every == 0:
                print(f"rendered {index}/{len(rows)} (written {written}, failed {failed})", flush=True)
    print(f"render done: written {written}, failed {failed}, previously done {len(done)}", flush=True)
    return manifest


def build_catalog(
    renders_manifest: str | Path,
    output_dir: str | Path,
    checkpoint: str | Path,
    qwen_audio_path: str | Path,
    *,
    device: str = "cuda:0",
    max_tokens: int = 128,
    encode_batch_size: int = 256,
    reuse_features: bool = True,
) -> Catalog:
    """Features + entry-head vectors for every rendering; one averaged vector per entity."""
    output_dir = Path(output_dir)
    feature_dir = output_dir / "features"
    if not (reuse_features and (feature_dir / "summary.json").exists()):
        extract_features(renders_manifest, feature_dir, qwen_audio_path, device=device, max_tokens=max_tokens, temporal_stride=1)
    store = FeatureStore(feature_dir)
    heads = RetrieverHeads.from_checkpoint(checkpoint, map_location=device)
    heads.to(torch.device(device))
    started = time.perf_counter()
    vectors = encode(heads.entry, store, list(range(len(store))), torch.device(device), encode_batch_size, progress=True)
    entity_ids = [str(row["entity_id"]) for row in store.metadata]
    vectors, ids = aggregate_by_entity(vectors, entity_ids)
    name_of = {}
    for row in store.metadata:
        name_of.setdefault(str(row["entity_id"]), str(row.get("name") or row.get("canonical_name") or ""))
    catalog = Catalog(vectors=vectors.astype(np.float16), entity_ids=ids, terms=[normalize_librispeech(name_of[i]) for i in ids], names=[name_of[i] for i in ids])
    catalog.save(output_dir, {"checkpoint": str(checkpoint), "encode_seconds": time.perf_counter() - started, "renderings": len(store), "voice": store.metadata[0].get("voice")})
    return catalog


def catalog_from_vectors(vectors: str | Path, entity_ids: list[str], names: list[str], output_dir: str | Path, dtype=np.float16) -> Catalog:
    """Package pre-computed entry vectors (for example the released LibriSpeech vectors)."""
    array = np.load(vectors, mmap_mode="r")
    if len(array) != len(entity_ids):
        raise ValueError("vector count does not match the id list")
    catalog = Catalog(vectors=np.asarray(array).astype(dtype), entity_ids=list(entity_ids), terms=[normalize_librispeech(n) for n in names], names=list(names))
    catalog.save(output_dir, {"source": str(vectors)})
    return catalog
