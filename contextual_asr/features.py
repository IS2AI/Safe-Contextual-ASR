"""Frozen-encoder features: extraction with the Qwen-Audio audio tower, and a packed store.

A feature store is a directory with:

* ``sequence_features.bin``  float16 ``[total_tokens, dim]`` packed row-major;
* ``sequence_offsets.npy``   int64 ``[n + 1]`` token offsets;
* ``sequence_lengths.npy``   int32 ``[n]`` tokens per example;
* ``metadata.jsonl``         one JSON object per example (the input manifest row plus
  ``feature_row`` and ``sequence_length``);
* ``summary.json``           dims, stride, dtype, model.

Extraction needs a GPU and the public ``Qwen/Qwen-Audio`` checkpoint (its ``audio.py`` and the
``transformer.audio.*`` weights only). Features are the 4096-dimensional projected audio tokens
that enter the Qwen language model, without the learned BOS/EOS markers, at frame stride 1.
"""

from __future__ import annotations

import importlib.util
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType

import numpy as np
import soundfile as sf
import torch

from .io import read_jsonl, resolve, write_json

_AUDIO_THREAD_LOCAL = threading.local()


# --------------------------------------------------------------------------- audio helpers
def load_audio(path: str | Path, target_rate: int = 16000) -> np.ndarray:
    """Mono float32 waveform at ``target_rate`` (cached sinc resampler per thread)."""
    audio, sample_rate = sf.read(str(path), dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sample_rate == target_rate:
        return audio
    from torchaudio.transforms import Resample

    cache = getattr(_AUDIO_THREAD_LOCAL, "resamplers", None)
    if cache is None:
        cache = {}
        _AUDIO_THREAD_LOCAL.resamplers = cache
    key = (sample_rate, target_rate)
    if key not in cache:
        cache[key] = Resample(sample_rate, target_rate)
    return cache[key](torch.from_numpy(audio)).numpy()


def audio_path_of(row: dict, root: Path | None = None, key: str | None = None) -> Path:
    for candidate in ([key] if key else ["audio_path", "audio", "path"]):
        if candidate and row.get(candidate):
            return resolve(row[candidate], root)
    raise KeyError(f"no audio path in row {row.get('example_id')!r}")


# --------------------------------------------------------------------------- packed store
class FeatureStore:
    """Memory-mapped packed feature store (see module docstring)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.summary = json.loads((self.root / "summary.json").read_text(encoding="utf-8"))
        packed = self.root / "sequence_features.bin"
        if packed.exists():
            self.sequences = np.memmap(
                packed,
                mode="r",
                dtype=np.dtype(self.summary.get("feature_dtype", "float16")),
                shape=(int(self.summary["packed_tokens"]), int(self.summary["output_dim"])),
            )
            self.offsets = np.load(self.root / "sequence_offsets.npy", mmap_mode="r")
            self.packed = True
        else:  # padded legacy layout
            self.sequences = np.load(self.root / "sequence_features.npy", mmap_mode="r")
            self.offsets = None
            self.packed = False
        self.lengths = np.load(self.root / "sequence_lengths.npy", mmap_mode="r")
        self.metadata = read_jsonl(self.root / "metadata.jsonl")
        n = len(self.lengths) if self.packed else len(self.sequences)
        if len(self.metadata) != n or len(self.lengths) != n:
            raise ValueError(f"feature store length mismatch at {self.root}")
        self.dim = int(self.sequences.shape[-1])

    def __len__(self) -> int:
        return len(self.metadata)

    def batch(self, rows: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = np.array(self.lengths[rows], copy=True)
        width = int(lengths.max())
        if self.packed:
            values = np.zeros((len(rows), width, self.dim), dtype=self.sequences.dtype)
            for out_row, source_row in enumerate(rows):
                start = int(self.offsets[source_row])
                length = int(lengths[out_row])
                values[out_row, :length] = self.sequences[start:start + length]
        else:
            values = np.array(self.sequences[np.asarray(rows), :width], copy=True)
        return torch.as_tensor(values, device=device), torch.as_tensor(lengths, device=device).long()


class MultiStore:
    """Several stores exposed as one (for sharded extraction)."""

    def __init__(self, roots: list[str | Path]) -> None:
        self.stores = [FeatureStore(root) for root in roots]
        dims = {store.dim for store in self.stores}
        if len(dims) != 1:
            raise ValueError(f"feature dimensions differ across stores: {sorted(dims)}")
        self.dim = dims.pop()
        self.boundaries = np.cumsum([0, *(len(store) for store in self.stores)], dtype=np.int64)
        self.metadata = [row for store in self.stores for row in store.metadata]
        self.lengths = np.concatenate([np.asarray(store.lengths, dtype=np.int32) for store in self.stores])

    def __len__(self) -> int:
        return len(self.metadata)

    def batch(self, rows: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        width = int(max(self.lengths[rows]))
        output = None
        out_lengths = torch.empty(len(rows), dtype=torch.long, device=device)
        by_store: dict[int, tuple[list[int], list[int]]] = {}
        for position, row in enumerate(rows):
            store_index = int(np.searchsorted(self.boundaries, row, side="right") - 1)
            positions, local = by_store.setdefault(store_index, ([], []))
            positions.append(position)
            local.append(row - int(self.boundaries[store_index]))
        for store_index, (positions, local) in by_store.items():
            values, lengths = self.stores[store_index].batch(local, device)
            if output is None:
                output = torch.zeros((len(rows), width, self.dim), dtype=values.dtype, device=device)
            output[positions, : values.shape[1]] = values
            out_lengths[positions] = lengths
        assert output is not None
        return output, out_lengths


def open_store(roots: list[str | Path] | str | Path):
    if isinstance(roots, (str, Path)):
        return FeatureStore(roots)
    return FeatureStore(roots[0]) if len(roots) == 1 else MultiStore(list(roots))


# --------------------------------------------------------------------------- Qwen-Audio tower
def _load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _prefixed_state(model_path: Path, prefix: str) -> tuple[dict[str, torch.Tensor], list[str]]:
    from safetensors import safe_open

    index_path = model_path / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        single = model_path / "model.safetensors"
        with safe_open(single, framework="pt", device="cpu") as handle:
            weight_map = {key: single.name for key in handle.keys()}
    matching = {key: shard for key, shard in weight_map.items() if key.startswith(prefix)}
    if not matching:
        raise KeyError(f"no weights start with {prefix!r} in {model_path}")
    state: dict[str, torch.Tensor] = {}
    shards = sorted(set(matching.values()))
    for shard in shards:
        with safe_open(model_path / shard, framework="pt", device="cpu") as handle:
            for key, mapped in matching.items():
                if mapped == shard:
                    state[key[len(prefix):]] = handle.get_tensor(key)
    return state, shards


def load_qwen_audio_module(model_path: str | Path) -> ModuleType:
    """The ``audio.py`` shipped with the Qwen-Audio checkpoint (mel front end and encoder)."""
    return _load_module(Path(model_path) / "audio.py", "qwen_audio_tower")


def prepare_qwen_audio(path: str | Path, audio_module: ModuleType) -> tuple[torch.Tensor, int, int, int]:
    """Mel spectrogram plus the frame and token counts the Qwen-Audio encoder expects."""
    waveform = load_audio(path, target_rate=audio_module.SAMPLE_RATE)
    valid = min(len(waveform), audio_module.N_SAMPLES)
    mel_frames = valid // audio_module.HOP_LENGTH
    padded = audio_module.pad_or_trim(waveform.flatten())
    mel = audio_module.log_mel_spectrogram(padded)
    after_cnn = audio_module.get_T_after_cnn(mel_frames)
    tokens = (after_cnn - 2) // 2 + 1
    return mel, after_cnn, tokens, len(waveform)


class QwenAudioTower:
    """The frozen audio encoder of ``Qwen/Qwen-Audio`` (base, not Chat)."""

    def __init__(self, model_path: str | Path, device: str | torch.device = "cuda:0") -> None:
        self.model_path = Path(model_path)
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise RuntimeError("Qwen-Audio feature extraction needs a CUDA device")
        config = json.loads((self.model_path / "config.json").read_text(encoding="utf-8"))
        self.audio = load_qwen_audio_module(self.model_path)
        self.encoder = self.audio.AudioEncoder(**config["audio"])
        state = None
        for prefix in ("transformer.audio.", "model.transformer.audio."):
            try:
                state, self.shards = _prefixed_state(self.model_path, prefix)
                break
            except KeyError:
                continue
        if state is None:
            raise KeyError("checkpoint has no transformer.audio weights")
        missing, unexpected = self.encoder.load_state_dict(state, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"audio encoder mismatch: missing={missing[:3]} unexpected={unexpected[:3]}")
        self.encoder = self.encoder.to(device=self.device, dtype=torch.bfloat16).eval()
        self.output_dim = int(self.encoder.output_dim)

    def prepare(self, path: Path) -> tuple[torch.Tensor, int, int, int]:
        return prepare_qwen_audio(path, self.audio)

    @torch.inference_mode()
    def encode_batch(self, prepared: list[tuple[torch.Tensor, int, int, int]]) -> list[torch.Tensor]:
        mels, after_cnn, tokens, _ = zip(*prepared)
        inputs = torch.stack(mels).to(device=self.device, dtype=torch.bfloat16)
        lengths = torch.tensor(list(zip(after_cnn, tokens)), device=self.device, dtype=torch.int32)
        spans = [count + 2 for count in tokens]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return self.encoder.encode(inputs, lengths, spans)


def extract_features(
    manifest: str | Path,
    output: str | Path,
    model_path: str | Path,
    *,
    device: str = "cuda:0",
    max_tokens: int = 768,
    temporal_stride: int = 1,
    batch_size: int = 8,
    audio_workers: int = 4,
    audio_key: str | None = None,
    root: Path | None = None,
    start: int = 0,
    limit: int | None = None,
    log_every: int = 25,
) -> dict:
    """Extract packed Qwen-Audio tower features for every row of a manifest.

    The paper uses ``max_tokens=768`` for utterances and ``128`` for catalog renderings, both at
    stride 1. Returns the summary that is also written to ``output/summary.json``.
    """
    rows = read_jsonl(manifest)
    stop = len(rows) if limit is None else min(len(rows), start + limit)
    rows = rows[start:stop]
    if not rows:
        raise ValueError("selected manifest slice is empty")
    paths = [audio_path_of(row, root, audio_key) for row in rows]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} audio files are missing; first: {missing[0]}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tower = QwenAudioTower(model_path, device)

    offsets = [0]
    lengths: list[int] = []
    truncated = 0
    audio_seconds = 0.0
    started = time.perf_counter()
    pool = ThreadPoolExecutor(max_workers=audio_workers)
    with (output / "sequence_features.bin").open("wb") as features, (output / "metadata.jsonl").open(
        "w", encoding="utf-8"
    ) as metadata:
        for batch_start in range(0, len(rows), batch_size):
            batch_rows = rows[batch_start:batch_start + batch_size]
            prepared = list(pool.map(tower.prepare, paths[batch_start:batch_start + batch_size]))
            encoded = tower.encode_batch(prepared)
            for offset, (row, sequence, item) in enumerate(zip(batch_rows, encoded, prepared)):
                sequence = sequence[1:-1:temporal_stride]  # drop learned BOS/EOS markers
                native = len(sequence)
                kept = min(native, max_tokens)
                truncated += int(native > kept)
                features.write(sequence[:kept].to(torch.float16).cpu().numpy().tobytes(order="C"))
                lengths.append(kept)
                offsets.append(offsets[-1] + kept)
                seconds = item[3] / tower.audio.SAMPLE_RATE
                audio_seconds += seconds
                metadata.write(
                    json.dumps(
                        {
                            **row,
                            "feature_row": batch_start + offset,
                            "sequence_length": kept,
                            "native_sequence_length": native,
                            "audio_seconds": seconds,
                            "sequence_truncated": native > kept,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            if batch_start == 0 or (batch_start // batch_size) % log_every == 0:
                print(f"features {min(batch_start + batch_size, len(rows))}/{len(rows)}", flush=True)
    pool.shutdown()
    np.save(output / "sequence_lengths.npy", np.asarray(lengths, dtype=np.int32))
    np.save(output / "sequence_offsets.npy", np.asarray(offsets, dtype=np.int64))
    summary = {
        "model": str(model_path),
        "model_family": "Qwen/Qwen-Audio (base) audio tower",
        "space": "projected audio tokens entering the language model",
        "examples": len(rows),
        "output_dim": tower.output_dim,
        "feature_dtype": "float16",
        "packed_tokens": offsets[-1],
        "packed_layout": True,
        "temporal_stride": temporal_stride,
        "max_tokens": max_tokens,
        "sequence_truncated_examples": truncated,
        "mean_sequence_length": float(np.mean(lengths)),
        "total_audio_hours": audio_seconds / 3600,
        "extraction_seconds": time.perf_counter() - started,
    }
    write_json(output / "summary.json", summary)
    return summary
