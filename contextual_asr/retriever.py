"""Retriever heads on top of a frozen speech encoder.

Two attention-pooling heads share the same frozen encoder features (the projected audio tokens
of Qwen-Audio, 4096-dimensional):

* ``query`` pools an utterance into ``M`` query vectors (``M = 32`` in the paper);
* ``entry`` pools one rendered catalog name into a single vector.

All outputs are unit-normalised, so an inner product is a cosine similarity. The score of an
utterance ``x`` against an entry ``e`` is the maximum over query slots,
``s(x, e) = max_j <q_j(x), v_e>`` (one-sided late interaction).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentivePooling(nn.Module):
    """LayerNorm, ``slots`` learned attention weightings over frames, MLP projection, L2 norm."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int, dropout: float, slots: int = 1) -> None:
        super().__init__()
        if slots < 1:
            raise ValueError("slots must be positive")
        self.slots = slots
        self.input_norm = nn.LayerNorm(input_dim)
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, slots, bias=False),
        )
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, sequences: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if not torch.is_autocast_enabled() and sequences.dtype != self.input_norm.weight.dtype:
            sequences = sequences.to(self.input_norm.weight.dtype)  # float16 stores on CPU
        sequences = self.input_norm(sequences)
        positions = torch.arange(sequences.shape[1], device=sequences.device)[None, :]
        mask = positions < lengths[:, None]
        scores = self.attention(sequences).transpose(1, 2).masked_fill(~mask[:, None, :], -1e4)
        weights = torch.softmax(scores.float(), dim=-1).to(sequences.dtype)
        pooled = weights @ sequences
        projected = F.normalize(self.projection(pooled).float(), dim=-1)
        return projected[:, 0] if self.slots == 1 else projected


class RetrieverHeads(nn.Module):
    """The two heads plus a learned inverse temperature used only during training."""

    def __init__(
        self,
        input_dim: int = 4096,
        output_dim: int = 1024,
        hidden_dim: int = 1024,
        dropout: float = 0.1,
        query_slots: int = 32,
        initial_temperature: float = 0.07,
    ) -> None:
        super().__init__()
        if initial_temperature <= 0:
            raise ValueError("initial_temperature must be positive")
        self.query = AttentivePooling(input_dim, output_dim, hidden_dim, dropout, slots=query_slots)
        self.entry = AttentivePooling(input_dim, output_dim, hidden_dim, dropout)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / initial_temperature)))
        self.config = {
            "input_dim": input_dim,
            "output_dim": output_dim,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "query_slots": query_slots,
            "initial_temperature": initial_temperature,
        }

    def temperature_scale(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=100.0)

    # The paper's checkpoints were saved with the module names ``speech`` (query head) and
    # ``bias`` (entry head); accept both spellings.
    _LEGACY = {"speech.": "query.", "bias.": "entry."}

    @classmethod
    def from_checkpoint(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "RetrieverHeads":
        payload = torch.load(path, map_location=map_location, weights_only=False)
        state = payload.get("model_state_dict", payload.get("state_dict", payload))
        config = payload.get("config") or {}
        args = payload.get("args") or {}
        input_dim = int(config.get("input_dim") or state["query.input_norm.weight" if "query.input_norm.weight" in state else "speech.input_norm.weight"].shape[0])
        model = cls(
            input_dim=input_dim,
            output_dim=int(config.get("output_dim") or args.get("output_dim", 1024)),
            hidden_dim=int(config.get("hidden_dim") or args.get("hidden_dim", 1024)),
            dropout=float(config.get("dropout") if "dropout" in config else args.get("dropout", 0.1)),
            query_slots=int(config.get("query_slots") or args.get("query_slots", 32)),
            initial_temperature=float(config.get("initial_temperature") or args.get("initial_temperature", 0.07)),
        )
        renamed = {}
        for key, value in state.items():
            for old, new in cls._LEGACY.items():
                if key.startswith(old):
                    key = new + key[len(old):]
                    break
            renamed[key] = value
        model.load_state_dict(renamed)
        model.eval()
        model.checkpoint_meta = {"epoch": payload.get("epoch"), "score": payload.get("score")}
        return model

    def save_checkpoint(self, path: str | Path, **extra) -> None:
        payload = {"model_state_dict": self.state_dict(), "config": self.config, **extra}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)


@torch.no_grad()
def encode(
    head: AttentivePooling,
    store,
    rows: list[int],
    device: torch.device,
    batch_size: int = 256,
    progress: bool = False,
) -> np.ndarray:
    """Encode feature-store rows with one head; returns float32 ``[rows, (slots,) dim]``."""
    head.eval()
    output = []
    use_autocast = device.type == "cuda"
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start:start + batch_size]
        sequences, lengths = store.batch(batch_rows, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_autocast):
            output.append(head(sequences, lengths).cpu().numpy())
        if progress and (start // batch_size) % 50 == 0:
            print(f"encoded {min(start + batch_size, len(rows))}/{len(rows)}", flush=True)
    return np.concatenate(output).astype(np.float32)


def aggregate_by_entity(vectors: np.ndarray, entity_ids: list[str]) -> tuple[np.ndarray, list[str]]:
    """Average the vectors of all renderings of the same entity and re-normalise."""
    grouped: dict[str, list[np.ndarray]] = {}
    order: list[str] = []
    for vector, entity_id in zip(vectors, entity_ids):
        if entity_id not in grouped:
            grouped[entity_id] = []
            order.append(entity_id)
        grouped[entity_id].append(vector)
    ids = sorted(order)
    out = np.empty((len(ids), vectors.shape[-1]), dtype=np.float32)
    for index, entity_id in enumerate(ids):
        mean = np.mean(grouped[entity_id], axis=0)
        out[index] = mean / max(np.linalg.norm(mean), 1e-12)
    return out, ids
