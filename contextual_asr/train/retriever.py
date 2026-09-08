"""Train the retriever heads on frozen-encoder feature stores.

Data: a *query* store whose metadata rows carry ``benchmark_split`` (``train`` / ``val``) and
``positive_entity_ids`` (the catalog entities spoken in the utterance), and an *entry* store of
rendered catalog names whose rows carry ``entity_id``.

Objective (paper Eq. 4): all-positive softmax loss in the query-to-entry direction, 0.5 times the
entry-to-query loss, 0.01 times a slot-diversity penalty, and 2 times a distinct-slot loss for
queries with exactly two positives. Negatives are the other entries in the batch plus randomly
sampled training-catalog entries (one per query). Both directions use a learned inverse
temperature. Checkpoint selection: BiasRecall@50 on the validation split.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..features import open_store
from ..io import write_json
from ..retriever import RetrieverHeads, aggregate_by_entity, encode
from ..search import bias_recall, search_catalog


# --------------------------------------------------------------------------- losses
def _positives(value) -> set[str]:
    return {value} if isinstance(value, str) else set(value)


def all_positive_loss(logits: torch.Tensor, query_ids: list[set[str]], entry_ids: list[str]) -> torch.Tensor:
    """For every query and every positive entity: -log softmax mass on that entity's renderings."""
    denominator = torch.logsumexp(logits, dim=1)
    losses = []
    for row, positives in enumerate(query_ids):
        terms = []
        for entity_id in positives:
            mask = torch.tensor([value == entity_id for value in entry_ids], device=logits.device)
            if mask.any():
                terms.append(denominator[row] - torch.logsumexp(logits[row].masked_fill(~mask, -torch.inf), dim=0))
        if not terms:
            raise ValueError("a query has no positive among the batch entries")
        losses.append(torch.stack(terms).mean())
    return torch.stack(losses).mean()


def multi_positive_loss(logits: torch.Tensor, left: list[set[str]], right: list[set[str]]) -> torch.Tensor:
    positives = torch.tensor([[bool(a & b) for b in right] for a in left], device=logits.device, dtype=torch.bool)
    if not positives.any(dim=1).all():
        raise ValueError("an anchor has no positive")
    return -(torch.logsumexp(logits.masked_fill(~positives, -torch.inf), dim=1) - torch.logsumexp(logits, dim=1)).mean()


def slot_diversity_loss(query: torch.Tensor) -> torch.Tensor:
    if query.ndim != 3 or query.shape[1] == 1:
        return query.new_zeros(())
    similarity = query @ query.transpose(1, 2)
    identity = torch.eye(query.shape[1], device=query.device, dtype=query.dtype)[None]
    return ((similarity - identity) ** 2).mean()


def distinct_slot_loss(slot_logits: torch.Tensor, query_ids: list[set[str]], entry_ids: list[str]) -> torch.Tensor:
    """Queries with exactly two positives must cover them with two different slots."""
    rows, pairs = [], []
    for index, positives in enumerate(query_ids):
        if len(positives) == 2:
            rows.append(index)
            pairs.append(sorted(positives))
    if not rows:
        return slot_logits.new_zeros(())
    masks = torch.tensor([[[value == entity for value in entry_ids] for entity in pair] for pair in pairs], device=slot_logits.device, dtype=torch.bool)
    selected = slot_logits[rows]                                                     # [n, slots, entries]
    positive_scores = torch.logsumexp(selected[:, None].masked_fill(~masks[:, :, None, :], -torch.inf), dim=-1)  # [n, 2, slots]
    pair_scores = positive_scores[:, 0, :, None] + positive_scores[:, 1, None, :]
    pair_scores = pair_scores.masked_fill(torch.eye(pair_scores.shape[1], device=pair_scores.device, dtype=torch.bool)[None], -torch.inf)
    assignment = pair_scores.detach().flatten(1).argmax(dim=1)
    slots = torch.stack((assignment // pair_scores.shape[2], assignment % pair_scores.shape[2]), dim=1)
    assigned = selected.gather(1, slots[:, :, None].expand(-1, -1, selected.shape[2]))
    return (torch.logsumexp(assigned, dim=2) - torch.logsumexp(assigned.masked_fill(~masks, -torch.inf), dim=2)).mean()


# --------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model: RetrieverHeads, query_store, entry_store, device: torch.device, batch_size: int, search_device: torch.device, split: str = "val") -> dict:
    entry_vectors = encode(model.entry, entry_store, list(range(len(entry_store))), device, batch_size)
    catalog, catalog_ids = aggregate_by_entity(entry_vectors, [row["entity_id"] for row in entry_store.metadata])
    rows = [i for i, row in enumerate(query_store.metadata) if row.get("benchmark_split") == split]
    if not rows:
        return {}
    queries = encode(model.query, query_store, rows, device, batch_size)
    _, top_rows = search_catalog(queries, catalog, 50, search_device, batch_size=32)
    rankings = [[catalog_ids[int(r)] for r in ranked] for ranked in top_rows]
    golds = [list(_positives(query_store.metadata[i].get("positive_entity_ids") or query_store.metadata[i].get("entity_id"))) for i in rows]
    return bias_recall(rankings, golds)


# --------------------------------------------------------------------------- training
def train_retriever(
    query_features: list[str | Path],
    entry_features: list[str | Path],
    output: str | Path,
    *,
    epochs: int = 8,
    batch_size: int = 96,
    lr: float = 5e-5,
    weight_decay: float = 1e-4,
    warmup_ratio: float = 0.0,
    query_slots: int = 32,
    hidden_dim: int = 1024,
    output_dim: int = 1024,
    dropout: float = 0.1,
    initial_temperature: float = 0.07,
    symmetric_weight: float = 0.5,
    slot_diversity_weight: float = 0.01,
    distinct_slot_weight: float = 2.0,
    negative_ratio: float = 1.0,
    shuffle_mode: str = "random",
    init_checkpoint: str | Path | None = None,
    slot_expansion_noise: float = 0.01,
    seed: int = 20260701,
    device: str = "cuda:0",
    eval_batch_size: int = 128,
    selection_metric: str = "BiasRecall@50",
) -> dict:
    device_t = torch.device(device)
    if device_t.type != "cuda":
        raise RuntimeError("retriever training needs a CUDA device")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    queries = open_store(query_features)
    entries = open_store(entry_features)
    train_rows = [i for i, row in enumerate(queries.metadata) if row.get("benchmark_split") == "train" and (row.get("positive_entity_ids") or row.get("entity_id"))]
    by_entity: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(entries.metadata):
        by_entity[row["entity_id"]].append(index)
    train_entities = {e for i in train_rows for e in _positives(queries.metadata[i].get("positive_entity_ids") or queries.metadata[i]["entity_id"])}
    missing = sorted(train_entities - set(by_entity))
    if missing:
        raise ValueError(f"{len(missing)} training entities have no rendering; first: {missing[0]}")
    negative_rows = np.asarray([i for i, row in enumerate(entries.metadata) if row["entity_id"] in train_entities], dtype=np.int64)

    model = RetrieverHeads(queries.dim, output_dim, hidden_dim, dropout, query_slots, initial_temperature).to(device_t)
    if init_checkpoint:
        _load_with_slot_expansion(model, init_checkpoint, slot_expansion_noise)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(train_rows) / batch_size)
    warmup = int(round(epochs * steps_per_epoch * warmup_ratio))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 if warmup == 0 else min((step + 1) / warmup, 1.0))
    history, best_score = [], -1.0
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in locals().items() if k in {"epochs", "batch_size", "lr", "weight_decay", "warmup_ratio", "query_slots", "hidden_dim", "output_dim", "dropout", "initial_temperature", "symmetric_weight", "slot_diversity_weight", "distinct_slot_weight", "negative_ratio", "shuffle_mode", "init_checkpoint", "seed", "selection_metric"}}
    write_json(output / "training_config.json", {**config, "train_queries": len(train_rows), "train_entities": len(train_entities), "trainable_parameters": sum(p.numel() for p in model.parameters())})

    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.asarray(train_rows, dtype=np.int64)
        if shuffle_mode == "block":
            blocks = [order[s:s + batch_size] for s in range(0, len(order), batch_size)]
            order = np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
        else:
            order = rng.permutation(order)
        totals = defaultdict(float)
        steps = 0
        for start in range(0, len(order), batch_size):
            query_rows = order[start:start + batch_size].tolist()
            query_ids = [_positives(queries.metadata[i].get("positive_entity_ids") or queries.metadata[i]["entity_id"]) for i in query_rows]
            targets = [e for ids in query_ids for e in ids]
            target_rows = [int(rng.choice(by_entity[e])) for e in targets]
            excluded = set(targets)
            wanted = int(round(len(query_rows) * negative_ratio))
            negatives: list[int] = []
            if wanted:
                draw = rng.choice(negative_rows, size=min(len(negative_rows), max(64, wanted * 3)), replace=False)
                for value in draw:
                    if entries.metadata[int(value)]["entity_id"] not in excluded:
                        negatives.append(int(value))
                        if len(negatives) == wanted:
                            break
            entry_rows = target_rows + negatives
            entry_ids = [entries.metadata[i]["entity_id"] for i in entry_rows]
            q_seq, q_len = queries.batch(query_rows, device_t)
            e_seq, e_len = entries.batch(entry_rows, device_t)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                q_vec = model.query(q_seq, q_len)
                e_vec = model.entry(e_seq, e_len)
            scale = model.temperature_scale()
            slot_logits = scale * torch.einsum("qsd,bd->qsb", q_vec, e_vec)
            logits = slot_logits.amax(dim=1)
            loss_q = all_positive_loss(logits, query_ids, entry_ids)
            reverse = scale * torch.einsum("qsd,bd->qsb", q_vec, e_vec[: len(target_rows)]).amax(dim=1).T
            loss_r = multi_positive_loss(reverse, [{e} for e in targets], query_ids)
            loss_div = slot_diversity_loss(q_vec)
            loss_dist = distinct_slot_loss(slot_logits, query_ids, entry_ids) if distinct_slot_weight else logits.new_zeros(())
            loss = loss_q + symmetric_weight * loss_r + slot_diversity_weight * loss_div + distinct_slot_weight * loss_dist
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                model.logit_scale.clamp_(max=math.log(100.0))
            for key, value in (("loss", loss), ("query", loss_q), ("reverse", loss_r), ("diversity", loss_div), ("distinct", loss_dist)):
                totals[key] += float(value.detach())
            steps += 1
        report = evaluate(model, queries, entries, device_t, eval_batch_size, device_t)
        score = float(report.get(selection_metric, 0.0))
        row = {"epoch": epoch, **{k: v / max(steps, 1) for k, v in totals.items()}, "validation": report, "elapsed_seconds": time.time() - started}
        history.append(row)
        write_json(output / "history.json", {"history": history})
        print(f"epoch {epoch}: loss {row['loss']:.4f}  val {selection_metric} {score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            model.save_checkpoint(output / "best_checkpoint.pt", epoch=epoch, score=score, args=config)
    model.save_checkpoint(output / "last_checkpoint.pt", epoch=epochs, score=score, args=config)
    summary = {"best_score": best_score, "selection_metric": selection_metric, "epochs": epochs, "train_queries": len(train_rows), "train_entities": len(train_entities), "history": history}
    write_json(output / "summary.json", summary)
    return summary


def _load_with_slot_expansion(model: RetrieverHeads, checkpoint: str | Path, noise: float) -> None:
    """Initialise from a checkpoint with fewer query slots by tiling its slot logits (the paper's
    32-slot LibriSpeech head starts from a 16-slot pilot)."""
    source = RetrieverHeads.from_checkpoint(checkpoint).state_dict()
    target = model.state_dict()
    loaded = {}
    for name, value in target.items():
        src = source[name]
        if src.shape == value.shape:
            loaded[name] = src
        elif name == "query.attention.2.weight" and src.shape[1] == value.shape[1] and src.shape[0] < value.shape[0]:
            repeats = math.ceil(value.shape[0] / src.shape[0])
            expanded = src.repeat(repeats, 1)[: value.shape[0]].clone()
            if noise:
                expanded.add_(torch.randn_like(expanded), alpha=noise)
            loaded[name] = expanded
        else:
            raise ValueError(f"shape mismatch for {name}: {tuple(src.shape)} vs {tuple(value.shape)}")
    model.load_state_dict(loaded)
