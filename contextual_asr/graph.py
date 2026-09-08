"""Uniform one-hop Wikidata neighbourhoods for a list of entity ids (QIDs).

Fetches, for every requested entity, up to ``max_total`` entity-valued claims (at most
``max_per_relation`` per property) through the public ``wbgetentities`` API, resolves English
labels, and writes one row per entity: ``{"entity_id": "Q1", "neighbors": [{"relation_id",
"relation_label", "target_id", "target_name"}, ...]}``. The fetch is uniform over the catalog and
never looks at any evaluation data. A JSON cache makes it resumable.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://www.wikidata.org/w/api.php"


def _chunks(values: list[str], size: int):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def _api_get(params: dict, retries: int, user_agent: str) -> dict:
    query = urllib.parse.urlencode({**params, "format": "json"})
    request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": user_agent})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def _select_edges(entity: dict, max_total: int, max_per_relation: int) -> list[list[str]]:
    selected: list[list[str]] = []
    counts: dict[str, int] = {}
    for relation_id, claims in (entity.get("claims") or {}).items():
        for claim in claims:
            if len(selected) >= max_total:
                return selected
            if counts.get(relation_id, 0) >= max_per_relation:
                break
            value = (claim.get("mainsnak") or {}).get("datavalue") or {}
            if value.get("type") != "wikibase-entityid":
                continue
            target = value.get("value", {}).get("id")
            if not target or not target.startswith("Q"):
                continue
            selected.append([relation_id, target])
            counts[relation_id] = counts.get(relation_id, 0) + 1
    return selected


def fetch_neighbors(
    entity_ids: list[str],
    output: str | Path,
    *,
    user_agent: str,
    max_total: int = 12,
    max_per_relation: int = 3,
    batch_size: int = 50,
    sleep_seconds: float = 0.2,
    retries: int = 5,
    cache: str | Path | None = None,
) -> dict:
    targets = sorted(dict.fromkeys(value.removeprefix("wd_") for value in entity_ids if value))
    invalid = [value for value in targets if not value.startswith("Q")]
    if invalid:
        raise ValueError(f"expected Wikidata QIDs; first invalid value: {invalid[0]!r}")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cache_path = Path(cache) if cache else output.with_suffix(output.suffix + ".cache.json")
    edges: dict[str, list[list[str]]] = {}
    labels: dict[str, str] = {}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("targets") != targets:
            raise ValueError("resume cache was built for a different target list")
        edges, labels = cached.get("edges", {}), cached.get("labels", {})

    def save_cache() -> None:
        cache_path.write_text(json.dumps({"targets": targets, "edges": edges, "labels": labels}, ensure_ascii=False) + "\n", encoding="utf-8")

    remaining = [value for value in targets if value not in edges]
    for index, batch in enumerate(_chunks(remaining, batch_size), 1):
        data = _api_get({"action": "wbgetentities", "ids": "|".join(batch), "props": "claims"}, retries, user_agent)
        entities = data.get("entities") or {}
        for entity_id in batch:
            edges[entity_id] = _select_edges(entities.get(entity_id, {}), max_total, max_per_relation)
        save_cache()
        print(f"claims {len(edges)}/{len(targets)} (batch {index})", flush=True)
        time.sleep(sleep_seconds)

    needed = sorted({value for values in edges.values() for edge in values for value in edge})
    for index, batch in enumerate(_chunks([value for value in needed if value not in labels], batch_size), 1):
        data = _api_get({"action": "wbgetentities", "ids": "|".join(batch), "props": "labels", "languages": "en"}, retries, user_agent)
        entities = data.get("entities") or {}
        for entity_id in batch:
            labels[entity_id] = (((entities.get(entity_id, {}).get("labels") or {}).get("en") or {}).get("value")) or ""
        save_cache()
        print(f"labels {len(labels)}/{len(needed)} (batch {index})", flush=True)
        time.sleep(sleep_seconds)

    with output.open("w", encoding="utf-8") as handle:
        for entity_id in targets:
            neighbors = [
                {"relation_id": relation_id, "relation_label": labels.get(relation_id) or relation_id, "target_id": target, "target_name": labels[target]}
                for relation_id, target in edges.get(entity_id, [])
                if labels.get(target)
            ]
            handle.write(json.dumps({"entity_id": entity_id, "neighbors": neighbors}, ensure_ascii=False) + "\n")
    return {"output": str(output), "entities": len(targets), "entities_with_neighbors": sum(bool(edges[v]) for v in targets), "edges": sum(len(edges[v]) for v in targets)}
