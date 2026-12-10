"""Command-line interface: ``casr <command> ...``.

Every stage of the paper's pipeline is one command. Run ``casr <command> --help`` for the
arguments; ``scripts/reproduce_small.sh`` shows the whole chain on 200 utterances.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .io import read_json, read_jsonl, write_json, write_jsonl


def _print(payload: dict) -> None:
    print(json.dumps(payload, indent=2, default=str))


# --------------------------------------------------------------------------- data
def cmd_prepare_librispeech(args) -> None:
    from .data.librispeech import prepare_librispeech

    _print(prepare_librispeech(args.lists, args.audio_root, args.output))


def cmd_extract_features(args) -> None:
    from .features import extract_features

    _print(extract_features(args.manifest, args.output, args.qwen_audio, device=args.device, max_tokens=args.max_tokens, batch_size=args.batch_size, start=args.start, limit=args.limit))


# --------------------------------------------------------------------------- catalog
def cmd_render(args) -> None:
    from .catalog import render_names

    print(render_names(args.names, args.output, voice=args.voice, device=args.device))


def cmd_build_catalog(args) -> None:
    from .catalog import build_catalog

    catalog = build_catalog(args.renders, args.output, args.checkpoint, args.qwen_audio, device=args.device, max_tokens=args.max_tokens)
    _print({"entries": len(catalog), "output": str(args.output)})


def cmd_package_catalog(args) -> None:
    """Package externally computed entry vectors with their entries (ids, names)."""
    from .catalog import catalog_from_vectors

    rows = read_jsonl(args.entries)
    catalog = catalog_from_vectors(args.vectors, [r["entity_id"] for r in rows], [r["name"] for r in rows], args.output)
    _print({"entries": len(catalog), "output": str(args.output)})


# --------------------------------------------------------------------------- retrieval
def cmd_retrieve(args) -> None:
    import torch

    from .features import FeatureStore
    from .retriever import RetrieverHeads, encode
    from .score import normalize_librispeech
    from .search import Catalog, bias_recall, search_catalog, search_pools

    device = torch.device(args.device)
    catalog = Catalog.load(args.catalog)
    store = FeatureStore(args.query_features)
    rows = list(range(len(store)))
    cache = Path(args.queries_cache) if args.queries_cache else None
    if args.queries is None and cache is not None and cache.is_file():
        queries = np.load(cache, mmap_mode="r")
    else:
        heads = RetrieverHeads.from_checkpoint(args.checkpoint, map_location=device)
        heads.to(device)
        queries = encode(heads.query, store, rows, device, args.encode_batch_size, progress=True)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=cache.parent) as temporary:
                saved = Path(temporary) / "queries.npy"
                np.save(saved, queries)
                saved.replace(cache)
    metadata = store.metadata
    if args.manifest:  # pools and gold words from the manifest, joined on example_id
        by_id = {str(row["example_id"]): row for row in read_jsonl(args.manifest)}
        metadata = [{**row, **by_id[str(row["example_id"])]} for row in metadata]
    output_rows = []
    if args.pools:
        pools, missing = [], 0
        for row in metadata:
            pool = []
            for word in row["pool"]:
                index = catalog.row_of_term(normalize_librispeech(word))
                if index is None:
                    missing += 1
                else:
                    pool.append(index)
            pools.append(pool)
        scores, ranked = search_pools(queries, pools, catalog.vectors, args.top_k, device, args.search_batch_size)
        if missing:
            print(f"warning: {missing} pool candidates are not in the catalog", file=sys.stderr)
    else:
        scores_arr, ranked_arr = search_catalog(queries, catalog.vectors, args.top_k, device, args.search_batch_size)
        scores, ranked = list(scores_arr), list(ranked_arr)
    for row, row_scores, row_ranked in zip(metadata, scores, ranked):
        output_rows.append({
            "example_id": row["example_id"],
            "split": row.get("split") or row.get("benchmark_split"),
            "gold": [normalize_librispeech(w) for w in row.get("rare_words", row.get("positive_terms", []))],
            "candidates": [{"rank": rank, "entity_id": catalog.entity_ids[int(i)], "name": catalog.names[int(i)], "term": catalog.terms[int(i)], "score": float(s)} for rank, (i, s) in enumerate(zip(row_ranked, row_scores), 1)],
        })
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "retrieval.jsonl", output_rows)
    report = {}
    for split in sorted({r["split"] for r in output_rows}):
        selected = [r for r in output_rows if r["split"] == split]
        report[str(split)] = bias_recall([[c["term"] for c in r["candidates"]] for r in selected], [r["gold"] for r in selected])
    write_json(output / "summary.json", {"catalog": str(args.catalog), "checkpoint": str(args.checkpoint), "queries": len(output_rows), "top_k": args.top_k, "pools": bool(args.pools), "metrics": report})
    _print(report)


def cmd_rerank(args) -> None:
    from .rerank import graph_stats, load_graph, rerank_ranking, shuffled_graph

    graph, edges = load_graph(args.graph)
    if args.shuffled:
        graph = shuffled_graph(graph, edges, seed=args.shuffle_seed)
    rows = read_jsonl(args.retrieval)
    output_rows = []
    for row in rows:
        ids = [c["entity_id"] for c in row["candidates"]]
        scores = [c["score"] for c in row["candidates"]]
        by_id = {c["entity_id"]: c for c in row["candidates"]}
        order = rerank_ranking(ids, scores, graph, n1=args.n1, k=args.top_k, weight=args.weight, tau=args.tau)
        output_rows.append({**row, "candidates": [{**by_id[e], "rank": rank} for rank, e in enumerate(order, 1)], "reranked": True, "graph": "shuffled" if args.shuffled else "real"})
    write_jsonl(args.output, output_rows)
    _print({"rows": len(output_rows), "graph": graph_stats(graph, edges), "n1": args.n1, "top_k": args.top_k, "weight": args.weight, "output": str(args.output)})


def cmd_wrong_lists(args) -> None:
    from .data.librispeech import wrong_lists

    _print(wrong_lists(args.manifest, args.retrieval, args.output, args.top_k))


def cmd_fetch_graph(args) -> None:
    from .graph import fetch_neighbors

    ids = [str(row[args.field]) for row in read_jsonl(args.entities)] if str(args.entities).endswith(".jsonl") else [l.strip() for l in Path(args.entities).read_text().splitlines() if l.strip()]
    _print(fetch_neighbors(ids, args.output, user_agent=args.user_agent, max_total=args.max_total, max_per_relation=args.max_per_relation))


# --------------------------------------------------------------------------- decoding and scoring
def cmd_decode(args) -> None:
    from .decode import load_runtime, run_decode

    kwargs = {"source": args.kimi_source} if args.backbone == "kimi_audio" else ({"batch_size": args.batch_size} if args.backbone == "voxtral" else {})
    runtime = load_runtime(args.backbone, args.model, args.device, args.max_new_tokens, args.adapter, **kwargs)
    _print(run_decode(runtime, args.manifest, args.output, retrieval=args.retrieval, top_k=args.top_k, start=args.start, limit=args.limit, batch_size=args.batch_size if args.backbone == "voxtral" else 1))


def cmd_score(args) -> None:
    from .data.librispeech import read_reference
    from .score import score_is21, unspoken_list_word_count

    rows = read_jsonl(args.results)
    hypotheses = {r["example_id"]: r["normalized_hypothesis"] for r in rows}
    if args.count_list_words:
        if len(rows) != len(hypotheses):
            raise ValueError("duplicate utterance IDs in the decode results")
        references = {r["utterance_id"]: r["reference_text"] for r in read_reference(Path(args.reference))}
        total = sum(
            unspoken_list_word_count(references[r["example_id"]], r["normalized_hypothesis"], r["names"])
            for r in rows
        )
    metrics = score_is21(args.scorer, args.reference, hypotheses, args.output, lenient=args.lenient)
    display = {k: v["error_rate_percent"] for k, v in metrics.items()}
    if args.count_list_words:
        metrics["unspoken_list_words"] = total
        display["unspoken_list_words"] = total
    write_json(Path(args.output) / "score.json", metrics)
    _print(display)


def cmd_contextasr(args) -> None:
    from .benchmarks.contextasr import pack_and_score, run_contextasr
    from .decode import load_runtime

    if args.stage == "pack":
        pack_and_score(args.data_dir, args.output, args.evaluation_code)
        return
    runtime = load_runtime("voxtral", args.model, args.device, args.max_new_tokens, args.adapter, batch_size=args.batch_size)
    _print(run_contextasr(runtime, args.data_dir, args.output, args.conditions, retrieval=args.retrieval, top_k=args.top_k, batch_size=args.batch_size, shard=args.shard, num_shards=args.num_shards, limit=args.limit))


# --------------------------------------------------------------------------- training
def cmd_train_retriever(args) -> None:
    from .train.retriever import train_retriever

    config = read_json(args.config) if args.config else {}
    _print(train_retriever(args.query_features, args.entry_features, args.output, device=args.device, init_checkpoint=args.init_checkpoint, **config))


def cmd_prepare_adapter_data(args) -> None:
    from .data.adapter_data import prepare_adapter_data

    _print(prepare_adapter_data(args.parquet_dir, args.output, limit=args.limit, paper_recipe=args.paper_recipe))


def cmd_prepare_retriever_data(args) -> None:
    from .data.retriever_data import entry_manifest, query_manifest

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    term_to_id = entry_manifest(args.renders, output / "entry_manifest.jsonl")
    parquet_dirs = dict(item.split("=", 1) for item in args.parquet)
    _print(query_manifest(parquet_dirs, args.rare_words, term_to_id, output))


def cmd_train_adapter(args) -> None:
    config = read_json(args.config) if args.config else {}
    if args.backbone == "voxtral":
        from .train.adapter_voxtral import train_voxtral_adapter

        _print(train_voxtral_adapter(args.manifest, args.model, args.output, device=args.device, limit=args.limit, max_steps=args.max_steps, **config))
    elif args.backbone == "qwen_audio":
        from .train.adapter_qwen_audio import train_qwen_audio_adapter

        _print(train_qwen_audio_adapter(args.manifest, args.model, args.output, device=args.device, limit=args.limit, max_steps=args.max_steps, **config))
    else:
        from .train.adapter_kimi import train_kimi_adapter

        _print(train_kimi_adapter(args.manifest, args.model, args.kimi_source, args.output, device=args.device, limit=args.limit, max_steps=args.max_steps, **config))


def cmd_kimi_data(args) -> None:
    from .data.kimi import add_semantic_tokens, to_kimi_manifest

    conversation = Path(args.output).with_suffix(".conversation.jsonl")
    _print(to_kimi_manifest(args.manifest, conversation))
    _print(add_semantic_tokens(args.kimi_source, args.model, conversation, args.output, device=args.device, limit=args.limit))


# --------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="casr", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare-librispeech", help="manifests and catalog names from the official biasing lists")
    p.add_argument("--lists", required=True, help="is21_deep_bias directory (fbai-speech)")
    p.add_argument("--audio-root", required=True, help="directory holding test-clean/ and test-other/")
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_prepare_librispeech)

    p = sub.add_parser("extract-features", help="frozen Qwen-Audio tower features for a manifest")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--qwen-audio", required=True, help="local Qwen/Qwen-Audio checkpoint directory")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-tokens", type=int, default=768, help="768 for utterances, 128 for catalog renderings")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_extract_features)

    p = sub.add_parser("render", help="render catalog names with Kokoro TTS")
    p.add_argument("--names", required=True, help="JSONL with entity_id and name")
    p.add_argument("--output", required=True)
    p.add_argument("--voice", default="af_heart")
    p.add_argument("--device", default="cuda:0")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("build-catalog", help="features + entry vectors for rendered names")
    p.add_argument("--renders", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--qwen-audio", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-tokens", type=int, default=128)
    p.set_defaults(func=cmd_build_catalog)

    p = sub.add_parser("package-catalog", help="package downloaded entry vectors with their entries")
    p.add_argument("--vectors", required=True)
    p.add_argument("--entries", required=True, help="JSONL with entity_id and name, in vector order")
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_package_catalog)

    p = sub.add_parser("retrieve", help="rank catalog entries for every query utterance")
    p.add_argument("--query-features", required=True, help="feature store of the query manifest")
    p.add_argument("--manifest", help="manifest with 'pool' and 'rare_words' per example_id (default: the store's metadata)")
    p.add_argument("--catalog", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--top-k", type=int, default=500)
    p.add_argument("--pools", action="store_true", help="rank each utterance's own 'pool' (LibriSpeech protocol)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--encode-batch-size", type=int, default=256)
    p.add_argument("--search-batch-size", type=int, default=16)
    p.add_argument("--queries-cache", help="npy path to save/reuse encoded queries")
    p.add_argument("--queries", help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_retrieve)

    p = sub.add_parser("rerank", help="knowledge-graph coherence rerank of a retrieval output")
    p.add_argument("--retrieval", required=True)
    p.add_argument("--graph", required=True, help="neighbours JSONL (see fetch-graph)")
    p.add_argument("--output", required=True)
    p.add_argument("--n1", type=int, default=500)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--weight", type=float, default=0.25)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--shuffled", action="store_true", help="use the degree-preserving shuffled control graph")
    p.add_argument("--shuffle-seed", type=int, default=20260820)
    p.set_defaults(func=cmd_rerank)

    p = sub.add_parser("wrong-lists", help="wrong-list protocol: another utterance's retrieved list")
    p.add_argument("--manifest", required=True)
    p.add_argument("--retrieval", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--top-k", type=int, default=50)
    p.set_defaults(func=cmd_wrong_lists)

    p = sub.add_parser("fetch-graph", help="uniform one-hop Wikidata neighbours for entity ids")
    p.add_argument("--entities", required=True, help="JSONL with an id field, or a text file of QIDs")
    p.add_argument("--field", default="entity_id")
    p.add_argument("--output", required=True)
    p.add_argument("--user-agent", required=True, help="Wikidata asks for a contact in the User-Agent")
    p.add_argument("--max-total", type=int, default=12)
    p.add_argument("--max-per-relation", type=int, default=3)
    p.set_defaults(func=cmd_fetch_graph)

    p = sub.add_parser("decode", help="decode a manifest with a speech LLM and its adapter")
    p.add_argument("--backbone", choices=("voxtral", "qwen_audio", "kimi_audio"), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--adapter")
    p.add_argument("--manifest", required=True)
    p.add_argument("--retrieval", help="retrieval (or wrong-list) output; omit for the no-list condition")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=4, help="Voxtral only")
    p.add_argument("--kimi-source", help="clone of MoonshotAI/Kimi-Audio (Kimi only)")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_decode)

    p = sub.add_parser("score", help="official is21 scorer on a decode output")
    p.add_argument("--results", required=True, help="results.jsonl of a decode")
    p.add_argument("--scorer", required=True, help="is21_deep_bias/score.py")
    p.add_argument("--reference", required=True, help="is21_deep_bias/ref/<split>.biasing_<N>.tsv")
    p.add_argument("--output", required=True)
    p.add_argument("--lenient", action="store_true", help="allow scoring a subset")
    p.add_argument("--count-list-words", action="store_true", help="also count unspoken words from the lists actually prompted (Table II)")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("contextasr", help="ContextASR-Bench Speech-EN with Voxtral")
    p.add_argument("--stage", choices=("run", "pack"), required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model")
    p.add_argument("--adapter")
    p.add_argument("--conditions", nargs="+", default=["none", "fine", "wrong"], choices=("none", "fine", "wrong", "retrieved"))
    p.add_argument("--retrieval")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--evaluation-code", help="the benchmark's code/evaluation directory (pack)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_contextasr)

    p = sub.add_parser("train-retriever", help="train the retriever heads on feature stores")
    p.add_argument("--query-features", nargs="+", required=True)
    p.add_argument("--entry-features", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--config", help="JSON of keyword arguments (see configs/)")
    p.add_argument("--init-checkpoint")
    p.add_argument("--device", default="cuda:0")
    p.set_defaults(func=cmd_train_retriever)

    p = sub.add_parser("prepare-retriever-data", help="query and entry manifests from LibriSpeech-960")
    p.add_argument("--parquet", nargs="+", required=True, metavar="SPLIT=DIR")
    p.add_argument("--rare-words", required=True, help="is21_deep_bias/words/all_rare_words.txt")
    p.add_argument("--renders", required=True, help="renders.jsonl of the catalog")
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_prepare_retriever_data)

    p = sub.add_parser("prepare-adapter-data", help="mixed-list or correct-list adapter data from LibriSpeech-360")
    p.add_argument("--parquet-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--paper-recipe", choices=("LoRA-M", "LoRA-C"), help="use the paper's training speakers and 20–80 candidate lists")
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_prepare_adapter_data)

    p = sub.add_parser("train-adapter", help="rank-16 LoRA for one backbone")
    p.add_argument("--backbone", choices=("voxtral", "qwen_audio", "kimi_audio"), required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--config", help="JSON of keyword arguments (see configs/)")
    p.add_argument("--kimi-source")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int)
    p.add_argument("--max-steps", type=int)
    p.set_defaults(func=cmd_train_adapter)

    p = sub.add_parser("kimi-data", help="convert adapter data to Kimi format and add semantic tokens")
    p.add_argument("--manifest", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--kimi-source", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_kimi_data)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
