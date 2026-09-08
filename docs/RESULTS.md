# Results of the paper and how to reproduce each cell

All numbers are percentages unless stated. "Command" names the `casr` chain; `scripts/reproduce_paper.sh`
runs them in this order. Retrieved lists are the acoustic top-50 for the LibriSpeech tables.

## Table I: LibriSpeech B-WER by candidate-pool size N (official protocol and scorer)

| System | tc 100 | tc 500 | tc 1000 | tc 2000 | to 100 | to 500 | to 1000 | to 2000 | WER tc/to at N=2000 |
|---|---|---|---|---|---|---|---|---|---|
| Ours, Qwen-Audio + adapter | 1.86 | 2.12 | 2.33 | 2.26 | 5.50 | 6.04 | 6.36 | 6.64 | 1.38 / 3.19 |
| Ours, Kimi-Audio + adapter | 1.23 | 1.35 | 1.58 | 1.61 | 2.82 | 3.33 | 3.72 | 4.21 | 0.93 / 1.91 |
| Ours, Voxtral-Small + LibriSpeech-360 adapter | 0.64 | 0.71 | 0.97 | 1.04 | 1.93 | 2.47 | 2.82 | 2.88 | 0.98 / 2.33 |

Retrieval BiasRecall@50 of the decoded lists: 99.9 / 99.6 / 99.2 / 98.9 (test-clean) and
99.8 / 99.1 / 98.5 / 97.9 (test-other) for N = 100 / 500 / 1000 / 2000.

Command, per split and N: `casr prepare-librispeech` → `casr extract-features` (test split) →
`casr retrieve --pools --top-k 50` on `<split>_n<N>.jsonl` → `casr decode --backbone <b> --adapter
checkpoints/adapters/<b>` → `casr score --reference ref/<split>.biasing_<N>.tsv`. Published rows of
the table are copied from their papers (see the paper's bibliography).

## Table II: decoder adaptation and context robustness (N = 2000, top-50)

| Backbone | Adapter | no-list WER tc / to | no-list B-WER to | retrieved B-WER | wrong-list B-WER |
|---|---|---|---|---|---|
| Qwen-Audio | none | 1.91 / 4.17 | 18.43 | 99.8 (2,895 of 2,939 hypotheses empty) | 99.9 |
| Qwen-Audio | adapter | 1.90 / 4.35 | 18.22 | 6.64 | 18.34 |
| Voxtral-Small | none | 2.07 / 3.93 | 14.07 | 6.15 | 15.27 |
| Voxtral-Small | off-domain adapter | 2.19 / 3.90 | 14.82 | 5.31 | 14.60 |
| Voxtral-Small | LibriSpeech-360 adapter | 1.56 / 3.30 | 15.64 | 2.88 | 15.94 |
| Kimi-Audio | none | 1.52 / 2.81 | 11.61 | 9.57 | 12.13 |
| Kimi-Audio | adapter | 1.33 / 2.55 | 11.79 | 4.21 | 12.04 |

Overall WER with the retrieved list (test-other): base Kimi 4.12, base Voxtral 3.38, adapted
Voxtral (off-domain) 2.85; wrong-list WER: base Voxtral 4.42, adapted Voxtral (LibriSpeech-360)
3.45. Commands: as Table I with `--adapter` omitted for the base rows, no `--retrieval` for the
no-list rows, and `casr wrong-lists` output as `--retrieval` for the wrong-list rows.

## Table III: transfer

| Corpus (decoder) | metric | R@50 | none | retrieved | oracle | headroom recovered |
|---|---|---|---|---|---|---|
| LibriSpeech test-other (Kimi) | B-WER | 97.9 | 11.8 | 4.2 | 4.2 | 100 % |
| Earnings-22 (Voxtral, off-domain adapter) | B-WER | 89.1 | 39.8 | 20.8 | 14.3 | 75 % |
| Spoken Wikipedia (Voxtral, off-domain adapter) | B-WER, two catastrophic utterances excluded | 49.4 | 3.15 | 3.08 | 1.30 | 4 % |
| ContextASR-Bench (Voxtral, off-domain adapter) | NE-WER | 2.7 | 22.0 | 21.6 | 7.2 | 2 % |

ContextASR command: `casr contextasr --stage run --conditions none fine wrong retrieved` (with
`--retrieval` from `casr retrieve` on the benchmark audio and the entity head) then
`--stage pack --evaluation-code data/contextasr_bench/code/evaluation`. The `retrieved` prompt
carries no domain sentence; `fine` and `wrong` do (benchmark convention).

## Table IV: graph coherence reranking, per-mention Recall@10 on entity-dense Spoken Wikipedia

| Setting | plain / real graph / shuffled graph | Δ vs plain | Δ vs shuffled |
|---|---|---|---|
| Held-out, 103 utterances, 362 mentions | 25.4 / 28.7 / 25.1 | +3.3 [1.1, 5.5] | +3.6 [1.4, 5.8] |
| Replication, 97 utterances, 333 mentions | 30.3 / 35.1 / 28.8 | +4.8 [1.9, 8.1] | +6.3 [3.0, 9.8] |
| Oracle graph (test entities' own neighbourhoods), held-out | 25.4 / 34.3 / 26.0 | +8.8 [5.8, 11.9] | +8.3 [5.0, 11.6] |

Command (held-out row): `casr rerank --retrieval checkpoints/spoken_wikipedia/retrieval_top500.jsonl
--graph checkpoints/spoken_wikipedia/wikidata_neighbors.jsonl --n1 500 --top-k 10` and
`--shuffled` for the control; `scripts/reproduce_small.sh` scores it exactly (25.41 → 28.73).
Intervals are paired utterance bootstraps (`contextual_asr.rerank.paired_bootstrap`).

## Table V: batch-1 cost on one H100, 200 test-other utterances of 6.8 s, top-10 lists

| Stage | Qwen-Audio | Voxtral-Small (LibriSpeech-360 adapter) | Kimi-Audio |
|---|---|---|---|
| Retrieval: tower + head + search (shared) | 26.0 ms = 24.5 + 0.74 + 0.67 | | |
| Coherence rerank (optional, shared) | 1.3 ms | | |
| Decoder, top-10 list | 1,511 ms | 1,210 ms | 1,327 ms |
| Sum | 1,537 ms | 1,236 ms | 1,353 ms |
| Real-time factor | 0.23 | 0.18 | 0.20 |
| Peak GPU memory | 16 GiB | 46 GiB | 22 GiB |

Top-50 lists add 13–40 ms of decoding time. Decoder times come from `seconds` in
`results.jsonl` of a batch-1 decode; retrieval and rerank timings from `summary.json` of
`casr retrieve` (encode + search means) and a CPU loop over `rerank_ranking`.

## Fig. 2: decoder list size (N = 2000, retrieved lists)

Test-other B-WER for k = 0, 5, 10, 20, 30, 50, 80, 120 with retrieved lists: Qwen-Audio 18.22, 7.29, 6.39, 6.30, 6.43, 6.64, 7.20, 8.07; Kimi-Audio 11.79, 4.71, 4.22, 4.00, 4.15, 4.21, 4.32, 4.19; Voxtral (off-domain adapter) 14.84, 6.24, 5.59, 5.61, 5.61, 5.33, 5.35, 5.33. Command: `casr decode --top-k <k>`.
Prompt tokens fall by 60 / 58 / 38 % (Kimi / Voxtral / Qwen) from k = 50 to k = 10.

## Fig. 3: synthetic density study

Recall@50 gain over acoustic ranking at 3 / 5 / 8 / 12 graph-connected entities per passage,
Kokoro query speech: +1.5 / +5.1 / +8.2 / +10.9; Qwen3-TTS query speech: +3.5 / +8.9 / +7.5 / +10.2;
controls (shuffled graph, random-pairing passages) within ±1 of zero. The synthetic passages and
their renderings are described in docs/DETAILS.md; the plotted values are in
`docs/figure_data/` of the paper package.
