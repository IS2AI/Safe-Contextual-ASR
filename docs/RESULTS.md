# Results of the letter, and the results it summarises in prose

Numbering follows the letter (Tables I–IV and Figs. 1–2). Rates are percentages. Brackets give
paired 95 % bootstrap intervals in percentage points (10,000 utterance resamples unless stated).
`scripts/reproduce_paper.sh` runs the LibriSpeech comparisons and the held-out graph evaluation.

## Part A: tables and figures of the letter

### Table I: LibriSpeech B-WER by candidate-pool size N (official protocol and scorer)

| System | tc 100 | tc 500 | tc 1000 | tc 2000 | to 100 | to 500 | to 1000 | to 2000 | WER tc / to at N = 2000 |
|---|---|---|---|---|---|---|---|---|---|
| Ours, Qwen-Audio + adapter | 1.86 | 2.12 | 2.33 | 2.26 | 5.50 | 6.04 | 6.36 | 6.64 | 1.38 / 3.19 |
| Ours, Kimi-Audio + adapter | 1.23 | 1.35 | 1.58 | 1.61 | 2.82 | 3.33 | 3.72 | 4.21 | 0.93 / 1.91 |
| Ours, Voxtral-Small + LibriSpeech-360 adapter | 0.64 | 0.71 | 0.97 | 1.04 | 1.93 | 2.47 | 2.82 | 2.88 | 0.98 / 2.33 |

Our rows use acoustic top-50 lists and greedy decoding. Published rows come from the cited papers.
DB-NNLM is system S5 of Le et al. (2021).

Command, per split and N: `casr prepare-librispeech` → `casr extract-features` (test split) →
`casr retrieve --pools --top-k 50` on `<split>_n<N>.jsonl` → `casr decode --backbone <b> --adapter
checkpoints/adapters/<b>` → `casr score --reference ref/<split>.biasing_<N>.tsv`.

**Retrieval quality (letter Sec. III-B).** BiasRecall@50 of the decoded lists: 99.9 / 99.6 / 99.2 /
98.9 (test-clean) and 99.8 / 99.1 / 98.5 / 97.9 (test-other) for N = 100 / 500 / 1000 / 2000;
BR-ASR reports 99.7 at top-50 on test-other. At N = 2000, BiasRecall@10 is 96.8 (test-clean) and
95.1 (test-other). Slot ablation under the same training schedule: 32 slots beat one slot by 7.3
points at top-10 and 3.0 at top-50 on test-other; initialising from the 16-slot pilot adds 1.4 at
top-50 (`configs/retriever_librispeech.json`, `--init-checkpoint`).

### Table II: decoder adaptation and context robustness (N = 2000, top-50)

| Backbone | Adapter | No-list WER tc / to | No-list B-WER | Retrieved B-WER | Retrieved #Halluc. | Wrong B-WER | Wrong #Halluc. |
|---|---|---|---|---|---|---|---|
| Qwen-Audio | None | 1.91 / 4.17 | 18.43 | 99.8 | 127 | 99.9 | 145 |
| Qwen-Audio | LoRA-M | 1.90 / 4.35 | 18.22 | 6.64 | 157 | 18.34 | 27 |
| Qwen-Audio | LoRA-C | 1.93 / 4.22 | 18.93 | 6.00 | 240 | 18.93 | 43 |
| Voxtral-Small | None | 2.07 / 3.93 | 14.07 | 6.15 | 65 | 15.27 | 5 |
| Voxtral-Small | LoRA-M | 1.56 / 3.30 | 15.64 | 2.88 | 224 | 15.94 | 48 |
| Voxtral-Small | LoRA-C | 1.74 / 3.46 | 16.41 | 2.84 | 241 | 16.37 | 81 |
| Kimi-Audio | None | 1.52 / 2.81 | 11.61 | 9.57 | 235 | 12.13 | 0 |
| Kimi-Audio | LoRA-M | 1.33 / 2.55 | 11.79 | 4.21 | 142 | 12.04 | 6 |
| Kimi-Audio | LoRA-C | 1.38 / 2.59 | 12.39 | 3.93 | 199 | 12.52 | 17 |

All B-WERs and counts are on the 2,939 test-other utterances. None is the base model. LoRA-M
trains with mixed lists. LoRA-C uses a correct list whenever a training utterance contains an
eligible rare word and otherwise receives no list. For each utterance, #Halluc. sums the
positive excess of hypothesis over reference counts for each distinct prompted word.
LoRA-C writes 1.6–2.8 times as many unspoken wrong-list words as LoRA-M across the three models.
With retrieved lists, the ratios are 1.5 for Qwen and 1.4 for Kimi.

The gold-list control inserts missing spoken rare words into the retrieved top 50 and displaces
the lowest-ranked distractors. This changes 91 of the 2,939 test-other lists. LoRA-M B-WER falls
from 6.64 to 6.32 for Qwen, 2.88 to 2.37 for Voxtral and 4.21 to 3.79 for Kimi.

The numbers behind the letter's robustness sentences:

| Statement in the letter | Value |
|---|---|
| Base Qwen-Audio with a retrieved list produces empty output | 2,895 of 2,939 test-other utterances |
| Base Kimi-Audio, retrieved list: B-WER gain / overall WER | 11.61 → 9.57 / 2.81 → 4.12 |
| Base Voxtral, wrong list: B-WER / WER increase | +1.20 / +0.48 (WER 3.93 → 4.42) |
| Retrieved lists vs each adapter's no-list decode, test-other B-WER | −64 % (Qwen, Kimi, off-domain Voxtral) to −82 % (LibriSpeech-360 Voxtral) |
| Largest wrong-list B-WER increase over models and splits, adapted | 0.33 points |
| Largest wrong-list WER increase on test-other, adapted | +0.15 [0.06, 0.23] (LibriSpeech-360 Voxtral, 3.30 → 3.45) |
| Largest change of no-list WER caused by adaptation | +0.18 (Qwen-Audio, 4.17 → 4.35); the other adapters lower it |
| LibriSpeech-360 vs off-domain Voxtral adapter, retrieved B-WER | −2.43 [−2.99, −1.89] |
| same, wrong-list B-WER | +1.35 [0.51, 2.19] |
| Retrieved-list overall WER, test-other | base Kimi 4.12, base Voxtral 3.38, off-domain Voxtral 2.85 |

In the base Qwen-Audio no-list decode on test-other, rare words make up 10.22 % of reference
words and account for 45.1 % of errors. B-WER is 18.43.

Commands: as Table I with `--adapter` omitted for the base rows, no `--retrieval` for the no-list
rows, and the output of `casr wrong-lists` as `--retrieval` for the wrong-list rows.
Add `--count-list-words` to `casr score` to write `unspoken_list_words` in `score.json`.
The weight bundle contains the mixed-list adapters and the off-domain Voxtral adapter.
Build the LoRA-C training manifest with `casr prepare-adapter-data --paper-recipe LoRA-C`
and train the matching backbone as described in the [README](../README.md#train-your-own).

### Table III: transfer

| Corpus (decoder) | metric | R@50 | none | retrieved | oracle | headroom recovered |
|---|---|---|---|---|---|---|
| Earnings-22, 771 utterances, session catalogs of 167 names on average (Voxtral, off-domain adapter) | B-WER | 89.1 | 39.8 | 20.8 | 14.3 | 75 % |
| Spoken Wikipedia, 450 utterances, 44,411-entity catalog (Voxtral, off-domain adapter) | B-WER, two catastrophic utterances excluded | 49.4 | 3.15 | 3.08 | 1.30 | 4 % |
| ContextASR-Bench, 15,326 English utterances (Voxtral, off-domain adapter) | NE-WER | 2.7 | 22.0 | 21.6 | 7.2 | 2 % |

Behind the prose: Earnings-22 retrieved − none B-WER = −19.05 [−21.85, −16.34]; a wrong list
raises Earnings-22 WER by 2.07 points under the same scorer and population. On Spoken Wikipedia
about 14 % of gold mentions are absent from the catalog and many covered mentions rank below
top-50. ContextASR-Bench in full (official scripts, aggregated like the benchmark viewer; the
`retrieved` prompt carries the names without the domain sentence that `fine` and `wrong` include):

| Condition | WER | NE-WER |
|---|---:|---:|
| none | 8.58 | 21.98 |
| retrieved acoustic top-50 (gold coverage 3,072 / 115,522 = 2.66 %) | 8.76 | 21.62 |
| fine context (benchmark gold names + domain) | 6.15 | 7.22 |
| wrong context (benchmark) | 8.51 | 21.53 |

retrieved − none: NE-WER −0.36 [−0.49, −0.22], 2.4 % of the none-to-fine headroom; WER +0.19.
Published anchors (benchmark Table 2, English speech, NE-WER none → fine): Kimi-Audio 14.33 → 6.68,
Qwen2-Audio 38.95 → 27.27.

ContextASR command: `casr contextasr --stage run --conditions none fine wrong retrieved` (with
`--retrieval` from `casr retrieve` on the benchmark audio and the entity head) then
`--stage pack --evaluation-code data/contextasr_bench/code/evaluation`.

### Table IV: graph coherence reranking, per-mention Recall@10 on entity-dense Spoken Wikipedia

| Setting | plain / real graph / shuffled graph | Δ vs plain | Δ vs shuffled |
|---|---|---|---|
| Held-out, 103 utterances, 362 mentions | 25.4 / 28.7 / 25.1 | +3.3 [1.1, 5.5] | +3.6 [1.4, 5.8] |
| Replication, 97 utterances, 333 mentions, 55 additional articles | 30.3 / 35.1 / 28.8 | +4.8 [1.9, 8.1] | +6.3 [3.0, 9.8] |
| Oracle graph (test entities' own neighbourhoods), held-out | 25.4 / 34.3 / 26.0 | +8.8 [5.8, 11.9] | +8.3 [5.0, 11.6] |

The replication repeats the comparison of acoustic and graph-reranked lists on articles outside
the first evaluation set. Both sets use the same acoustic retriever, Wikidata graph and reranking weight.

Entity-dense means at least three entities in the utterance: 152 such utterances in the main
Spoken Wikipedia set, 49 for development (depth N1 = 500 and weight 0.25 were chosen there) and
103 held out. Going from the acoustic top-50 to the top-500 raises recall on this stratum from
43 % to 61 %, which is why reranking starts from 500.

Command (held-out row): `casr rerank --retrieval checkpoints/spoken_wikipedia/retrieval_top500.jsonl
--graph checkpoints/spoken_wikipedia/wikidata_neighbors.jsonl --n1 500 --top-k 10` and
`--shuffled` for the control; `scripts/reproduce_small.sh` scores it exactly (25.41 → 28.73).
Intervals: `contextual_asr.rerank.paired_bootstrap`.

### Fig. 2: synthetic density study

Recall@50 gain over acoustic ranking at 3 / 5 / 8 / 12 graph-connected entities per passage,
Kokoro query speech: +1.5 / +5.1 / +8.2 / +10.9; Qwen3-TTS query speech: +3.5 / +8.9 / +7.5 / +10.2;
12-minus-3 contrasts +9.4 [6.7, 12.3] (Kokoro) and +6.7 [4.4, 9.1] (Qwen3-TTS); shuffled-graph and
random-pairing controls within about ±1 of zero. Design in `docs/DETAILS.md` §2; plotted values in
[`docs/figures/density_study.csv`](figures/density_study.csv).

## Part B: results the letter only summarises

### B.1 Decoder list size k (supplementary sweep)

Test-other, N = 2000, retrieved lists, B-WER by k (`casr decode --top-k <k>`):

| k | 0 (no list) | 5 | 10 | 20 | 30 | 50 | 80 | 120 |
|---|---|---|---|---|---|---|---|---|
| Qwen-Audio + adapter | 18.22 | 7.29 | 6.39 | 6.30 | 6.43 | 6.64 | 7.20 | 8.07 |
| Kimi-Audio + adapter | 11.79 | 4.71 | 4.22 | 4.00 | 4.15 | 4.21 | 4.32 | 4.19 |
| Voxtral-Small + off-domain adapter | 14.84 | 6.24 | 5.59 | 5.61 | 5.61 | 5.33 | 5.35 | 5.33 |
| mean prompt tokens, Kimi / Voxtral / Qwen | 27 / 28 / 171 | 96 / 104 / 200 | 118 / 126 / 216 | 162 / 169 / 250 | 205 / 212 / 284 | 293 / 299 / 352 | 426 / 430 / 454 | 603 / 605 / 591 |

Going from k = 50 to k = 10 saves 60 / 58 / 38 % of the prompt tokens (Kimi / Voxtral / Qwen)
with statistically unresolved B-WER differences: Kimi test-other, k = 50 minus k = 10, +0.02
[−0.34, 0.37] on 2,938 utterances. These intervals do not establish equivalence. Kimi-Audio on
test-clean: 5.80 / 2.40 / 1.91 / 1.63 / 1.63 / 1.61 / 1.67 / 1.54 for the same k. The
LibriSpeech-360 Voxtral adapter has no full-test sweep. Figure and data:
[`docs/figures/list_size_sweep.pdf`](figures/list_size_sweep.pdf) (SVG alongside),
[`list_size_sweep_test_other.csv`](figures/list_size_sweep_test_other.csv),
[`list_size_sweep_test_clean.csv`](figures/list_size_sweep_test_clean.csv); the CSVs also hold
the oracle-list arm and WER / U-WER.

### B.2 Cost (end of letter Sec. III-D)

Batch 1 on one H100, 200 test-other utterances averaging 6.8 s, top-10 lists.

| Stage | Qwen-Audio | Voxtral-Small (LibriSpeech-360 adapter) | Kimi-Audio |
|---|---|---|---|
| Retrieval: tower + head + exact search over 209,361 entries (shared) | 26.0 ms = 24.5 + 0.74 + 0.67 | | |
| Coherence rerank (optional, shared) | 1.3 ms | | |
| Decoder, top-10 list | 1,511 ms | 1,210 ms | 1,327 ms |
| Sum | 1,537 ms | 1,236 ms | 1,353 ms |
| Real-time factor | 0.23 | 0.18 | 0.20 |
| Peak GPU memory | 16 GiB | 46 GiB | 22 GiB |

Top-50 lists add 13–40 ms of decoding time over top-10. Stages are timed separately and summed;
the batch-1 tower features differ from the batch-16 features behind the accuracy tables (see
`docs/DETAILS.md` §5). Decoder times are `seconds` in `results.jsonl` of a batch-1 decode;
retrieval and rerank timings come from `summary.json` of `casr retrieve` and a CPU loop over
`rerank_ranking`.

### B.3 Graph reranking beyond Table IV (Sec. III-D and Discussion)

The Discussion reports the share of name mentions missed by the no-list Voxtral decoder.
On the 360 graph-connected synthetic texts, pooled over four speech renderings, it recognized
8,901 of 10,080 mentions and missed 11.70 %. On entity-dense Spoken Wikipedia, it recognized
345 of 362 held-out mentions (4.70 % missed) and 321 of 333 replication mentions (3.60 %
missed). Table III reports biased-word edit rates over the larger transfer set.

- Transcript level: decoding the exact reranked top-10 lists changes B-WER by 0.00 [0.00, 0.00]
  on the held-out stratum and −0.11 [−0.47, +0.22] on the replication set; oracle lists give
  −1.38 and −1.19. The retrieval gains are below transcript-level resolution.
- Breadth-first expansion of the pool with unretrieved graph neighbours: replication set
  30.3 / 30.6 / 30.3 (plain / expanded / shuffled), +0.3 [−1.5, 2.1]; no resolved gain in any
  evaluated configuration (`docs/DETAILS.md` §2).
- ContextASR-Bench: only 4.8 % of catalog entities have usable Wikidata edges, and graph
  expansion has no resolved effect there.
- Development sweeps (1,536 reranker variants) place the frozen setting (N1 = 500, w = 0.25,
  τ = 0.05) at or near the optimum; the development winner does not beat it held out.
