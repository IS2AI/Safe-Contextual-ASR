# Details the letter has no room for

Everything below is fixed in `configs/` or in the code; this page explains the choices.

## 1. Retriever

**Encoder.** The audio tower of the base (not Chat) `Qwen/Qwen-Audio` checkpoint, frozen. Features
are the 4096-dimensional projected audio tokens that enter the language model, with the learned
BOS/EOS markers removed, at frame stride 1, at most 768 tokens per utterance (30 s) and 128 per
rendered name. Only the `transformer.audio.*` weights are loaded (`contextual_asr.features`).

**Heads.** Two attention-pooling heads of the same form (`AttentivePooling`): LayerNorm, a
two-layer attention scorer (4096 → 512 → slots), softmax over frames per slot, and a projection
MLP (4096 → 1024 → 1024), L2-normalised. The query head has 32 slots; the entry head one.
14.7 M trainable parameters in total.

**Score.** `s(x, e) = max_j <q_j(x), v_e>`: one-sided late interaction (multi-vector query, single
vector per entry). Exact search: a matrix product against every eligible entry; 0.67 ms for
209,361 entries on one H100, also fine on CPU.

**Objective.** `L = L_x→e + 0.5 L_e→x + 0.01 L_div + 2 L_dist`.
`L_x→e`: for every query and every positive entity, the negative log of the softmax mass on that
entity's rendering(s) in the batch; `L_e→x`: the reverse direction over the queries of the batch;
`L_div`: mean squared off-diagonal cosine between a query's slots; `L_dist`: for queries with
exactly two positives, a hard assignment of the two entities to two different slots. Both
softmaxes use a learned inverse temperature (initialised at 1/0.07, or 1/0.007 for the
LibriSpeech head; clamped at 100). Negatives are the other entries of the batch plus one randomly
drawn training-catalog rendering per query (`negative_ratio = 1.0`); no hard-negative mining.

**Two head instances.**

| head | training queries | catalog | epochs | batch | lr | init |
|---|---|---|---|---|---|---|
| LibriSpeech (`retriever_librispeech.pt`) | 243,153 LibriSpeech-960 utterances with at least one official rare word (positives = the rare words spoken, 81,480 entities), speaker-disjoint 5 % validation | 209,068 rendered rare words | 5 | 128, block shuffle | 5e-5, 5 % warm-up | 16-slot pilot (`retriever_librispeech_pilot16.pt`), slot logits tiled to 32 with 0.01 noise |
| entity (`retriever_entity.pt`) | 37,747 entity-mention queries over 17,208 entities (Spoken Wikipedia and Earnings-22 sessions plus synthetic renders) | 44,411 Spoken Wikipedia entities and per-session Earnings catalogs | 8 | 96, random shuffle | 5e-5 | from scratch |

Checkpoint selection: BiasRecall@50 on the validation split, evaluated every epoch.
Measured on LibriSpeech N = 2000: BiasRecall@10 / @50 = 96.8 / 98.9 (test-clean), 95.1 / 97.9
(test-other); BR-ASR reports 99.7 at top-50 on test-other. Matched from-scratch ablation: 32
slots beat one slot by 7.3 points at top-10 and 3.0 at top-50; the pilot initialisation adds 1.4
at top-50.

**Catalog rendering.** Kokoro-82M, voice `af_heart`, speed 1.0, resampled to 16 kHz. The
LibriSpeech catalog is the official inventory of 209,291 rare words plus every candidate of the
official lists, one entry per normalised spelling (209,361 entries; 293 list candidates absent
from the inventory were rendered separately). An entity with several rendered names gets the
mean of its vectors, re-normalised.

**Bridging external lists.** The official candidate words are matched to catalog entries by the
LibriSpeech normalisation (`score.normalize_librispeech`: lower-case, hyphens and underscores to
spaces, word tokens only). Entity ids are `rare_` + SHA-256 of the normalised spelling.

## 2. Graph coherence rerank

Graph: one-hop Wikidata neighbourhoods fetched uniformly for all 44,411 entities of the Spoken
Wikipedia catalog (`casr fetch-graph`, at most 12 entity-valued claims per entity, 3 per property);
169,000 nodes, 369,819 undirected edges. Scores: confidence `conf(n) = exp(clip((s_n - s_max)/0.05,
-20, 0))`, coherence `c(e) = Σ conf(n)/sqrt(deg e · deg n)` over in-list neighbours `n ≠ e`, final
`z(s) + 0.25 z(c)` over the acoustic top-500, output top-10. Depth (500) and weight (0.25) were
selected on the 49-utterance development stratum and frozen. The z-score of a constant vector is
zero, so a list without any edge keeps its acoustic order.

Controls: a degree-preserving endpoint shuffle (deterministic node permutation, seed 20260820,
applied to both endpoints of every edge) and, in the synthetic study, random-pairing passages in
which the co-mentioned entities are unrelated. Oracle graph: the test entities' own
neighbourhoods (an upper bound, not a deployable setting).

Searched and rejected: breadth-first candidate expansion from confident seeds (780 configurations
on the development set; best held-out +0.55 [−2.23, 3.29] vs plain, +0.83 vs shuffled;
replication 0.00) and 1,536 reranker variants (dev winner fails held-out; the frozen setting is at
or near the optimum).

Transcript level: decoding the exact reranked lists changes B-WER by 0.00 [0.00, 0.00] on the
held-out stratum and −0.11 [−0.47, +0.22] on the replication set; oracle lists give −1.38 and
−1.19. About 0.04–0.05 B-WER points per retrieval-recall point are available, so the retrieval
gains are below transcript-level resolution.

**Synthetic density study (Fig. 3).** 720 test passages per engine: 90 independent texts for each
entity count (3, 5, 8, 12) and structure (star, chain, clique), rendered twice with two voices;
2,000-entity catalogs with 20 decoy components; query speech from Kokoro (the catalog engine) and
from Qwen3-TTS-1.7B-VoiceDesign (a different engine); the two Qwen3-TTS renderings of a text are
averaged. 12-minus-3 contrasts: +9.4 [6.7, 12.3] (Kokoro), +6.7 [4.4, 9.1] (Qwen3-TTS).

## 3. Decoder adapters

All: rank 16, alpha 32, dropout 0.05, attention and MLP projections of every language layer,
audio tower and projector frozen, one epoch, AdamW (weight decay 0.01), cosine schedule with 3 %
warm-up, gradient clipping at 1.0, loss on the transcript tokens only (plus Kimi's audio-stream
term through its official loss). Greedy decoding everywhere.

| adapter | data | rows | condition mix correct / absent / wrong / confusable | lr | examples per step |
|---|---|---|---|---|---|
| `qwen_audio` | LibriSpeech-360, speaker-disjoint | 98,639 | 31 / 41 / 20 / 8 % | 5e-5 | 16 |
| `kimi_audio` | same | 98,639 | same | 5e-5 | 32 |
| `voxtral_librispeech360` | same | 98,639 | same | 1e-4 | 8 |
| `voxtral_offdomain` | Spoken Wikipedia (real and augmented), synthetic Kokoro speech, entity-retrieval renders, VoxPopuli; no LibriSpeech | 27,813 | 44 / 28 / 24 / 4 % | 1e-4 | 8 |

**Conditions** (`casr prepare-adapter-data`): assigned by a stable hash of the utterance id at
30 / 40 / 20 / 10 %, then fall back to `none`/`correct` when the utterance has no rare word or
no phonetic neighbour exists. Correct: up to two rare words of the transcript plus distractors to
five names; wrong: five distractors none of which is spoken; confusable: a correct list where one
distractor is a metaphone or soundex neighbour of a gold word. Rare words are transcript tokens of
at least four letters with at most 20 occurrences in the training transcripts (48,784 terms);
evaluation lists are never read.

**Prompt templates** (`contextual_asr.prompt`), reproduced verbatim from the paper's decodes.
The three backbones do not share one string: Kimi-Audio uses the LibriSpeech-360 template
(instruction, bullet list, return-only line); Voxtral uses the same content with the sentence "The
session vocabulary contains the following proper-name spellings"; Qwen-Audio, which is not a chat
model, receives `Possible spellings: a; b. Use one only if it is spoken.` between the audio tag
and its ASR prefix. Each adapter was trained and evaluated with its backbone's template.

**Wrong lists.** Another utterance's retrieved top-50, chosen by a stable offset so that none of
the recipient's rare words is in it (`casr wrong-lists`; zero accidental overlap on both splits).

## 4. Scoring

LibriSpeech: the official `score.py` of the biasing lists, on hypotheses normalised as above,
never re-implemented. A periodic-repetition guard (`score.guard_repetition_loop`) truncates decoder
loops of at least four copies of an n-gram spanning at least twelve tokens, keeping three copies;
it never consults the reference. ContextASR-Bench: the benchmark's own two scripts, aggregated
like its viewer. Intervals: paired utterance bootstrap, 10,000 resamples.

## 5. Timing

Batch 1 on one H100, 200 test-other utterances (mean 6.8 s), stages timed separately and
summed. Retrieval was timed at frame stride 2; a stride-1 re-timing gave 25.9 ms but did not
reproduce the stored query vectors bit for bit (batch-composition sensitivity of the tower).
