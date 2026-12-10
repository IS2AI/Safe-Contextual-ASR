# Details the letter has no room for

Everything below is fixed in `configs/` or in the code; this page explains the choices.

Where to find details for each part of the letter:

| Letter | Here |
|---|---|
| Sec. II-A and II-C, retriever and adapter training | §1 (retriever), §3 (adapters), `configs/*.json` |
| Sec. II-C, decoder instructions | §3, prompts for the three backbones |
| Supplement to Sec. III-B, decoder list-size sweep | `docs/RESULTS.md` B.1 |
| Sec. III-D, expansion, ContextASR edge coverage, development sweeps | §2 and `docs/RESULTS.md` B.3 |
| End of Sec. III-D, cost | §5 and `docs/RESULTS.md` B.2 |

## 0. The method in formulas

Frozen encoder `f`, catalog head `g_b`, query head `g_q`, both heads projecting to unit-normalised
vectors of dimension d = 1024, M = 32 query slots.

- Offline catalog: `v_e = g_b(f(TTS(e)))`; an entity with several rendered names gets the mean of
  its vectors, re-normalised.
- Acoustic query: `Q(x) = g_q(f(x)) ∈ R^{M×d}`, each slot a softmax-weighted pooling of the frames.
- Score: `s(x, e) = max_j <q_j(x), v_e>` (cosine, since both sides are unit vectors); every
  eligible entry is scored (the whole catalog, or the official N-entry pool on LibriSpeech).
- Retriever objective: `L = L_x→e + 0.5 L_e→x + 0.01 L_div + 2 L_dist` (§1).
- Graph confidence: `conf(n) = exp(max{−20, (s(x, n) − s_max) / τ})`, τ = 0.05.
- Coherence: `c(e) = Σ_{n ∈ L_N1 ∩ N(e), n ≠ e} conf(n) / sqrt(d_e d_n)`, `d_e = max(1, deg e)`.
- Fusion: `r(e) = z(s(x, e)) + w z(c(e))`, w = 0.25, z the list-wise z-score (zero for a constant
  vector); the k = 10 highest `r` form the final list; entries outside the acoustic top-N1 are
  unreachable for this stage.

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
`z(s) + 0.25 z(c)` over the acoustic top-500. Table IV evaluates the top 10 names. The synthetic
decoding experiment passes the top 50 to Voxtral. Depth (500) and weight (0.25) were
selected on the 49-utterance development stratum and frozen. The z-score of a constant vector is
zero, so a list without any edge keeps its acoustic order.

The shuffled control permutes entity labels across a fixed graph, preserving its topology and
overall degree distribution. Table IV uses seed 20260820 for the held-out comparison and
20260831 for the replication. In the synthetic study, the random-pairing control places
unrelated entities in the same passage. The oracle graph uses the test entities' own
neighbourhoods to estimate the headroom available with a better-focused graph.

Searched and rejected: breadth-first candidate expansion from confident seeds (780 configurations
on the development set; best held-out +0.55 [−2.23, 3.29] vs plain, +0.83 vs shuffled;
the paper-draft expansion setting on the replication set 30.3 → 30.6, +0.3 [−1.5, 2.1]). On
ContextASR-Bench only 4.8 % of catalog entities have usable Wikidata edges and expansion has no
resolved effect. The dense stratum (at least three entities per utterance) has 152 utterances,
49 for development and 103 held out; recall on it rises from 43 % at top-50 to 61 % at top-500 and 1,536 reranker variants (dev winner fails held-out; the frozen setting is at
or near the optimum).

Transcript level: decoding the exact reranked lists changes B-WER by 0.00 [0.00, 0.00] on the
held-out stratum and −0.11 [−0.47, +0.22] on the replication set; oracle lists give −1.38 and
−1.19. About 0.04–0.05 B-WER points per retrieval-recall point are available, so the retrieval
gains are below transcript-level resolution.

**Synthetic density study (Fig. 2).** 720 test passages per engine: 90 independent texts for each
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

**Table II training lists.** Use `casr prepare-adapter-data --paper-recipe LoRA-M` or
`--paper-recipe LoRA-C`. Both recipes derive 48,784 rare terms from all 104,014
train-clean-360 transcripts and hold out the same development speakers, leaving 98,639 training
utterances. Eligible words contain at least four characters, occur at most 20 times and pass
the stopword filter. Each nonempty list has 20–80 names, with its size and order fixed by the
utterance ID. Correct lists contain up to two spoken rare words plus distractors. Wrong lists
exclude transcript words. Confusable lists include a phonetic neighbor of a spoken rare word.

LoRA-M initially assigns absent / correct / wrong / confusable lists in a 30 / 40 / 20 / 10
ratio. Missing rare words or phonetic neighbors change the realized mix to the values above.
LoRA-C supplies correct lists for 76,697 training utterances and no list for the other 21,942.
Without `--paper-recipe`, the preparation command uses five names and all speakers.

**Prompt templates** (`contextual_asr.prompt`), reproduced verbatim from the paper's decodes.
The three backbones share one content (an instruction to transcribe, the candidate spellings, a
return-only line) in three renderings; each adapter was trained and evaluated with its backbone's
rendering. With two candidates `Fauchelevent` and `Bouchon`:

Kimi-Audio (also the text of the LibriSpeech-360 training data of every backbone):

```
Transcribe the audio in full. Return the complete spoken sentence exactly, with natural punctuation.

If — and only if — a word you hear matches one of these names or rare terms, use its exact spelling. If an item below was not spoken, do not add it. When unsure, transcribe the word the way it sounds.
- Fauchelevent
- Bouchon

Return only the complete transcript, nothing else.
```

Voxtral (text part of the user turn; the audio is the other part):

```
Transcribe the audio in full. Return the complete spoken sentence exactly, with natural punctuation.

The session vocabulary contains the following proper-name spellings. If — and only if — a word you hear matches one of them, use its exact spelling. If a name below was not spoken, do not add it. When unsure, transcribe the word the way it sounds.
- Fauchelevent
- Bouchon

Return only the complete transcript, nothing else.
```

Qwen-Audio (base model, not a chat model; one source string, the ASR task prefix follows):

```
<audio>{path}</audio>Possible spellings: Fauchelevent; Bouchon. Use one only if it is spoken. <|startoftranscript|><|en|><|transcribe|><|en|><|notimestamps|><|wo_itn|>
```

Without a list, Kimi and Voxtral receive the first and last sentences only, and Qwen-Audio the
audio tag and the prefix. ContextASR-Bench decodes use the benchmark's own prompt family
(`contextasr_prompt`: "Transcribe the English audio to text.", optionally the domain sentence and
"It may contain the following words or phrases: …").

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
