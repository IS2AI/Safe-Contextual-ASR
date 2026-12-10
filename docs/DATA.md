# Data: what to download, where to put it, how to check it

Nothing here is redistributed. Paths below are the defaults of `scripts/reproduce_*.sh`; every
command takes them as arguments if you keep data elsewhere.

## LibriSpeech test sets (Tables I, II; list-size sweep and timings of docs/RESULTS.md Part B)

```
data/LibriSpeech/test-clean/<speaker>/<chapter>/<utt>.flac     2,620 utterances
data/LibriSpeech/test-other/<speaker>/<chapter>/<utt>.flac     2,939 utterances
```
Source: https://www.openslr.org/12 (`test-clean.tar.gz`, `test-other.tar.gz`), extracted so that
the `LibriSpeech/` directory of each archive becomes `data/LibriSpeech/`. MD5 of the archives as
published by OpenSLR: test-clean `32fa31d27d2e1cad72775fee3f4849a9`, test-other
`fb5a50374b501bb3bac4815ee91d3135`.

## Biasing lists and scorer (Le et al., 2021)

```
data/is21_deep_bias/ref/<split>.biasing_<N>.tsv     N in 100, 500, 1000, 2000
data/is21_deep_bias/words/all_rare_words.txt        209,291 rare words
data/is21_deep_bias/score.py                        the official scorer (WER, U-WER, B-WER)
```
Source: `git clone https://github.com/facebookresearch/fbai-speech` and copy or link
`is21_deep_bias/`. `casr prepare-librispeech` turns the lists into manifests and the catalog
name list (209,361 entries after normalisation, identical to the released catalog).

## Released catalog, heads, adapters, graph (all from the hub, via `scripts/download_models.sh`)

```
checkpoints/retriever_librispeech.pt         LibriSpeech head (32 slots, epoch 5)      59 MB
checkpoints/retriever_entity.pt              entity head for the other corpora           59 MB
checkpoints/retriever_librispeech_pilot16.pt 16-slot pilot the LibriSpeech head starts from
checkpoints/librispeech_catalog/             vectors.npy (209,361 x 1024, float16) + entries.jsonl   445 MB
checkpoints/adapters/{qwen_audio,kimi_audio,voxtral_offdomain,voxtral_librispeech360}/   PEFT adapters
checkpoints/spoken_wikipedia/                retrieval_top500.jsonl, annotations.jsonl, wikidata_neighbors.jsonl (Table IV)
```
`entries.jsonl` carries `entity_id`, `term` (normalised spelling used to bridge external lists)
and `name`. Rebuilding the catalog from scratch needs the 209,361 renderings (`casr render`,
about 35 GPU-hours with Kokoro) and is not needed for any table.

## ContextASR-Bench (Table III row)

```
data/contextasr_bench/ContextASR-Speech_English.jsonl
data/contextasr_bench/audio/ContextASR-Speech/English/*.wav
data/contextasr_bench/code/evaluation/{prepare_asr_result_for_metrics.py,calculate_metrics.py,...}
```
Source: https://huggingface.co/datasets/MrSupW/ContextASR-Bench (data) and the benchmark's
repository for `code/evaluation`. 15,326 Speech-EN utterances; the scoring code is invoked as is.

## Earnings-22 and Spoken Wikipedia (Table III rows, Table IV, Fig. 2)

The released rankings and annotations in `checkpoints/spoken_wikipedia/` cover the original
450 utterances. The Table IV step in `reproduce_paper.sh` selects the 103 held-out entity-dense
utterances and reproduces the acoustic, real-graph and shuffled-graph scores. The shorter
`reproduce_small.sh` checks the acoustic and real-graph scores.
The 97-utterance replication uses a separate evaluation set. Re-running acoustic retrieval on
the original 450 needs the Spoken Wikipedia Corpus English 2.0 (https://nats.gitlab.io/swc/,
CC BY-SA). The segment identifiers in `annotations.jsonl` encode the article and segment.
Earnings-22 (https://github.com/revdotcom/speech-datasets, CC BY-SA): the 771-utterance test
manifest and the per-session catalogs behind the Table III row are derived session lists whose
redistribution is still being checked. Reproducing that row requires those lists in addition to
the Hub files. `docs/DETAILS.md` describes how the sessions and
catalogs were built.

## Training data

* Adapters (matched recipe): LibriSpeech train-clean-360 as Parquet
  (the `openslr/librispeech_asr` dataset on the hub, or the OpenSLR archive converted with
  `datasets`), 104,014 rows; `casr prepare-adapter-data` writes 98,639
  usable rows (speaker-disjoint training and validation are handled by the trainer).
* Retriever (LibriSpeech head): train-clean-100, train-clean-360 and train-other-500 as Parquet;
  `casr prepare-retriever-data` keeps the 243,153 utterances that contain at least one rare word
  of the official inventory.
* The off-domain Voxtral adapter and the entity head were trained on corpora of the research
  project (Spoken Wikipedia, Earnings-22 sessions, VoxPopuli, synthetic speech); their weights
  are released and their recipes are described in docs/DETAILS.md, but the corpora are not
  bundled here.
