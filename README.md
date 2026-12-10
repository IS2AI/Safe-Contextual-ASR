# Contextual ASR: context-robust biasing for speech LLMs

Code, weights and data recipes for **Context-Robust Biasing for Speech LLMs with Acoustic
Entity Retrieval**.

[Paper (PDF)](docs/paper.pdf) · [Model weights, catalog and graph](https://huggingface.co/issai/Safe-Contextual-ASR)

A speech LLM can be biased toward names and rare words written into its prompt, but only if the
right terms are selected from a large catalog and a wrong or missing list does not damage the
transcript. This package does both:

1. **Acoustic entity retrieval.** Every catalog name is rendered once with text-to-speech and
   encoded by the frozen audio tower of Qwen-Audio plus a small learned head into one vector. An
   utterance is encoded into 32 query vectors; each catalog entry is scored by its best-matching
   slot and the catalog is searched exactly. A name list is all you need for your own catalog.
2. **Optional knowledge-graph reranking.** The acoustic top-500 is reordered by the mutual
   coherence of candidates in a public one-hop Wikidata graph.
3. **Context-robust decoding.** The selected names go into the prompt of a speech LLM
   (Qwen-Audio, Voxtral-Small-24B, or Kimi-Audio-7B-Instruct) that also receives the audio. A
   rank-16 LoRA adapter learns from correct, absent, wrong and confusable lists. Decoding uses
   a single greedy pass.

On the official LibriSpeech biasing protocol with 2,000 candidates, Voxtral reaches biased-word
error rates (B-WER) of 1.04% on test-clean and 2.88% on test-other. Across three speech LLMs,
retrieved lists reduce test-other B-WER by 64–82% relative to the same mixed-list adapter
without a list. A wrong list raises B-WER by at most 0.33 percentage points over no-list decoding.
With no list, adaptation raises overall word error rate by at most 0.18 points over the base model.

On 103 held-out Spoken Wikipedia utterances containing at least three entities each, graph
reranking raises per-mention Recall@10 from 25.4% to 28.7% (+3.3 points).
[Tables, confidence intervals and reproduction commands](docs/RESULTS.md)

## Install

```bash
git clone https://github.com/IS2AI/Safe-Contextual-ASR.git && cd Safe-Contextual-ASR
python -m venv .venv && source .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124   # the CUDA build your driver supports (nvidia-smi); see pytorch.org
pip install -e ".[speech,tts,dev]"          # add ,train for training the heads and adapters
pytest -q tests                              # CPU tests, a few seconds
bash scripts/download_models.sh              # backbones from their model cards; our weights, catalog and graph from huggingface.co/issai/Safe-Contextual-ASR
```

Python 3.10+, PyTorch 2.2+ (install it first, from the wheel index matching your CUDA driver: a plain `pip install torch` picks the newest CUDA build, which an older driver rejects at run time), CUDA for anything that touches a model. The backbones come from
their own model cards (Qwen/Qwen-Audio, mistralai/Voxtral-Small-24B-2507,
moonshotai/Kimi-Audio-7B-Instruct, plus a clone of the Kimi-Audio repository); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for licences. Kimi-Audio's inference code
requires `flash-attn`, which needs a CUDA build matching your PyTorch: `pip install -e ".[kimi]"`
(or a prebuilt wheel from the flash-attention releases) before using `--backbone kimi_audio`.
Kimi-Audio's model code also predates Transformers 4.50; the runtime applies the two
small compatibility fixes it needs (rotary-embedding indexing, generation mixin) automatically.

## Use it on your own audio and names

```bash
# 1. names.jsonl: one line per entry, {"entity_id": "...", "name": "..."}
casr render        --names names.jsonl --output my_catalog
casr build-catalog --renders my_catalog/renders.jsonl --output my_catalog \
                   --checkpoint checkpoints/retriever_entity.pt --qwen-audio models/Qwen-Audio
# 2. utterances.jsonl: {"example_id": "...", "audio_path": "..."} per line
casr extract-features --manifest utterances.jsonl --output features/utterances --qwen-audio models/Qwen-Audio
casr retrieve --query-features features/utterances --catalog my_catalog \
              --checkpoint checkpoints/retriever_entity.pt --output runs/retrieval --top-k 50
# 3. decode with the names in the prompt
casr decode --backbone voxtral --model mistralai/Voxtral-Small-24B-2507 --adapter checkpoints/adapters/voxtral_offdomain \
            --manifest utterances.jsonl --retrieval runs/retrieval/retrieval.jsonl --top-k 10 --output runs/decode
```

`runs/decode/results.jsonl` holds one transcript per utterance. Add `casr rerank` between
retrieval and decoding when your entries have Wikidata ids (`casr fetch-graph` builds the
graph). Use `checkpoints/retriever_librispeech.pt` for LibriSpeech-style rare words and
`retriever_entity.pt` for named entities.

## Reproduce the paper

```bash
bash scripts/reproduce_small.sh     # 30 min on one GPU: retrieval, one decode cell, the graph rerank; pass/fail with tolerances
bash scripts/reproduce_paper.sh     # Tables I–II, the test-other list-size sweep and the held-out Table IV row
```

Data: LibriSpeech test sets (OpenSLR 12), the official biasing lists
(github.com/facebookresearch/fbai-speech), the released catalog vectors, and, for the transfer
rows, ContextASR-Bench. [docs/DATA.md](docs/DATA.md) gives every download, layout and
checksum. Nothing is redistributed that its licence does not allow.

## Train your own

```bash
casr prepare-adapter-data --parquet-dir data/librispeech/train.clean.360 --paper-recipe LoRA-M --output data/adapter_ls360
casr train-adapter --backbone voxtral --manifest data/adapter_ls360/train.jsonl \
                   --model mistralai/Voxtral-Small-24B-2507 --config configs/adapter_voxtral.json --output runs/adapter_voxtral

casr prepare-retriever-data --parquet train_clean_100=... train_clean_360=... train_other_500=... \
                            --rare-words lists/words/all_rare_words.txt --renders catalog/renders.jsonl --output data/retriever
casr extract-features --manifest data/retriever/query_manifest.jsonl --output features/queries --qwen-audio models/Qwen-Audio
casr extract-features --manifest data/retriever/entry_manifest.jsonl --output features/entries --qwen-audio models/Qwen-Audio --max-tokens 128
casr train-retriever --query-features features/queries --entry-features features/entries \
                     --config configs/retriever_librispeech.json --init-checkpoint checkpoints/retriever_librispeech_pilot16.pt --output runs/retriever
```

For the correct-list comparison, use `--paper-recipe LoRA-C` and a separate output directory.
Both recipes use the same 98,639 training utterances. For Kimi, run `casr kimi-data` on the
chosen manifest before `casr train-adapter`. To include LoRA-C in the Table II reproduction,
set `LORA_C_DIR` to the directory containing the three training outputs
(`qwen_audio/adapter`, `kimi_audio/adapter`, `voxtral/adapter`). Training settings and prompts
are in [docs/DETAILS.md](docs/DETAILS.md).

## What the letter leaves to this repository

- **Training settings** of the retriever heads and the four adapters: [docs/DETAILS.md](docs/DETAILS.md) §1 and §3, `configs/`.
- **Prompt templates, verbatim**, one rendering per backbone: [docs/DETAILS.md](docs/DETAILS.md) §3 and `contextual_asr/prompt.py`.
- **Decoder list size** (k = 5 … 120, B-WER and prompt tokens per backbone): [docs/RESULTS.md](docs/RESULTS.md) B.1, figure and data in `docs/figures/`.
- **Timing and memory** per stage: [docs/RESULTS.md](docs/RESULTS.md) B.2, [docs/DETAILS.md](docs/DETAILS.md) §5.
- **Graph reranking beyond Table IV**: transcript-level effect, candidate expansion, ContextASR edge coverage, development sweeps: [docs/RESULTS.md](docs/RESULTS.md) B.3, [docs/DETAILS.md](docs/DETAILS.md) §2.
- **ContextASR-Bench in full** (four conditions, WER and NE-WER) and the Earnings-22 and Spoken Wikipedia details behind Table III: [docs/RESULTS.md](docs/RESULTS.md).
- **The catalog** is released as encoded vectors plus entries (`checkpoints/librispeech_catalog`), not as audio; `casr render` regenerates the Kokoro renderings from the name list.

## Hardware and cost

| Stage | Where | Cost |
|---|---|---|
| Catalog rendering + encoding | GPU | about 0.6 s per name on one H100 (TTS dominates) |
| Retrieval, batch 1 | GPU (search also runs on CPU) | 26 ms per utterance: tower 24.5, head 0.7, exact search over 209k entries 0.7 |
| Graph rerank | CPU | about 1 ms per utterance |
| Decoding, top-10 list, batch 1 | GPU | 1.2–1.5 s per utterance; peak memory 16 GiB (Qwen-Audio), 22 GiB (Kimi-Audio), 46 GiB (Voxtral-Small) |
| Adapter training | GPU | 12 h (Voxtral) on one H100 for 98,639 utterances; 4 h (Kimi, 4 GPUs); 6 h (Qwen-Audio) |
| Retriever head training | GPU | 5 epochs over 243k utterances in about 3 h once features are extracted |

## Layout

```
contextual_asr/   the package: features, retriever, catalog, search, rerank, graph, prompt, decode/, score, data/, train/, benchmarks/
configs/          pinned hyperparameters of the released heads and adapters
scripts/          download_models.sh, reproduce_small.sh, reproduce_paper.sh
docs/             RESULTS.md (letter tables + repository-only results, with commands), DETAILS.md, DATA.md, figures/
tests/            CPU unit tests
```

## Citation

See [CITATION.cff](CITATION.cff). Code is Apache-2.0; weights follow the licence of their
backbone (see THIRD_PARTY_NOTICES.md).
