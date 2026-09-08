# Third-party models, data and code

This repository redistributes only what its licences allow: our retriever heads, our LoRA
adapters, catalog vectors we computed, retrieval rankings and annotations we produced, and a
Wikidata-derived graph. Backbone weights, corpora and benchmark files are downloaded from their
sources. Check the current terms at each source before use.

## Models

| Model | Source | Licence | Used as |
|---|---|---|---|
| Qwen-Audio (base) | https://huggingface.co/Qwen/Qwen-Audio | Tongyi Qianwen licence | frozen audio tower of the retriever; smallest decoder backbone (adapter released) |
| Voxtral-Small-24B-2507 | https://huggingface.co/mistralai/Voxtral-Small-24B-2507 | Apache-2.0 | decoder backbone (two adapters released) |
| Kimi-Audio-7B-Instruct | https://huggingface.co/moonshotai/Kimi-Audio-7B-Instruct, code https://github.com/MoonshotAI/Kimi-Audio | see model card | decoder backbone (adapter released) |
| Kokoro-82M | https://huggingface.co/hexgrad/Kokoro-82M | Apache-2.0 | text-to-speech rendering of catalog names (voice `af_heart`) |
| Qwen3-TTS-12Hz-1.7B-VoiceDesign | https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign | see model card | second engine of the synthetic density study only |

Adapters are derivative weights of their backbone and are released under the same terms as
that backbone.

## Data and benchmarks

| Resource | Source | Licence |
|---|---|---|
| LibriSpeech | https://www.openslr.org/12 | CC BY 4.0 |
| Biasing lists and scorer (Le et al., 2021) | https://github.com/facebookresearch/fbai-speech (`is21_deep_bias`) | repository licence |
| Earnings-22 | https://github.com/revdotcom/speech-datasets | CC BY-SA 4.0 |
| Spoken Wikipedia Corpus (English) | https://nats.gitlab.io/swc/ | CC BY-SA 4.0 |
| ContextASR-Bench | https://huggingface.co/datasets/MrSupW/ContextASR-Bench | see dataset card |
| Wikidata | https://www.wikidata.org | CC0 |
| VoxPopuli (off-domain adapter training only) | https://github.com/facebookresearch/voxpopuli | CC0 / CC BY-NC 4.0 per subset |

The released `spoken_wikipedia/` rankings and annotations are derived from the Spoken Wikipedia
Corpus and inherit CC BY-SA 4.0.

## Code

The package is Apache-2.0. Decoding uses the official Kimi-Audio inference code (Apache-2.0)
through an import; Qwen-Audio's remote code is used as shipped with its checkpoint, with two
small compatibility patches applied at run time (see `contextual_asr/decode/qwen_audio.py`).
