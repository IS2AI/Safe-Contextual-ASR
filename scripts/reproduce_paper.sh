#!/usr/bin/env bash
# Run Tables I–II on LibriSpeech, the test-other list-size sweep, and the held-out row of Table IV.
# Set BACKBONES to a subset to shorten the run. For the Table II LoRA-C rows, supply the three
# training output directories under LORA_C_DIR (see README). Timing and transfer data are in docs/RESULTS.md.
set -euo pipefail
cd "$(dirname "$0")/.."
LISTS="${LISTS:-data/is21_deep_bias}"; AUDIO="${AUDIO:-data/LibriSpeech}"
QWEN="${QWEN:-models/Qwen-Audio}"; VOXTRAL="${VOXTRAL:-models/Voxtral-Small-24B-2507}"
KIMI="${KIMI:-models/Kimi-Audio-7B-Instruct}"; KIMI_SOURCE="${KIMI_SOURCE:-models/Kimi-Audio}"
CKPT="${CKPT:-checkpoints}"; OUT="${OUT:-runs/paper}"; DEVICE="${DEVICE:-cuda:0}"
PY="${PYTHON:-python}"   # the interpreter of the environment where casr is installed
BACKBONES="${BACKBONES:-qwen_audio kimi_audio voxtral}"
mkdir -p "$OUT"

model_of()   { case "$1" in qwen_audio) echo "$QWEN";; kimi_audio) echo "$KIMI";; voxtral) echo "$VOXTRAL";; esac; }
adapter_of() { case "$1" in qwen_audio) echo "$CKPT/adapters/qwen_audio";; kimi_audio) echo "$CKPT/adapters/kimi_audio";; voxtral) echo "$CKPT/adapters/voxtral_librispeech360";; esac; }
extra_of()   { case "$1" in kimi_audio) echo "--kimi-source $KIMI_SOURCE --max-new-tokens 256";; qwen_audio) echo "--max-new-tokens 128";; voxtral) echo "--batch-size 4";; esac; }
score() {
  local output=$1 split=$2 size=$3
  shift 3
  casr score --results "$output/results.jsonl" --scorer "$LISTS/score.py" --reference "$LISTS/ref/$split.biasing_$size.tsv" --output "$output" "$@" >/dev/null
  "$PY" - "$output/score.json" <<'EOF'
import json, sys
with open(sys.argv[1]) as f:
    metrics = json.load(f)
print("  " + "  ".join(f"{k} {metrics[k]['error_rate_percent']:.2f}" for k in ("WER", "U-WER", "B-WER")))
if "unspoken_list_words" in metrics:
    print("  #Halluc.", metrics["unspoken_list_words"])
EOF
}

echo "== manifests and query features"
casr prepare-librispeech --lists "$LISTS" --audio-root "$AUDIO" --output "$OUT/manifests" >/dev/null
for split in test-clean test-other; do
  [ -f "$OUT/features_$split/summary.json" ] || casr extract-features --manifest "$OUT/manifests/${split}_n2000.jsonl" --output "$OUT/features_$split" --qwen-audio "$QWEN" --device "$DEVICE"
done

echo "== Table I retrieval: BiasRecall@50 expected tc 99.9/99.6/99.2/98.9, to 99.8/99.1/98.5/97.9 (N=100/500/1000/2000)"
for split in test-clean test-other; do for n in 100 500 1000 2000; do
  casr retrieve --query-features "$OUT/features_$split" --manifest "$OUT/manifests/${split}_n$n.jsonl" --catalog "$CKPT/librispeech_catalog" \
                --checkpoint "$CKPT/retriever_librispeech.pt" --output "$OUT/retrieval_${split}_n$n" --top-k 50 --pools --device "$DEVICE" --queries-cache "$OUT/queries_$split.npy" >/dev/null
  $PY -c "import json;print('  $split N=$n BiasRecall@50 %.4f' % json.load(open('$OUT/retrieval_${split}_n$n/summary.json'))['metrics']['$split']['BiasRecall@50'])"
done; done

echo "== Table I decodes, retrieved top-50 (expected B-WER: Qwen tc 1.86/2.12/2.33/2.26 to 5.50/6.04/6.36/6.64; Kimi tc 1.23/1.35/1.58/1.61 to 2.82/3.33/3.72/4.21; Voxtral tc 0.64/0.71/0.97/1.04 to 1.93/2.47/2.82/2.88)"
for b in $BACKBONES; do for split in test-clean test-other; do for n in 100 500 1000 2000; do
  d="$OUT/decode_${b}_${split}_n$n"
  casr decode --backbone "$b" --model "$(model_of $b)" --adapter "$(adapter_of $b)" --manifest "$OUT/manifests/${split}_n$n.jsonl" \
              --retrieval "$OUT/retrieval_${split}_n$n/retrieval.jsonl" --top-k 50 --output "$d" --device "$DEVICE" $(extra_of $b) >/dev/null
  echo "$b $split N=$n"; score "$d" "$split" "$n"
done; done; done

echo "== Table II: base, LoRA-M and LoRA-C (see docs/RESULTS.md for all nine rows)"
for split in test-clean test-other; do
  casr wrong-lists --manifest "$OUT/manifests/${split}_n2000.jsonl" --retrieval "$OUT/retrieval_${split}_n2000/retrieval.jsonl" --output "$OUT/wrong_${split}.jsonl" >/dev/null
done
for b in $BACKBONES; do
  recipes=(base LoRA-M)
  if [[ -n "${LORA_C_DIR:-}" ]]; then
    if [[ ! -f "$LORA_C_DIR/$b/adapter/adapter_config.json" ]]; then
      echo "Missing LoRA-C adapter for $b under $LORA_C_DIR/$b/adapter" >&2
      exit 1
    fi
    recipes+=(LoRA-C)
  else
    echo "Skipping the $b LoRA-C row. Set LORA_C_DIR to the training outputs to include it."
  fi
  for recipe in "${recipes[@]}"; do
    adapter=()
    case "$recipe" in
      LoRA-M) adapter=(--adapter "$(adapter_of "$b")") ;;
      LoRA-C) adapter=(--adapter "$LORA_C_DIR/$b/adapter") ;;
    esac
    for split in test-clean test-other; do
      conditions=(none)
      if [[ "$split" == test-other || "$recipe" == LoRA-M ]]; then conditions+=(retrieved wrong); fi
      for condition in "${conditions[@]}"; do
        d="$OUT/table2_${b}_${recipe}_${split}_${condition}"
        retrieval=()
        case "$condition" in
          retrieved) retrieval=(--retrieval "$OUT/retrieval_${split}_n2000/retrieval.jsonl") ;;
          wrong) retrieval=(--retrieval "$OUT/wrong_${split}.jsonl") ;;
        esac
        if [[ "$recipe" == LoRA-M && "$condition" == retrieved ]]; then
          d="$OUT/decode_${b}_${split}_n2000"  # Already decoded for Table I.
        else
          if [[ "$recipe" == LoRA-M ]]; then d="$OUT/decode_${b}_${split}_${condition}"; fi
          casr decode --backbone "$b" --model "$(model_of "$b")" "${adapter[@]}" --manifest "$OUT/manifests/${split}_n2000.jsonl" \
                      "${retrieval[@]}" --top-k 50 --output "$d" --device "$DEVICE" $(extra_of "$b") >/dev/null
        fi
        echo "$b $recipe $split $condition"
        score "$d" "$split" 2000 --count-list-words
      done
    done
  done
done

echo "== List-size sweep, test-other (docs/RESULTS.md B.1; expected Kimi B-WER 4.22 at k=10, 4.21 at k=50)"
sweep="$OUT/sweep_test-other_top120"
casr retrieve --query-features "$OUT/features_test-other" --manifest "$OUT/manifests/test-other_n2000.jsonl" \
              --catalog "$CKPT/librispeech_catalog" --checkpoint "$CKPT/retriever_librispeech.pt" --output "$sweep" \
              --top-k 120 --pools --device "$DEVICE" --queries-cache "$OUT/queries_test-other.npy" >/dev/null
for b in $BACKBONES; do
  adapter=$(adapter_of "$b")
  if [[ "$b" == voxtral ]]; then adapter="$CKPT/adapters/voxtral_offdomain"; fi
  for k in 0 5 10 20 30 50 80 120; do
    d="$sweep/decode_${b}_k$k"
    casr decode --backbone "$b" --model "$(model_of "$b")" --adapter "$adapter" --manifest "$OUT/manifests/test-other_n2000.jsonl" \
                --retrieval "$sweep/retrieval.jsonl" --top-k "$k" --output "$d" --device "$DEVICE" $(extra_of "$b") >/dev/null
    echo "$b k=$k"
    score "$d" test-other 2000
  done
done

echo "== Table IV: graph rerank (expected held-out per-mention Recall@10 25.41 / 28.73 / 25.14)"
casr rerank --retrieval "$CKPT/spoken_wikipedia/retrieval_top500.jsonl" --graph "$CKPT/spoken_wikipedia/wikidata_neighbors.jsonl" --output "$OUT/swc_real.jsonl" --n1 500 --top-k 10 >/dev/null
casr rerank --retrieval "$CKPT/spoken_wikipedia/retrieval_top500.jsonl" --graph "$CKPT/spoken_wikipedia/wikidata_neighbors.jsonl" --output "$OUT/swc_shuffled.jsonl" --n1 500 --top-k 10 --shuffled >/dev/null
$PY - "$CKPT" "$OUT" <<'EOF'
import json, sys
from contextual_asr.rerank import paired_bootstrap, per_mention_recall
ckpt, out = sys.argv[1:3]
ann = {json.loads(l)["example_id"]: json.loads(l) for l in open(f"{ckpt}/spoken_wikipedia/annotations.jsonl")}
load = lambda p: {json.loads(l)["example_id"]: json.loads(l) for l in open(p)}
arms = {"plain": load(f"{ckpt}/spoken_wikipedia/retrieval_top500.jsonl"), "real": load(f"{out}/swc_real.jsonl"), "shuffled": load(f"{out}/swc_shuffled.jsonl")}
held = [e for e, a in ann.items() if a["split"] == "test" and a["entity_count"] >= 3]
golds = [[{g} for g in ann[e]["gold_entity_ids"]] for e in held]
rep = {k: per_mention_recall([[c["entity_id"] for c in v[e]["candidates"]] for e in held], golds, 10) for k, v in arms.items()}
print("  held-out Recall@10 plain/real/shuffled: %.2f / %.2f / %.2f" % tuple(rep[k]["recall_percent"] for k in ("plain", "real", "shuffled")))
print("  real - plain:", paired_bootstrap(rep["plain"]["per_row"], rep["real"]["per_row"])["ci95_pp"], " real - shuffled:", paired_bootstrap(rep["shuffled"]["per_row"], rep["real"]["per_row"])["ci95_pp"])
EOF

echo "== Timing (docs/RESULTS.md B.2): per-utterance decode seconds are in each results.jsonl ('seconds'); retrieval timing in retrieval summaries"
echo "== Table III (ContextASR): casr contextasr --stage run ... then --stage pack; see docs/RESULTS.md"
echo "done"
