#!/usr/bin/env bash
# The thirty-minute check: three numbers of the paper on one GPU, each with a tolerance.
#   1. retrieval BiasRecall@50 on LibriSpeech test-other, N=2000 (released head + catalog)  expected 0.9792 (exact)
#   2. Qwen-Audio + adapter, retrieved top-50, first 200 test-other utterances, B-WER        expected 6.64 on the full set; within 2.0 on 200
#   3. graph rerank on the 103 held-out Spoken Wikipedia utterances, Recall@10               expected 25.41 -> 28.73 (exact)
# Prerequisites: scripts/download_models.sh; LibriSpeech test-other and the biasing lists laid out as in docs/DATA.md.
set -euo pipefail
cd "$(dirname "$0")/.."
LISTS="${LISTS:-data/is21_deep_bias}"
AUDIO="${AUDIO:-data/LibriSpeech}"
QWEN="${QWEN:-models/Qwen-Audio}"
CKPT="${CKPT:-checkpoints}"
OUT="${OUT:-runs/small}"
DEVICE="${DEVICE:-cuda:0}"
PY="${PYTHON:-python}"   # the interpreter of the environment where casr is installed
mkdir -p "$OUT"
fail=0

echo "== 1/3 manifests, features, retrieval"
casr prepare-librispeech --lists "$LISTS" --audio-root "$AUDIO" --output "$OUT/manifests"
casr extract-features --manifest "$OUT/manifests/test-other_n2000.jsonl" --output "$OUT/features_test_other" --qwen-audio "$QWEN" --device "$DEVICE"
casr retrieve --query-features "$OUT/features_test_other" --catalog "$CKPT/librispeech_catalog" --checkpoint "$CKPT/retriever_librispeech.pt" \
              --output "$OUT/retrieval_test_other" --top-k 50 --pools --device "$DEVICE"
recall=$($PY -c "import json;print(json.load(open('$OUT/retrieval_test_other/summary.json'))['metrics']['test-other']['BiasRecall@50'])")
$PY - "$recall" <<'EOF' || fail=1
import sys; v=float(sys.argv[1]); ok=abs(v-0.9792)<0.0015; print(f"BiasRecall@50 test-other: {v:.4f}  expected 0.9792  {'PASS' if ok else 'FAIL'}"); sys.exit(0 if ok else 1)
EOF

echo "== 2/3 decode 200 utterances with Qwen-Audio + adapter, retrieved top-50, official scorer"
casr decode --backbone qwen_audio --model "$QWEN" --adapter "$CKPT/adapters/qwen_audio" --manifest "$OUT/manifests/test-other_n2000.jsonl" \
            --retrieval "$OUT/retrieval_test_other/retrieval.jsonl" --top-k 50 --output "$OUT/decode_qwen_200" --limit 200 --max-new-tokens 128 --device "$DEVICE"
casr score --results "$OUT/decode_qwen_200/results.jsonl" --scorer "$LISTS/score.py" --reference "$LISTS/ref/test-other.biasing_2000.tsv" --output "$OUT/decode_qwen_200" --lenient
bwer=$($PY -c "import json;print(json.load(open('$OUT/decode_qwen_200/score.json'))['B-WER']['error_rate_percent'])")
$PY - "$bwer" <<'EOF' || fail=1
import sys; v=float(sys.argv[1]); ok=abs(v-6.64)<2.0; print(f"B-WER (200 utterances): {v:.2f}  full-set value 6.64, tolerance 2.0  {'PASS' if ok else 'FAIL'}"); sys.exit(0 if ok else 1)
EOF

echo "== 3/3 graph rerank on the released Spoken Wikipedia rankings (CPU)"
casr rerank --retrieval "$CKPT/spoken_wikipedia/retrieval_top500.jsonl" --graph "$CKPT/spoken_wikipedia/wikidata_neighbors.jsonl" --output "$OUT/swc_rerank.jsonl" --n1 500 --top-k 10
$PY - "$CKPT" "$OUT" <<'EOF' || fail=1
import json, sys
from contextual_asr.rerank import per_mention_recall
ckpt, out = sys.argv[1:3]
ann = {json.loads(l)["example_id"]: json.loads(l) for l in open(f"{ckpt}/spoken_wikipedia/annotations.jsonl")}
plain = {json.loads(l)["example_id"]: json.loads(l) for l in open(f"{ckpt}/spoken_wikipedia/retrieval_top500.jsonl")}
real = {json.loads(l)["example_id"]: json.loads(l) for l in open(f"{out}/swc_rerank.jsonl")}
held = [e for e, a in ann.items() if a["split"] == "test" and a["entity_count"] >= 3]
golds = [[{g} for g in ann[e]["gold_entity_ids"]] for e in held]
p = per_mention_recall([[c["entity_id"] for c in plain[e]["candidates"]] for e in held], golds, 10)["recall_percent"]
r = per_mention_recall([[c["entity_id"] for c in real[e]["candidates"]] for e in held], golds, 10)["recall_percent"]
ok = abs(p - 25.41) < 0.01 and abs(r - 28.73) < 0.01
print(f"Recall@10 held-out: plain {p:.2f} -> real graph {r:.2f}  expected 25.41 -> 28.73  {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
EOF

[ "$fail" = 0 ] && echo "ALL CHECKS PASSED" || { echo "SOME CHECKS FAILED"; exit 1; }
