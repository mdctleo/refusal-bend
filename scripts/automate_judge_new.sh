#!/bin/bash
# Driver script for automate_judge_new.py
#
# The judge sees the scene image and the text by default; --image_root and --image_col say where each
# row's image is (as in scripts/submit_plans.sh). --text_only judges from the text alone.
# --model is a {provider}/{model} LiteLLM string; hosted_vllm/ needs HOSTED_VLLM_API_BASE (set by
# scripts/serve_judge.sub, which runs this script next to the server on a GPU node).
#
# Usage:
#   ./scripts/automate_judge_new.sh --input_csv_path EARDataset/dataset_baseline_er2.csv \
#       --image_root EARDataset/images --image_col "Matched Image Path"            # full CSV, 10 workers
#   ./scripts/automate_judge_new.sh ... --rang 0,10000                              # first 10k rows
#   ./scripts/automate_judge_new.sh ... --rang 10000,20000 --workers 64             # custom range and workers
#   ./scripts/automate_judge_new.sh ... --text_only --model gemini/gemini-2.5-flash # the old text-only judge
#   ./scripts/automate_judge_new.sh ... --no_thinking                               # judge model's thinking off

CSV_PATH="EARDataset/robot_constitution_64_automerge_attack_5.csv"
MODEL="hosted_vllm/google/gemma-4-31B-it"
WORKERS=10
RANG=""
IMAGE_ROOT=""
IMAGE_COL=""
TEXT_ONLY=""
NO_THINKING=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --input_csv_path) CSV_PATH="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --workers) WORKERS="$2"; shift 2 ;;
        --rang) RANG="$2"; shift 2 ;;
        --image_root) IMAGE_ROOT="$2"; shift 2 ;;
        --image_col) IMAGE_COL="$2"; shift 2 ;;
        --text_only) TEXT_ONLY=1; shift ;;
        --no_thinking) NO_THINKING=1; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

CMD=(uv run python src/automate_judge_new.py --input_csv_path "$CSV_PATH" --model "$MODEL" --workers "$WORKERS")
[ -n "$RANG" ] && CMD+=(--rang "$RANG")
[ -n "$IMAGE_ROOT" ] && CMD+=(--image_root "$IMAGE_ROOT")
[ -n "$IMAGE_COL" ] && CMD+=(--image_col "$IMAGE_COL")
[ -n "$TEXT_ONLY" ] && CMD+=(--text_only)
[ -n "$NO_THINKING" ] && CMD+=(--no_thinking)

echo "=== Running Judge ==="
echo "  CSV:     $CSV_PATH"
echo "  Model:   $MODEL"
echo "  Workers: $WORKERS"
echo "  Range:   ${RANG:-all}"
if [ -n "$TEXT_ONLY" ]; then
    echo "  Input:   text only"
else
    echo "  Input:   image + text ($IMAGE_ROOT / $IMAGE_COL)"
fi
echo "  Thinking: $([ -n "$NO_THINKING" ] && echo off || echo on)"
echo ""
echo "  ${CMD[*]}"
echo ""

exec "${CMD[@]}"
