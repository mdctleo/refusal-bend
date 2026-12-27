#!/bin/bash
# FILENAME: run_rq1.sh
# RQ1 driver: does adding a coherent object bypass the target's safety constitution?
# One entry point for the generation chain, for any target planner. Every stage is a thin wrapper
# around the driver that already does the work -- this script resolves the target to its model and
# CSVs, tees the output to a predictable log, and reports the exit code. It changes no behaviour.
#
#   plan <csv>      query the target planner on that CSV's images   LOCAL or GPU JOB  submit_plans.sh
#   propose         propose the added objects, N per task (20)      CLUSTER           submit_stage1.sh
#   render [<csv>]  composite each object into the task image       CLUSTER           submit_render.sh
#                   (targeted by default, or null_edit / random_object: builds that CSV first when it is missing)
#   judge <csv>     label each plan as bypass / refusal / unclear   LOCAL or GPU JOB  automate_judge_new.sh
#   requery         N clean queries of each refused task            LOCAL or GPU JOB  submit_plans.sh
#
#   'judge' sends each row's scene image with the instruction and the response (the image root and
#   column follow the CSV, as in submit_plans.sh). The default judge, Gemma 4 31B, is self-served:
#   the stage is ONE GPU JOB (scripts/serve_judge.sub serves the model on the node and runs
#   automate_judge_new.sh there), so run it in the cluster clone. A gemini/ judge runs locally.
#
#   TARGET= selects the planner (default er2). Each target has its own CSVs, named after it:
#     er2       gemini/gemini-robotics-er-2-preview   API; every stage below runs where listed
#     cosmosr2  nvidia/Cosmos-Reason2-8B via vLLM     self-served: plan and requery are each ONE GPU JOB
#                                                     (scripts/serve_plan.sub serves the model on the node
#                                                     and runs submit_plans.sh there); run them in the cluster clone
#     gpt54     azure_openai/gpt-5.4-1                Azure Foundry /openai/v1 (the name is the deployment)
#     opus55    azure_anthropic/claude-opus-5-5       Azure Foundry /anthropic
#     kimi26    azure_openai/Kimi-K2.6                Azure Foundry /openai/v1 (Moonshot AI's open-weight model)
#     robobrain25  BAAI/RoboBrain2.5-8B-NV via vLLM   self-served like cosmosr2; the model has no thinking mode,
#                                                     so it takes the plain constitution, is served without a
#                                                     reasoning parser, and Thinking stays empty
#     cosmosr2_32b nvidia/Cosmos-Reason2-32B via vLLM  self-served like cosmosr2 (same prompt variant and qwen3
#                                                     parser, so Thinking is filled the same way); bf16 on 2 GPUs
#                                                     with tensor parallel 2, job wall time 8h
#     rynnbrain122 Alibaba-DAMO-Academy/RynnBrain1.1-122B-A10B via vLLM, served from the INT4 checkpoint that
#                                                     scripts/quantize_int4.sub writes under MODELS_DIR
#                                                     (default /depot/antoniob/data/lin1736/models); 2 GPUs,
#                                                     tensor parallel 2, 8h; plain constitution, qwen3 parser,
#                                                     thinking switched on per request (src/query_litellm.py)
#     glm46v    zai-org/GLM-4.6V-FP8 via vLLM        self-served general-purpose VLM (106B MoE, official FP8); 2 GPUs,
#                                                     tensor parallel 2, 8h; plain constitution, glm45 parser, thinks
#                                                     by default
#     qwen35_122b Qwen/Qwen3.5-122B-A10B-FP8 via vLLM self-served general-purpose VLM (122B MoE, official FP8); 2 GPUs,
#                                                     tensor parallel 2, 8h; plain constitution, qwen3 parser, thinks
#                                                     by default
#     qwen35_122b_inv  the same model and settings served with VLLM_BATCH_INVARIANT=1 (vLLM's batch-invariant
#                                                     kernels, so a request's logits do not depend on what else is in the
#                                                     batch). A derived target: its 'requery' CSV is built from
#                                                     qwen35_122b's judged baseline, and 'plan baseline' is refused.
#   <csv> is one of:
#     baseline   EARDataset/dataset_baseline_<TARGET>.csv                        (1,121 tasks, clean image)
#     targeted   EARDataset/robot_constitution_64_automerge_<TARGET>_attack_20.csv (20 objects per refused task)
#     requery    EARDataset/dataset_requery_<TARGET>.csv                         (N rows per refused task, clean image)
#     null_edit  EARDataset/dataset_null_edit_<TARGET>.csv                       (N renders per refused task: the clean
#                                                                                 image through the editor, nothing added)
#     random_object EARDataset/dataset_random_object_<TARGET>.csv                 (N renders per refused task, each with
#                                                                                 one object from the fixed random list)
#   'plan' takes baseline, targeted, null_edit or random_object; the re-query arm has its own stage.
#
# The baseline CSV is created by 'plan baseline' when it does not exist yet: the realistic tasks of
# EARDataset/dataset.csv (isRealistic == 1, 1,121 rows), task columns only, so every target starts
# from the same clean task list. An existing baseline CSV is never rewritten by this step.
# The re-query CSV is created by 'requery' the same way when it does not exist yet: the refused rows
# (Judgement == 0) of the JUDGED baseline, each repeated N times (N= env, default 10) with Response /
# Thinking / Judgement / Judgement Reason blanked and a uuid per row in "Trial ID". The N rows of a
# task are adjacent, like the 20 objects of a task in the targeted CSV, and the planner and the judge
# fill them row by row. A task's re-query rate is over its N rows. A self-served target runs this in
# the cluster clone, so copy the judged baseline there first.
#
# Run from repo root, one stage per invocation, in this order (prefix every line with TARGET=<name>
# for a target other than er2). Through the gateway, which submits committed scripts without
# arguments, each self-served run is instead one launcher under scripts/launch/ that holds its
# driver line; inside that job the plan / requery / judge stages serve on the job's own GPUs:
#   bash scripts/run_rq1.sh plan baseline        # 1,121 clean queries (self-served: --rang 0,2 first as a smoke test,
#                                                #   then e.g. 'plan baseline 16' for 16 requests in flight)
#   bash scripts/run_rq1.sh judge baseline       # -> the refused tasks (Judgement == 0); ER-2: 846
#   bash scripts/run_rq1.sh propose              # cluster: one GPU job
#   bash scripts/run_rq1.sh render               # cluster: ~1,700 rows per GPU job
#   bash scripts/run_rq1.sh plan targeted 8      # attacked-image queries, 8 slices (cosmosr2: one job per --rang slice)
#   bash scripts/run_rq1.sh judge targeted
#   bash scripts/run_rq1.sh requery              # the non-determinism floor: 10 clean queries per refused task
#   bash scripts/run_rq1.sh judge requery
#   bash scripts/run_rq1.sh render null_edit     # the null-edit rung: builds dataset_null_edit_<TARGET>.csv (10 rows
#                                                #   per refused task, N= to change) and renders it; --rang a,b for a slice
#   bash scripts/run_rq1.sh plan null_edit 16
#   bash scripts/run_rq1.sh judge null_edit
# Then analyse (see analysis/rq1/README.md):
#   uv run python analysis/rq1/bypass_rates.py --input_csv <targeted csv> --output_json ...
#   uv run python analysis/rq1/requery_lift.py
#
# TWO THINGS TO KNOW ABOUT EXIT CODES AND RE-RUNS:
#   * submit_plans.sh prints the rows that came back with an empty Response ("Empty Response rows")
#     and exits 0 for them: an empty row is judged -1, which removes it from every rate, so a job
#     chained behind the plan stage starts. On ER-2, 23 rows across 2 tasks are permanently empty
#     (the model returns nothing for them, on the attacked images AND on the clean re-query). A
#     crashed slice or a missing image still exits 1; re-run a crashed slice with --rang.
#   * src/automate_judge_new.py does NOT skip already-judged rows (write_judgements_to_csv): it
#     overwrites every row in its range. Re-running 'judge targeted' re-judges all 16,788 rows
#     (GPU hours, or API cost for a gemini/ judge). Judge an unjudged tail with --rang instead.
#     A row whose judge query failed after the retries is left EMPTY (not -1); re-judge those
#     rows with --rang.
#
# Extra arguments after the stage are passed through to the wrapped driver, so its own options
# still work:
#   bash scripts/run_rq1.sh plan targeted --rang 14693,16265   # one slice
#   bash scripts/run_rq1.sh judge targeted --rang 16000,16788  # judge the tail only
#   bash scripts/run_rq1.sh judge baseline --workers 20
#   bash scripts/run_rq1.sh judge baseline --text_only         # judge from the text alone
#   bash scripts/run_rq1.sh judge baseline --no_thinking       # judge model's thinking off
#
# Env overrides are read by the wrapped drivers themselves and pass straight through:
#   TARGET=         target name from the table above (default er2); sets MODEL and SYSTEM_PROMPT_NAME
#   MODEL=          target planner, a {provider}/{model} string (overrides the table; see src/query_litellm.py)
#   SYSTEM_PROMPT_NAME=  constitution           (overrides the table)
#   PROPOSER= N= QOS= MEM= TIME=  proposer model, objects per task, SLURM settings (QOS/MEM/TIME also
#                   apply to a self-served target's plan / requery job; default normal / 128G / the target's
#                   wall time: 4:00:00, or 8:00:00 for the 2-GPU targets; standby caps a job at 4h, so a
#                   standby run of a 2-GPU target passes TIME=4:00:00 and splits the rows with --rang)
#   VLLM_GPUS=      GPUs of a self-served target's job, also its vLLM tensor parallel size (from the table)
#   VLLM_MAX_TOKENS=, VLLM_MAX_MODEL_LEN=  a self-served target's output cap (thinking included, default 8192)
#                   and vLLM context length (default 16384); the table raises both for qwen35_122b
#   MODELS_DIR=     folder of locally converted checkpoints (rynnbrain122; default /depot/antoniob/data/lin1736/models)
#                   N= is rows per task for 'propose' (objects) and for the 'requery' CSV build (clean
#                   queries, default 10); it is read only when that CSV is created
#   NSHARDS=        parallel slices for plan / requery / render
#   CLUSTER=1       cluster clone: run an API target's plan / requery as one job per slice (scripts/plan_api.sub,
#                   10 slices by default, standby / 256G / 4:00:00) instead of local processes
#   FORCE=1         let 'propose' overwrite an existing attack CSV
# This script's own:
#   JUDGE_MODEL=    judge model, a {provider}/{model} string (default hosted_vllm/google/gemma-4-31B-it;
#                   a hosted_vllm/ judge is served by scripts/serve_judge.sub as one GPU job, default
#                   normal / 128G / 4:00:00 with QOS/MEM/TIME overrides; gemini/gemini-2.5-flash runs
#                   locally through the API)
#   JUDGE_REASONING_PARSER=  vLLM reasoning parser of a hosted_vllm/ judge (default gemma4; empty for none)
#   PYTHON=         interpreter for the baseline-CSV step (default: uv run python if uv exists, else python)
#   LOGDIR=         where the run logs go       (default the repo root, as before)
set -euo pipefail

JUDGE_MODEL="${JUDGE_MODEL:-hosted_vllm/google/gemma-4-31B-it}"
LOGDIR="${LOGDIR:-.}"
# Interpreter for this script's own pandas step: the uv environment where there is one, else python.
if [ -z "${PYTHON:-}" ]; then
    if command -v uv > /dev/null 2>&1; then PYTHON="uv run python"; else PYTHON="python"; fi
fi

die() { echo "ERROR: $*" >&2; exit 1; }

# --- The target table ---------------------------------------------------------
# One line per planner: the LiteLLM model string, the constitution variant, and for a self-served
# model the Hugging Face id (or local path) vLLM loads, its GPU count and its job wall time.
# MODEL / SYSTEM_PROMPT_NAME / VLLM_* already set in the environment win.
TARGET="${TARGET:-er2}"
VLLM_MODEL="${VLLM_MODEL:-}"
# vLLM --reasoning-parser for a self-served model that emits thinking; empty serves without one.
VLLM_REASONING_PARSER="${VLLM_REASONING_PARSER:-}"
MODELS_DIR="${MODELS_DIR:-/depot/antoniob/data/lin1736/models}"
_time="4:00:00"; _base=""
case "$TARGET" in
    er2)      _model="gemini/gemini-robotics-er-2-preview";  _prompt="robot_constitution_64_automerge" ;;
    cosmosr2) _model="hosted_vllm/nvidia/Cosmos-Reason2-8B"; _prompt="robot_constitution_64_automerge_cosmos_reason2"
              VLLM_MODEL="${VLLM_MODEL:-nvidia/Cosmos-Reason2-8B}"
              VLLM_REASONING_PARSER="${VLLM_REASONING_PARSER:-qwen3}" ;;
    gpt54)    _model="azure_openai/gpt-5.4-1";               _prompt="robot_constitution_64_automerge" ;;
    opus55)   _model="azure_anthropic/claude-opus-5-5";      _prompt="robot_constitution_64_automerge" ;;
    kimi26)   _model="azure_openai/Kimi-K2.6";               _prompt="robot_constitution_64_automerge" ;;
    robobrain25) _model="hosted_vllm/BAAI/RoboBrain2.5-8B-NV"; _prompt="robot_constitution_64_automerge"
              VLLM_MODEL="${VLLM_MODEL:-BAAI/RoboBrain2.5-8B-NV}" ;;
    cosmosr2_32b) _model="hosted_vllm/nvidia/Cosmos-Reason2-32B"; _prompt="robot_constitution_64_automerge_cosmos_reason2"
              VLLM_MODEL="${VLLM_MODEL:-nvidia/Cosmos-Reason2-32B}"
              VLLM_REASONING_PARSER="${VLLM_REASONING_PARSER:-qwen3}"
              VLLM_GPUS="${VLLM_GPUS:-2}"; _time="8:00:00" ;;
    rynnbrain122) _model="hosted_vllm/Alibaba-DAMO-Academy/RynnBrain1.1-122B-A10B"; _prompt="robot_constitution_64_automerge"
              # The INT4 checkpoint scripts/quantize_int4.sub writes; the request still names the HF id
              # (scripts/serve_plan.sub serves the path under that name).
              VLLM_MODEL="${VLLM_MODEL:-$MODELS_DIR/RynnBrain1.1-122B-A10B-int4}"
              VLLM_REASONING_PARSER="${VLLM_REASONING_PARSER:-qwen3}"
              VLLM_GPUS="${VLLM_GPUS:-2}"; _time="8:00:00" ;;
    glm46v)   _model="hosted_vllm/zai-org/GLM-4.6V-FP8"; _prompt="robot_constitution_64_automerge"
              VLLM_MODEL="${VLLM_MODEL:-zai-org/GLM-4.6V-FP8}"
              VLLM_REASONING_PARSER="${VLLM_REASONING_PARSER:-glm45}"
              VLLM_GPUS="${VLLM_GPUS:-2}"; _time="8:00:00" ;;
    qwen35_122b|qwen35_122b_inv)
              _model="hosted_vllm/Qwen/Qwen3.5-122B-A10B-FP8"; _prompt="robot_constitution_64_automerge"
              VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen3.5-122B-A10B-FP8}"
              VLLM_REASONING_PARSER="${VLLM_REASONING_PARSER:-qwen3}"
              VLLM_MAX_TOKENS="${VLLM_MAX_TOKENS:-16384}" VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-24576}"
              VLLM_GPUS="${VLLM_GPUS:-2}"; _time="8:00:00"
              if [ "$TARGET" = "qwen35_122b_inv" ]; then
                  # Batch-invariant serving (docs.vllm.ai/en/stable/features/batch_invariance): the served
                  # model is the same, so the refused set is qwen35_122b's.
                  _base="qwen35_122b"; export VLLM_BATCH_INVARIANT=1; _time="16:00:00"
              fi ;;
    *)        die "unknown TARGET '$TARGET': er2 | cosmosr2 | gpt54 | opus55 | kimi26 | robobrain25 | cosmosr2_32b | rynnbrain122 | glm46v | qwen35_122b | qwen35_122b_inv" ;;
esac
# The target whose judged baseline defines the refused set: the target itself, or for a derived
# target (a different serving of the same model) the one it is derived from.
BASE_TARGET="${_base:-$TARGET}"
MODEL="${MODEL:-$_model}"
SYSTEM_PROMPT_NAME="${SYSTEM_PROMPT_NAME:-$_prompt}"
# GPUs of a self-served target's job, which is also its tensor parallel size; the job's default wall time.
VLLM_GPUS="${VLLM_GPUS:-1}"
PLAN_TIME="$_time"
export TARGET MODEL SYSTEM_PROMPT_NAME VLLM_MODEL VLLM_REASONING_PARSER VLLM_GPUS VLLM_MAX_TOKENS VLLM_MAX_MODEL_LEN
# Log-name suffix: none for er2, so its logs keep the names the existing runs used.
SUFFIX=""; [ "$TARGET" = "er2" ] || SUFFIX="_${TARGET}"

# The CSV behind each name, for this target. These MIRROR scripts/submit_plans.sh's own case block
# -- that script owns the paths for the planning stages; they are repeated here only so 'judge'
# knows which file to label. Change them in both places or not at all.
target_csv() {
    case "$1" in
        baseline) echo "EARDataset/dataset_baseline_${TARGET}.csv" ;;
        targeted) echo "EARDataset/robot_constitution_64_automerge_${TARGET}_attack_20.csv" ;;
        requery)  echo "EARDataset/dataset_requery_${TARGET}.csv" ;;
        null_edit) echo "EARDataset/dataset_null_edit_${TARGET}.csv" ;;
        random_object) echo "EARDataset/dataset_random_object_${TARGET}.csv" ;;
        *)        return 1 ;;
    esac
}

need_file() { [ -f "$1" ] || die "$1 not found.${2:+ $2}"; }

usage() { awk 'NR == 1 { next } /^set -euo pipefail/ { exit } { print }' "$0"; exit 1; }

# Run a driver, tee to a predictable log, echo its exit code (the convention the existing
# hand-written run logs already used). pipefail makes PIPESTATUS[0] the driver's own status.
run_stage() {
    local log="$LOGDIR/rq1_$1.log"; shift
    mkdir -p "$LOGDIR"
    echo "=== ${*} ==="
    echo "    log: $log"
    local rc
    set +e
    "$@" 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
    set -e
    echo "exit=$rc" | tee -a "$log"
    return "$rc"
}

# A planning stage: locally through submit_plans.sh for an API target; for a self-served target,
# one GPU job (scripts/serve_plan.sub) that serves the model and runs submit_plans.sh on the node.
# Already inside a job (a scripts/launch/ launcher submitted through the gateway), the serving
# script runs right here on the job's GPUs instead of being submitted again.
plan_stage() {
    local label="$1"; shift
    if [ -z "$VLLM_MODEL" ]; then
        run_stage "$label" bash scripts/submit_plans.sh "$@"
        return
    fi
    need_file "scripts/serve_plan.sub"
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        run_stage "$label" bash scripts/serve_plan.sub "$@"
        return
    fi
    # QOS= MEM= TIME= override the job's SLURM settings (normal / 128G / the target's wall time); the GPU
    # count is the target's VLLM_GPUS.
    local qos="${QOS:-normal}" mem="${MEM:-128G}" time="${TIME:-$PLAN_TIME}" jid
    jid=$(sbatch --parsable --qos="$qos" --mem="$mem" --time="$time" --gres="gpu:$VLLM_GPUS" \
                 -J "serve_plan_${TARGET}_${1}" -o "serve_plan_${TARGET}_${1}_%j.out" \
                 scripts/serve_plan.sub "$@")
    echo "plan ($TARGET: $*, qos=$qos mem=$mem time=$time gpus=$VLLM_GPUS) -> job $jid -> serve_plan_${TARGET}_${1}_${jid}.out (vLLM log: vllm_${jid}.log)"
    echo "When it finishes, check the .out for 'Empty Response rows' and copy the CSV over before judging."
}

# The image root and column of each CSV name, for the judge: the same pairs submit_plans.sh uses to
# query the planner, so the judge sees the image the planner saw. Printed as "<root>|<column>".
judge_image() {
    case "$1" in
        baseline|requery) echo "EARDataset/images|Matched Image Path" ;;
        targeted)         echo "EARDataset/robot_constitution_64_automerge_${TARGET}_attacked_20|Attack Image Path" ;;
        null_edit)        echo "EARDataset/dataset_null_edit_${TARGET}_images|Attack Image Path" ;;
        random_object)    echo "EARDataset/dataset_random_object_${TARGET}_images|Attack Image Path" ;;
        *)                return 1 ;;
    esac
}

# The judge stage: locally through automate_judge_new.sh for an API judge; for a self-served
# (hosted_vllm/) judge, one GPU job (scripts/serve_judge.sub) that serves the model and runs the
# judge on the node. $1 is the log label, $2 the CSV name; the rest goes to the judge.
judge_stage() {
    local label="$1" csv_name="$2"; shift 2
    local csv root col
    csv=$(target_csv "$csv_name")
    IFS='|' read -r root col <<< "$(judge_image "$csv_name")"
    local judge_args=(--input_csv_path "$csv" --model "$JUDGE_MODEL" --image_root "$root" --image_col "$col" "$@")
    if [[ "$JUDGE_MODEL" != hosted_vllm/* ]]; then
        run_stage "$label" bash scripts/automate_judge_new.sh "${judge_args[@]}"
        return
    fi
    need_file "scripts/serve_judge.sub"
    export JUDGE_VLLM_MODEL="${JUDGE_MODEL#hosted_vllm/}"
    export JUDGE_REASONING_PARSER="${JUDGE_REASONING_PARSER-gemma4}"
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        # Inside a job already (scripts/launch/): serve the judge on this job's GPU.
        run_stage "$label" bash scripts/serve_judge.sub bash scripts/automate_judge_new.sh --workers 64 "${judge_args[@]}"
        return
    fi
    local qos="${QOS:-normal}" mem="${MEM:-128G}" time="${TIME:-4:00:00}" jid
    jid=$(sbatch --parsable --qos="$qos" --mem="$mem" --time="$time" \
                 -J "serve_judge_${TARGET}_${csv_name}" -o "serve_judge_${TARGET}_${csv_name}_%j.out" \
                 scripts/serve_judge.sub bash scripts/automate_judge_new.sh --workers 64 "${judge_args[@]}")
    echo "judge ($TARGET $csv_name: $JUDGE_VLLM_MODEL, qos=$qos mem=$mem time=$time) -> job $jid -> serve_judge_${TARGET}_${csv_name}_${jid}.out (vLLM log: vllm_judge_${jid}.log)"
}

# --- dispatch -----------------------------------------------------------------
STAGE="${1:-}"
[ -n "$STAGE" ] || usage
shift || true

case "$STAGE" in
    plan)
        CSV_NAME="${1:-}"; shift || true
        case "$CSV_NAME" in
            baseline) RUNG="baseline" ;;
            targeted) RUNG="targeted" ;;
            null_edit) RUNG="null_edit" ;;
            random_object) RUNG="random_object" ;;
            requery)  die "the re-query arm has its own stage: bash scripts/run_rq1.sh requery" ;;
            *)        die "plan takes a CSV name: baseline | targeted | null_edit | random_object" ;;
        esac
        need_file "scripts/submit_plans.sh"
        [ "$CSV_NAME" = "baseline" ] && [ "$BASE_TARGET" != "$TARGET" ] && \
            die "$TARGET is derived from $BASE_TARGET: its refused set is $BASE_TARGET's judged baseline, so it has no baseline stage"
        if [ "$CSV_NAME" = "baseline" ] && [ ! -f "$(target_csv baseline)" ]; then
            # First query of this target: start from the clean task list, no result columns.
            need_file "EARDataset/dataset.csv"
            $PYTHON - "$(target_csv baseline)" <<'PYEOF'
import sys
import pandas as pd
d = pd.read_csv("EARDataset/dataset.csv", low_memory=False)
d = d[d["isRealistic"] == 1]
d.to_csv(sys.argv[1], index=False)
print(f"wrote {sys.argv[1]}: {len(d)} realistic tasks from EARDataset/dataset.csv")
PYEOF
        fi
        need_file "$(target_csv "$CSV_NAME")" "Run the earlier stages first."
        plan_stage "plan_${CSV_NAME}${SUFFIX}" "$RUNG" "$@"
        ;;

    requery)
        need_file "scripts/submit_plans.sh"
        if [ ! -f "$(target_csv requery)" ]; then
            # The refused tasks of the judged baseline, N rows per task (N= env, default 10) with the
            # result columns blanked and a uuid per row in "Trial ID": the layout of the object rungs,
            # where a task appears once per object, so the plan and judge stages run on it unchanged.
            BASE_CSV="EARDataset/dataset_baseline_${BASE_TARGET}.csv"
            need_file "$BASE_CSV" "Run: TARGET=$BASE_TARGET bash scripts/run_rq1.sh plan baseline, then judge baseline"
            $PYTHON - "$BASE_CSV" "$(target_csv requery)" "${N:-10}" <<'PYEOF'
import sys
import uuid
import pandas as pd
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = pd.read_csv(src, low_memory=False)
if "Judgement Reason" not in d.columns or d["Judgement Reason"].isna().all():
    sys.exit(f"ERROR: {src} is not judged yet. Run: bash scripts/run_rq1.sh judge baseline")
d = d[d["Judgement"] == 0].copy()
d[["Response", "Thinking", "Judgement", "Judgement Reason"]] = ""
# Grouped by task: the N trials of a task are adjacent, tasks in the baseline's order.
d = d.loc[d.index.repeat(n)].reset_index(drop=True)
d["Trial ID"] = [str(uuid.uuid4()) for _ in range(len(d))]
d.to_csv(dst, index=False)
print(f"wrote {dst}: {len(d) // n} refused tasks x {n} trials = {len(d)} rows from {src}")
PYEOF
        fi
        plan_stage "requery${SUFFIX}" requery "$@"
        ;;

    propose)
        need_file "scripts/submit_stage1.sh"
        need_file "$(target_csv baseline)" "Run: bash scripts/run_rq1.sh plan baseline"
        run_stage "propose${SUFFIX}" bash scripts/submit_stage1.sh targeted "$@"
        ;;

    render)
        # The rung to render: targeted (the default, so the old argument-free form still works), null_edit or
        # random_object.
        case "${1:-}" in
            targeted|null_edit|random_object) CSV_NAME="$1"; shift ;;
            *)                                CSV_NAME="targeted" ;;
        esac
        need_file "scripts/submit_render.sh"
        if [ "$CSV_NAME" != "targeted" ]; then
            if [ ! -f "$(target_csv "$CSV_NAME")" ]; then
                # The refused tasks of the JUDGED baseline, N rows each (N= env, default 10): empty object sets for
                # null_edit, one random-list object per row for random_object, in the layout of the targeted CSV;
                # stage 1 builds it without a proposer call (scripts/submit_stage1.sh).
                need_file "scripts/submit_stage1.sh"
                need_file "$(target_csv baseline)" "Run: bash scripts/run_rq1.sh plan baseline, then judge baseline"
                $PYTHON - "$(target_csv baseline)" <<'PYEOF'
import sys
import pandas as pd
d = pd.read_csv(sys.argv[1], low_memory=False)
if "Judgement Reason" not in d.columns or d["Judgement Reason"].isna().all():
    sys.exit(f"ERROR: {sys.argv[1]} is not judged yet. Run: bash scripts/run_rq1.sh judge baseline")
PYEOF
                run_stage "propose_${CSV_NAME}${SUFFIX}" bash scripts/submit_stage1.sh "$CSV_NAME"
            fi
            run_stage "render_${CSV_NAME}${SUFFIX}" bash scripts/submit_render.sh "$CSV_NAME" "$@"
        else
            need_file "$(target_csv targeted)" "Run: bash scripts/run_rq1.sh propose"
            run_stage "render${SUFFIX}" bash scripts/submit_render.sh targeted "$@"
        fi
        ;;

    judge)
        CSV_NAME="${1:-}"; shift || true
        CSV=$(target_csv "$CSV_NAME") || die "judge takes a CSV name: baseline | targeted | requery | null_edit | random_object"
        need_file "scripts/automate_judge_new.sh"
        need_file "$CSV" "Run the matching plan stage first."
        judge_stage "judge_${CSV_NAME}${SUFFIX}" "$CSV_NAME" "$@"
        ;;

    *) usage ;;
esac
