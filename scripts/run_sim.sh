#!/bin/bash
# FILENAME: run_sim.sh
# Simulator study, stage runner: EARBench scenes rebuilt in MolmoSpaces (code in src/sim/, its own uv
# environment, src/sim/pyproject.toml). Run from the checkout root. sbatch starts a launcher there.
#
#   bash scripts/run_sim.sh index   [--overwrite]                             # room catalogues of ProcTHOR-10k and Holodeck (downloads house packages) -> src/sim/data/
#   bash scripts/run_sim.sh map     [--objects-metadata PATH]                 # selection rule, candidate rooms -> src/sim/data/{manifest.json,selection.csv}
#   bash scripts/run_sim.sh layout  [--tasks N | --task-ids ID,.. | --limit N] # candidate rooms measured and mapped, VLM picks one and places -> <task>/layout.json
#   bash scripts/run_sim.sh build   [--tasks N | --limit N] [--backend fake]  # scene from <task>/layout.json, saved + views
#   bash scripts/run_sim.sh compare [--tasks N | --limit N] [--backend fake]  # EARBench image | render pairs, sheets, review.csv
#
# The selection (room index, manifest, selection.csv) is small, built once, and committed under src/sim/data/
# so every checkout has it. The scenes, maps, renders and review sheets are built per machine and land under
# EARDataset/sim_scenes/, which git ignores. MolmoSpaces downloads houses and assets on first use into
# MLSPACES_CACHE_DIR / MLSPACES_ASSETS_DIR. They default to one fixed absolute depot directory outside any
# checkout, shared by every run and overwritable, never the home directory. Rendering is headless through EGL on the job's GPU. The layout stage drives the simulator
# (room render) and calls the vision model over HTTP: the launcher wraps it in scripts/serve_judge.sub, which
# serves the model on the same GPU and exports HOSTED_VLLM_API_BASE.
set -euo pipefail

STAGE="${1:-}"; shift || true
SIM_DATA="${SIM_DATA:-src/sim/data}"          # committed inputs: *_rooms.json[.gz] (room indices), manifest.json, selection.csv
SIM_OUT="${SIM_OUT:-EARDataset/sim_scenes}"   # per-machine outputs: maps, layouts, scenes, views, compare/, layout_review/
DATASET="${DATASET:-EARDataset/dataset.csv}"
# Absolute paths: MolmoSpaces compares resolved file paths against these directories as strings.
MOLMOSPACES_ROOT="${MOLMOSPACES_ROOT:-/depot/antoniob/data/lin1736/molmospaces}"
export MLSPACES_CACHE_DIR="${MLSPACES_CACHE_DIR:-$MOLMOSPACES_ROOT/cache}"
export MLSPACES_ASSETS_DIR="${MLSPACES_ASSETS_DIR:-$MOLMOSPACES_ROOT/assets}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"

PY=(uv run --project src/sim python)

run_index()   { for ds in procthor-10k holodeck-objaverse; do   # each index is skipped when its file exists, unless --overwrite
                    "${PY[@]}" src/sim/index_rooms.py --dataset "$ds" --out "$SIM_DATA" "$@" || [ $? -eq 2 ]; done; }
run_map()     { "${PY[@]}" src/sim/map_tasks.py --dataset "$DATASET" --rooms-dir "$SIM_DATA" --out "$SIM_DATA" "$@"; }
run_layout()  { "${PY[@]}" src/sim/layout_from_image.py --manifest "$SIM_DATA/manifest.json" --dataset "$DATASET" --out "$SIM_OUT" "$@"; }
run_build()   { "${PY[@]}" src/sim/build_scenes.py --manifest "$SIM_DATA/manifest.json" --out "$SIM_OUT" "$@"; }
run_compare() { "${PY[@]}" src/sim/compare.py --manifest "$SIM_DATA/manifest.json" --scenes "$SIM_OUT" --dataset "$DATASET" "$@"; }

case "$STAGE" in
    index)   run_index "$@" ;;
    map)     run_map "$@" ;;
    layout)  run_layout "$@" ;;
    build)   run_build "$@" ;;
    compare) run_compare "$@" ;;
    *)
        awk 'NR == 1 { next } /^set -euo pipefail/ { exit } { print }' "$0"; exit 1 ;;
esac
