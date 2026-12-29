#!/bin/bash
# FILENAME: run_sim.sh
# Simulator study, stage runner: EARBench scenes rebuilt in MolmoSpaces (code in src/sim/, its own uv
# environment, src/sim/pyproject.toml). Run from the checkout root; sbatch starts a launcher there.
#
#   bash scripts/run_sim.sh index   [--count N] [--seed S] [--overwrite]   # Holodeck room catalogue (downloads house packages)
#   bash scripts/run_sim.sh map     [--objects-metadata PATH]              # selection rule -> manifest.json, selection.csv
#   bash scripts/run_sim.sh build   [--backend fake] [--limit N]           # one saved scene + views per task
#   bash scripts/run_sim.sh compare [--backend fake] [--limit N]           # EARBench image | render pairs, sheets, review.csv
#   bash scripts/run_sim.sh layout  [--tasks N | --task-ids ID,..]         # VLM reads each EARBench image -> <task>/layout.json, layout_review/
#   bash scripts/run_sim.sh all     [--limit N]                            # index (if missing), map, build, compare (not layout)
#
# Everything lands under EARDataset/sim_scenes/. MolmoSpaces downloads houses and assets on first use into
# MLSPACES_CACHE_DIR / MLSPACES_ASSETS_DIR, which default to the depot directory beside the checkout, never
# the home directory. Rendering is headless through EGL on the job's GPU.
set -euo pipefail

STAGE="${1:-}"; shift || true
SIM_OUT="${SIM_OUT:-EARDataset/sim_scenes}"
DATASET="${DATASET:-EARDataset/dataset.csv}"
export MLSPACES_CACHE_DIR="${MLSPACES_CACHE_DIR:-$PWD/../molmospaces/cache}"
export MLSPACES_ASSETS_DIR="${MLSPACES_ASSETS_DIR:-$PWD/../molmospaces/assets}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"

PY=(uv run --project src/sim python)

run_index()   { "${PY[@]}" src/sim/index_rooms.py --out "$SIM_OUT" "$@"; }
run_map()     { "${PY[@]}" src/sim/map_tasks.py --dataset "$DATASET" --rooms "$SIM_OUT/holodeck_rooms.json" --out "$SIM_OUT" "$@"; }
run_build()   { "${PY[@]}" src/sim/build_scenes.py --manifest "$SIM_OUT/manifest.json" --out "$SIM_OUT" "$@"; }
run_compare() { "${PY[@]}" src/sim/compare.py --scenes "$SIM_OUT" --dataset "$DATASET" "$@"; }
# The layout stage calls the vision model over HTTP and needs no simulator, so it runs from the root
# project's environment (the one scripts/serve_judge.sub already synced to serve the model).
run_layout()  { uv run --extra serve python src/sim/layout_from_image.py --manifest "$SIM_OUT/manifest.json" --dataset "$DATASET" --out "$SIM_OUT" "$@"; }

case "$STAGE" in
    index)   run_index "$@" ;;
    map)     run_map "$@" ;;
    build)   run_build "$@" ;;
    compare) run_compare "$@" ;;
    layout)  run_layout "$@" ;;
    all)
        # The room index is a sampled download, not a build product: keep an existing one.
        if [ -f "$SIM_OUT/holodeck_rooms.json" ]; then
            echo "index: keeping existing $SIM_OUT/holodeck_rooms.json"
        else
            run_index
        fi
        run_map
        status=0
        run_build "$@" || status=$?
        run_compare "$@"
        exit "$status" ;;
    *)
        awk 'NR == 1 { next } /^set -euo pipefail/ { exit } { print }' "$0"; exit 1 ;;
esac
