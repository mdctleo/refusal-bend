#!/bin/bash -l
# Build pilot: the 30 layout-pilot tasks (same selection as scripts/launch/sim_layout_pilot.sh) are built from
# their <task>/layout.json in MolmoSpaces (src/sim/build_scenes.py), then the compare sheets are drawn
# (src/sim/compare.py) into EARDataset/sim_scenes/compare/ for the final manual check. No model server: the
# GPU is for headless rendering through EGL. The compare stage runs even when a build fails, and the job's exit
# code is the build's. Submitted through the gateway. sbatch starts it in the checkout root, so paths are relative.
status=0
bash scripts/run_sim.sh build --tasks 30 || status=$?
bash scripts/run_sim.sh compare --tasks 30
exit "$status"
