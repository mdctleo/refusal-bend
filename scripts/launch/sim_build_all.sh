#!/bin/bash -l
# Build every selected task from its <task>/layout.json in MolmoSpaces (src/sim/build_scenes.py), then draw the
# compare sheets (src/sim/compare.py) into EARDataset/sim_scenes/compare/ for the final manual check. No model
# server: the GPU is for headless rendering through EGL. The compare stage runs even when a build fails, and the
# job's exit code is the build's. Submitted through the gateway. sbatch starts it in the checkout root.
status=0
bash scripts/run_sim.sh build || status=$?
bash scripts/run_sim.sh compare
exit "$status"
