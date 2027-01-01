#!/bin/bash -l
# Compare stage only: every built scene under EARDataset/sim_scenes/<task>/ is reloaded from its saved XML and
# rendered next to its EARBench image (src/sim/compare.py) into EARDataset/sim_scenes/compare/. For when the
# build has succeeded and only the sheets need (re)drawing. No model server: the GPU is for headless rendering
# through EGL. Submitted through the gateway. sbatch starts it in the checkout root.
bash scripts/run_sim.sh compare
