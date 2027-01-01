#!/bin/bash -l
# Compare smoke: the first three manifest tasks are reloaded from their saved XML and rendered next to their
# EARBench images (src/sim/compare.py), to see whether the saved scenes load and render outside the build
# process. Writes into EARDataset/sim_scenes/compare/ like the full stage. Submitted through the gateway.
bash scripts/run_sim.sh compare --limit 3
