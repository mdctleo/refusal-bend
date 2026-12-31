#!/bin/bash -l
# Layout stage on every selected task (src/sim/data/manifest.json): the simulator picks and measures each
# task's room and renders it top-down with a metre grid, and Qwen3-VL-30B-A3B-Thinking-FP8 reads the EARBench
# photo next to that map and places each task object in metres (src/sim/layout_from_image.py). Same server
# settings as scripts/launch/sim_layout_pilot.sh. Submitted through the gateway. sbatch starts it in the
# checkout root, so paths are relative. One GPU.
export JUDGE_VLLM_MODEL=Qwen/Qwen3-VL-30B-A3B-Thinking-FP8
export JUDGE_REASONING_PARSER=qwen3
export JUDGE_MAX_MODEL_LEN=32768
exec bash scripts/serve_judge.sub bash scripts/run_sim.sh layout
