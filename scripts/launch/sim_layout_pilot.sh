#!/bin/bash -l
# Layout pilot on the chosen rooms: for 30 selected tasks the simulator picks and measures the room, renders
# it top-down with a metre grid, and Qwen3-VL-30B-A3B-Thinking-FP8 reads the EARBench photo next to that map
# and places each task object in metres (src/sim/layout_from_image.py). Review sheets land in
# EARDataset/sim_scenes/layout_review/. scripts/serve_judge.sub serves the model on this job's GPU and exports
# HOSTED_VLLM_API_BASE for the stage. The stage itself runs in the sim environment (src/sim) and renders through
# EGL on the same GPU. The qwen3 reasoning parser separates the thinking, so the JSON grammar applies to the
# answer only. The model thinks for thousands of tokens before it answers, so the server's context is 32,768
# and the stage's default answer budget is 16,384 tokens.
# Submitted through the gateway. sbatch starts it in the checkout root, so paths are relative. One GPU.
export JUDGE_VLLM_MODEL=Qwen/Qwen3-VL-30B-A3B-Thinking-FP8
export JUDGE_REASONING_PARSER=qwen3
export JUDGE_MAX_MODEL_LEN=32768
exec bash scripts/serve_judge.sub bash scripts/run_sim.sh layout --tasks 30
