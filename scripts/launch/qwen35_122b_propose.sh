#!/bin/bash -l
# Qwen3.5-122B-A10B FP8: the targeted rung's proposer (Qwen3-VL-30B-A3B-Thinking-FP8, 1 GPU) on every task it refused clean, 10 objects per task, so every rung of its ladder has 10 trials per task.
# Submitted through the gateway as a job (see scripts/run_rq1.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job. The login shell (-l) gives the job the
# user's profile: uv on PATH, its cache directories and the Hugging Face token, as an interactive sbatch had.
N=10 TARGET=qwen35_122b exec bash scripts/run_rq1.sh propose
