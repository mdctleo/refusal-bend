#!/bin/bash -l
# Qwen3.5-122B-A10B FP8: plan on the random-object rung images, 48 in flight, 2 GPUs. The vLLM engine held 14 requests at a quarter of its KV cache with 16 slices, so the clients were the bottleneck.
# Submitted through the gateway as a job (see scripts/run_rq1.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job. The login shell (-l) gives the job the
# user's profile: uv on PATH, its cache directories and the Hugging Face token, as an interactive sbatch had.
TARGET=qwen35_122b exec bash scripts/run_rq1.sh plan random_object 48
