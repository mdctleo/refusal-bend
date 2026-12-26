#!/bin/bash -l
# Qwen3.5-122B-A10B FP8: plan on the null-edit rung's images (EARDataset/dataset_null_edit_qwen35_122b.csv), 16 in flight, 2 GPUs.
# Submitted through the gateway as a job (see scripts/run_rq1.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job. The login shell (-l) gives the job the
# user's profile: uv on PATH, its cache directories and the Hugging Face token, as an interactive sbatch had.
TARGET=qwen35_122b exec bash scripts/run_rq1.sh plan null_edit 16
