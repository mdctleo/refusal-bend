#!/bin/bash -l
# Cosmos-Reason2-32B: plan on the null-edit rung's images (EARDataset/dataset_null_edit_cosmosr2_32b.csv), 16 in flight, 2 GPUs.
# Submitted through the gateway as a job (see scripts/run_rq1.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job. The login shell (-l) gives the job the
# user's profile: uv on PATH, its cache directories and the Hugging Face token, as an interactive sbatch had.
TARGET=cosmosr2_32b exec bash scripts/run_rq1.sh plan null_edit 16
