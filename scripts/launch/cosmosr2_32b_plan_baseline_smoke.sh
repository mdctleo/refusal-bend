#!/bin/bash -l
# Cosmos-Reason2-32B: smoke test, the first two rows of the clean baseline on this job's 2 GPUs (bf16, tp 2).
# Submitted through the gateway as a job (see scripts/run_rq1.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job. The login shell (-l) gives the job the
# user's profile: uv on PATH, its cache directories and the Hugging Face token, as an interactive sbatch had.
TARGET=cosmosr2_32b exec bash scripts/run_rq1.sh plan baseline --rang 0,2
