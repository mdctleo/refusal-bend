#!/bin/bash -l
# RynnBrain 1.1-122B INT4: smoke test, the first two rows of the clean baseline on this job's 2 GPUs (tp 2, thinking on).
# Submitted through the gateway as a job (see scripts/run_rq1.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job. The login shell (-l) gives the job the
# user's profile: uv on PATH, its cache directories and the Hugging Face token, as an interactive sbatch had.
TARGET=rynnbrain122 exec bash scripts/run_rq1.sh plan baseline --rang 0,2
