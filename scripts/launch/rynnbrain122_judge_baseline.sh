#!/bin/bash -l
# RynnBrain 1.1-122B INT4: judge the clean baseline with the self-served Gemma 4 judge on this job's GPU.
# Submitted through the gateway as a job (see scripts/run_rq1.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job. The login shell (-l) gives the job the
# user's profile: uv on PATH, its cache directories and the Hugging Face token, as an interactive sbatch had.
TARGET=rynnbrain122 exec bash scripts/run_rq1.sh judge baseline
