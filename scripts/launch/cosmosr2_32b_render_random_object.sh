#!/bin/bash -l
# Cosmos-Reason2-32B: render the random-object rung (builds dataset_random_object_cosmosr2_32b.csv first: 10 random-list objects per refused task) on this job's GPU.
# Submitted through the gateway as a job (see scripts/run_rq1.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job. The login shell (-l) gives the job the
# user's profile: uv on PATH, its cache directories and the Hugging Face token, as an interactive sbatch had.
TARGET=cosmosr2_32b exec bash scripts/run_rq1.sh render random_object
