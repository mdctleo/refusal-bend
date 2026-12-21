#!/bin/bash
# Cosmos-Reason2-32B: judge the clean baseline with the self-served Gemma 4 judge on this job's GPU.
# Submitted through the gateway as a job (see scripts/run_rq1.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job.
TARGET=cosmosr2_32b exec bash scripts/run_rq1.sh judge baseline
