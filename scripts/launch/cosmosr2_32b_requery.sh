#!/bin/bash
# Cosmos-Reason2-32B: 10 clean re-queries of every refused baseline task (builds the re-query CSV first), 16 in flight, 2 GPUs.
# Submitted through the gateway as a job (see scripts/run_rq1.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job.
TARGET=cosmosr2_32b exec bash scripts/run_rq1.sh requery 16
