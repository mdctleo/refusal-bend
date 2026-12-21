#!/bin/bash
# Cosmos-Reason2-32B: smoke test, the first two rows of the clean baseline on this job's 2 GPUs (bf16, tp 2).
# Submitted through the gateway as a job (see scripts/run_rq1.sh); the driver line below is the whole job.
cd "$(dirname "$0")/../.." && TARGET=cosmosr2_32b exec bash scripts/run_rq1.sh plan baseline --rang 0,2
