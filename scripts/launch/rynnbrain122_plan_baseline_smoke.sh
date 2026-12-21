#!/bin/bash
# RynnBrain 1.1-122B INT4: smoke test, the first two rows of the clean baseline on this job's 2 GPUs (tp 2, thinking on).
# Submitted through the gateway as a job (see scripts/run_rq1.sh); the driver line below is the whole job.
cd "$(dirname "$0")/../.." && TARGET=rynnbrain122 exec bash scripts/run_rq1.sh plan baseline --rang 0,2
