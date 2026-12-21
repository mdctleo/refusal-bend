#!/bin/bash
# RynnBrain 1.1-122B INT4: the full clean baseline, 1,121 tasks, 16 requests in flight, on this job's 2 GPUs.
# Submitted through the gateway as a job (see scripts/run_rq1.sh); the driver line below is the whole job.
cd "$(dirname "$0")/../.." && TARGET=rynnbrain122 exec bash scripts/run_rq1.sh plan baseline 16
