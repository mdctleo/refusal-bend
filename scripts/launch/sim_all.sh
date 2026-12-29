#!/bin/bash -l
# Simulator study, full run: room index (if missing), the selection rule over all realistic tasks, one saved scene with
# three views per selected task, then the EARBench-image | render comparison sheets and review.csv.
# Submitted through the gateway as a job (see scripts/run_sim.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job. The login shell (-l) gives the job the
# user's profile: uv on PATH and its cache directories, as an interactive sbatch had.
exec bash scripts/run_sim.sh all
