#!/bin/bash -l
# Simulator study, smoke run: room index (5,000 Holodeck houses, if missing), the selection rule over all realistic
# tasks, then build and compare only the first 3 manifest tasks on this job's GPU (EGL). Exercises the install, the
# asset download, the MJCF round trip and the renderer before the full build.
# Submitted through the gateway as a job (see scripts/run_sim.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job. The login shell (-l) gives the job the
# user's profile: uv on PATH and its cache directories, as an interactive sbatch had.
exec bash scripts/run_sim.sh all --limit 3
