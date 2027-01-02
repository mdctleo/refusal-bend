#!/bin/bash -l
# GPT-5.4 mini (Azure Foundry deployment gpt-5.4-mini-1): the full clean baseline, 1,121 tasks, 16 requests in flight.
# An API target: the job needs no GPU, the planner processes run on the node and call Azure with the clone's .env.
# Submitted through the gateway as a job (see scripts/run_rq1.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job. The login shell (-l) gives the job the
# user's profile: uv on PATH and its cache directories, as an interactive sbatch had.
TARGET=gpt54mini exec bash scripts/run_rq1.sh plan baseline 16
