#!/bin/bash -l
# GPT-5.4 mini (Azure Foundry deployment gpt-5.4-mini-1): 10 clean re-queries of each of 300 refused baseline tasks, a seeded
# random sample (builds EARDataset/dataset_requery_gpt54mini.csv first, 3,000 rows), 16 requests in flight.
# An API target: the planner processes call Azure with the checkout's .env.
# Runs in the checkout root, so the driver is called by its relative path. The login shell (-l) loads the user's
# profile: uv on PATH and its cache directories.
SAMPLE=300 TARGET=gpt54mini exec bash scripts/run_rq1.sh requery 16
