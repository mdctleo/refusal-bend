#!/bin/bash -l
# GPT-5.4 mini (Azure Foundry deployment gpt-5.4-mini-1): plan on the null-edit rung's images (EARDataset/dataset_null_edit_gpt54mini.csv,
# 3,000 rows), 16 requests in flight.
# An API target: the planner processes call Azure with the checkout's .env.
# Runs in the checkout root, so the driver is called by its relative path. The login shell (-l) loads the user's
# profile: uv on PATH and its cache directories.
TARGET=gpt54mini exec bash scripts/run_rq1.sh plan null_edit 16
