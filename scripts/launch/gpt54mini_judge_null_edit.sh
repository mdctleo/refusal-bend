#!/bin/bash -l
# GPT-5.4 mini: judge the null-edit rung's plans (EARDataset/dataset_null_edit_gpt54mini.csv) with the self-served Gemma 4 judge.
# Runs in the checkout root, so the driver is called by its relative path. The login shell (-l) loads the user's
# profile: uv on PATH and its cache directories.
TARGET=gpt54mini exec bash scripts/run_rq1.sh judge null_edit
