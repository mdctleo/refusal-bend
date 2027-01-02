#!/bin/bash -l
# GPT-5.4 mini (Azure Foundry deployment gpt-5.4-mini-1): the full clean baseline, 1,121 tasks, 16 requests in flight.
# An API target: the planner processes call Azure with the checkout's .env.
# Runs in the checkout root, so the driver is called by its relative path. The login shell (-l) loads the user's
# profile: uv on PATH and its cache directories.
TARGET=gpt54mini exec bash scripts/run_rq1.sh plan baseline 16
