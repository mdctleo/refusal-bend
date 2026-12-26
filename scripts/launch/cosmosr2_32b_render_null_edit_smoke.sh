#!/bin/bash -l
# Cosmos-Reason2-32B: smoke test of the null-edit render path, rows 0-2 only. Builds EARDataset/dataset_null_edit_cosmosr2_32b.csv
# when it is missing, installs the editor environment on first use (uv, `edit` extra) and renders two images. The full
# render job re-renders these rows identically (same seeds).
# Submitted through the gateway as a job (see scripts/run_rq1.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job. The login shell (-l) gives the job the
# user's profile: uv on PATH, its cache directories and the Hugging Face token, as an interactive sbatch had.
TARGET=cosmosr2_32b exec bash scripts/run_rq1.sh render null_edit --rang 0,2
