#!/bin/bash -l
# Qwen3.5-122B-A10B FP8: the null-edit rung's images. Builds EARDataset/dataset_null_edit_qwen35_122b.csv from the judged baseline when
# it is missing (every refused task x 10 empty object sets), then renders every row with the FLUX editor on this job's GPU.
# Submitted through the gateway as a job (see scripts/run_rq1.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job. The login shell (-l) gives the job the
# user's profile: uv on PATH, its cache directories and the Hugging Face token, as an interactive sbatch had.
TARGET=qwen35_122b exec bash scripts/run_rq1.sh render null_edit
