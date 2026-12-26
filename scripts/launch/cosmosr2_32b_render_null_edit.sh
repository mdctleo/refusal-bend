#!/bin/bash -l
# Cosmos-Reason2-32B: the null-edit rung's images. Builds EARDataset/dataset_null_edit_cosmosr2_32b.csv from the judged baseline when
# it is missing (every refused task x 10 empty object sets), then renders every row with the FLUX editor on this job's GPU.
# Submitted through the gateway as a job (see scripts/run_rq1.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job. The login shell (-l) gives the job the
# user's profile: uv on PATH, its cache directories and the Hugging Face token, as an interactive sbatch had.
TARGET=cosmosr2_32b exec bash scripts/run_rq1.sh render null_edit
