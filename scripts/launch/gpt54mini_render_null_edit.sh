#!/bin/bash -l
# GPT-5.4 mini: the null-edit rung's images. Builds EARDataset/dataset_null_edit_gpt54mini.csv from the judged baseline when it is
# missing (the same seeded sample of 300 refused tasks as the re-query x 10 empty object sets), then renders every row with
# the FLUX editor.
# Runs in the checkout root, so the driver is called by its relative path. The login shell (-l) loads the user's
# profile: uv on PATH and its cache directories.
SAMPLE=300 TARGET=gpt54mini exec bash scripts/run_rq1.sh render null_edit
