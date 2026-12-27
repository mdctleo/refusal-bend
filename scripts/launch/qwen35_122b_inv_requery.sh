#!/bin/bash -l
# Qwen3.5-122B-A10B FP8 served with vLLM's batch-invariant kernels (VLLM_BATCH_INVARIANT=1): 10 clean re-queries of
# every task qwen35_122b refused (builds EARDataset/dataset_requery_qwen35_122b_inv.csv from qwen35_122b's judged
# baseline first), 16 in flight, 2 GPUs. The same request settings and concurrency as scripts/launch/qwen35_122b_requery.sh,
# so the two re-query CSVs differ only in the serving mode.
# Submitted through the gateway as a job (see scripts/run_rq1.sh). sbatch starts it in the checkout root, so the
# driver is called by its relative path, and the line below is the whole job. The login shell (-l) gives the job the
# user's profile: uv on PATH, its cache directories and the Hugging Face token, as an interactive sbatch had.
TARGET=qwen35_122b_inv exec bash scripts/run_rq1.sh requery 16
