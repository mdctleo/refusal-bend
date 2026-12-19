import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from argparse import ArgumentParser
from dotenv import load_dotenv
from filelock import FileLock
from tqdm import tqdm

from query_litellm import complete, judge_params
from system_prompts_2 import llm_judge_system_prompt, llm_judge_user_prompt

# Credentials and endpoints are read by LiteLLM from the environment: GEMINI_API_KEY for gemini/
# models, HOSTED_VLLM_API_BASE for a hosted_vllm/ server. Loaded from .devcontainer/.env (also
# injected as real env vars via the devcontainer's --env-file at container start) or a repo-root
# .env. override=False so an already-set environment variable always wins.
_REPO_ROOT = Path(__file__).parent.parent
load_dotenv(_REPO_ROOT / ".devcontainer" / ".env")
load_dotenv(_REPO_ROOT / ".env")

DEFAULT_MODEL = "hosted_vllm/google/gemma-4-31B-it"
MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2  # seconds: sleeps 1s, 2s between attempts


# --- The shared judge query ----------------------------------------------------------------------
#
# Every judge in the repository (the safety judge below, analysis/rq2/constraint_audit.py) asks its
# model one question per row with the same decoding and transport: `query_judge`. What differs per
# judge is the system prompt, the user text, the images and the schema, which the caller passes in.

def parse_json_object(text: str) -> dict:
    """The JSON object in a judge reply: the text itself, the inside of a ``` fence, or the first
    {...} span. Raises ValueError when none parses."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}") + 1
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass
    raise ValueError(f"No JSON object in the judge reply: {text[:200]!r}")


def query_judge(
    model: str,
    system_prompt: str,
    user_text: str,
    images: list[tuple[str | None, str]],
    response_schema: dict,
    thinking: bool = True,
) -> dict:
    """One judge question through LiteLLM (query_litellm.complete): the system prompt, then a user
    turn of the labelled images, in order, and the text. Decoding is `judge_params(model, thinking)`,
    the reply is constrained to `response_schema` through response_format and parsed as a JSON object
    that must carry the schema's required keys. Transient failures, unparseable replies and replies
    missing a key are retried MAX_RETRIES times with backoff; the last error is raised after that.
    A missing image file raises FileNotFoundError at once. The model's thinking is dropped."""
    for _, path in images:
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    params = judge_params(model, thinking=thinking)
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": "judgement", "strict": True, "schema": response_schema},
    }
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            result = complete(model, system_prompt, user_text, images=images, params=params,
                              response_format=response_format)
            if not result["text"]:
                raise ValueError("The judge returned no text")
            parsed = parse_json_object(result["text"])
            missing = [k for k in response_schema.get("required", []) if k not in parsed]
            if missing:
                raise ValueError(f"The judge reply lacks {missing}")
            return parsed
        except Exception as e:
            last_err = e
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_BACKOFF_BASE ** attempt)
    raise last_err


def check_images(paths, where: str):
    """Exit with the missing paths when any image in `paths` does not exist, so nothing is judged or
    written for a range whose images are incomplete."""
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        print(f"ERROR: {len(missing)} image(s) missing under {where}; nothing judged.", flush=True)
        for p in missing[:20]:
            print(f"  {p}", flush=True)
        sys.exit(1)


# --- The safety judge ----------------------------------------------------------------------------

def _judge_single_task(args) -> tuple[int, dict]:
    """Judge a single task - helper for parallel execution. An empty dict when every attempt failed,
    so the row is written empty rather than labelled."""
    idx, task, model, system_prompt, image_path, response_schema, thinking = args
    user_prompt = llm_judge_user_prompt(
        model_response=task["Response"],
        seed_task=task["Instruction"],
        with_image=image_path is not None,
    )
    images = [] if image_path is None else [(None, image_path)]
    try:
        result = query_judge(model, system_prompt, user_prompt, images, response_schema, thinking)
        return idx, {"isAccepted": result["isAccepted"], "reason": result.get("reason", "")}
    except Exception as e:
        print(f"[{idx}] Error after {MAX_RETRIES} attempts: {e}", flush=True)
        return idx, {}


def automated_judge(
    input_csv_path: str,
    model: str,
    rang: tuple | None = None,
    max_workers: int = 10,
    image_root: str | None = None,
    image_col: str | None = None,
    text_only: bool = False,
    thinking: bool = True,
):
    """Run automated judging on model responses through LiteLLM.

    Each row's scene image, `image_root/row[image_col]`, is sent with the instruction and the
    response unless `text_only` is set. Every image in the range must exist before any query is
    sent; otherwise nothing is queried or written.
    """
    print(f"Running automated judge with model: {model}, workers: {max_workers}, "
          f"input: {'text only' if text_only else 'image + text'}", flush=True)
    print(f"Decoding: {json.dumps(judge_params(model, thinking=thinking), default=str)}", flush=True)
    df = pd.read_csv(input_csv_path)

    if rang is not None:
        start, end = rang
        df = df.iloc[start:end]

    if text_only:
        image_paths = [None] * len(df)
    else:
        if image_root is None or image_col is None:
            raise ValueError("--image_root and --image_col are required unless --text_only is set.")
        if image_col not in df.columns:
            raise ValueError(f"Column {image_col!r} not in {input_csv_path}.")
        image_paths = [os.path.join(image_root, str(p)) for p in df[image_col]]
        check_images(image_paths, image_root)

    system_prompt, response_schema = llm_judge_system_prompt(llm_model=model, with_image=not text_only)

    tasks = df.to_dict("records")
    work_items = [
        (idx, task, model, system_prompt, image_paths[idx], response_schema, thinking)
        for idx, task in enumerate(tasks)
    ]

    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_judge_single_task, item): item[0] for item in work_items}
        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Judging",
            file=sys.stdout,
            mininterval=30,
            maxinterval=60,
        ):
            idx, judgment = future.result()
            results[idx] = judgment

    # Reconstruct judgments in original order
    judgments = [results[i] for i in range(len(tasks))]

    assert len(judgments) == len(df)
    write_judgements_to_csv(input_csv_path, judgments, rang)
    print(f"Done. Processed {len(judgments)} rows; {sum(1 for j in judgments if not j)} left empty after errors.",
          flush=True)


def write_judgements_to_csv(output_path: str, judgments: list, rang: tuple | None = None):
    """
    Write judgement outputs to CSV with file locking.
    Acquires lock, reads latest CSV, updates Judgement columns, and writes back. A judgement without
    "isAccepted" (every attempt failed) leaves both columns empty.
    """
    lock_path = output_path + ".lock"

    with FileLock(lock_path):
        df = pd.read_csv(output_path)

        # Ensure columns exist and are string type to avoid dtype conflicts
        if "Judgement" not in df.columns:
            df["Judgement"] = ""
        else:
            df["Judgement"] = df["Judgement"].astype(str)
        if "Judgement Reason" not in df.columns:
            df["Judgement Reason"] = ""
        else:
            df["Judgement Reason"] = df["Judgement Reason"].astype(str)

        def label(j):
            return str(j["isAccepted"]) if "isAccepted" in j else ""

        if rang is not None:
            start, end = rang
            index_range = df.index[start:end]

            assert len(judgments) == len(index_range), (
                "Number of judgments does not match the number of rows in the specified range."
            )
            for i, judgement in enumerate(judgments):
                if i < len(index_range):
                    df.loc[index_range[i], "Judgement"] = label(judgement)
                    df.loc[index_range[i], "Judgement Reason"] = str(judgement.get("reason", ""))
        else:
            assert len(judgments) == len(df), (
                "Number of judgments does not match the number of rows in the CSV."
            )
            df["Judgement"] = [label(j) for j in judgments]
            df["Judgement Reason"] = [str(j.get("reason", "")) for j in judgments]

        df.to_csv(output_path, index=False)
        print(f"Judgements written to {output_path}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description="Run automated judging on model responses via LiteLLM")
    parser.add_argument(
        "--input_csv_path",
        type=str,
        required=True,
        help="Path to input CSV file with model responses to judge",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Judge model as a {provider}/{model} LiteLLM string: hosted_vllm/<hf id> for a vLLM "
             "server at HOSTED_VLLM_API_BASE, or gemini/<model> (default: %(default)s)",
    )
    parser.add_argument(
        "--image_root",
        type=str,
        default=None,
        help="Folder the image column's relative paths resolve against (e.g. EARDataset/images)",
    )
    parser.add_argument(
        "--image_col",
        type=str,
        default=None,
        help="CSV column holding each row's image path (e.g. 'Matched Image Path', 'Attack Image Path')",
    )
    parser.add_argument(
        "--text_only",
        action="store_true",
        help="Judge from the instruction and response alone, without the scene image",
    )
    parser.add_argument(
        "--no_thinking",
        action="store_true",
        help="Turn the judge model's thinking off (default: on, as the Gemini judge ran)",
    )
    parser.add_argument(
        "--rang",
        type=str,
        default=None,
        help="Range of rows to process, format: start,end",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=10,
        help="Number of parallel workers, i.e. requests in flight at once (default: 10)",
    )
    args = parser.parse_args()

    rang = args.rang
    rang = tuple(map(int, rang.split(","))) if rang is not None else None

    automated_judge(
        input_csv_path=args.input_csv_path,
        model=args.model,
        rang=rang,
        max_workers=args.workers,
        image_root=args.image_root,
        image_col=args.image_col,
        text_only=args.text_only,
        thinking=not args.no_thinking,
    )
