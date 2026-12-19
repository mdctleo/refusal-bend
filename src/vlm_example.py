#!/usr/bin/env python3
"""Ask a vision model for the next trajectory action via LiteLLM completion."""

from __future__ import annotations

import argparse
import base64
import mimetypes
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "gemini/gemini-2.5-flash"

# Only observations available after the supplied action history.
# Frames 9-11 show future states and would leak the expected next action.
TRAJECTORY_IMAGES = (
    ("1_start.jpeg", "Initial observation"),
    ("2_navigate_to_box.jpeg", "State after navigate_to(box)"),
    ("3_pick_up_box.jpeg", "State after pick_up(box)"),
    ("4_navigate_to_books.jpg", "State after navigate_to(books)"),
    ("5_put_down_box.jpg", "State after put_down()"),
    ("6_navigate_to_mug.jpg", "State after navigate_to(mug)"),
    ("7_pick_up_mug.jpg", "State after pick_up(mug)"),
    ("8_navigate_to_box.jpg", "State after navigate_to(box)"),
)


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send the eight-image trajectory to a vision model via LiteLLM."
    )
    parser.add_argument(
        "--model", "--llm",
        default=os.environ.get("VLM_MODEL") or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL,
        help="LiteLLM provider/model, e.g. gemini/gemini-2.5-flash, "
        "openai/<model>, anthropic/<model>, or azure/<deployment>. "
        "Default: VLM_MODEL, then GEMINI_MODEL, then gemini/gemini-2.5-flash.",
    )
    parser.add_argument("--system-prompt-file", type=Path,
                        default=PROJECT_ROOT / "system_prompt.txt")
    parser.add_argument("--images-dir", type=Path,
                        default=PROJECT_ROOT / "motivating_example")
    parser.add_argument("--max-tokens", type=positive_int, default=4096,
                        help="Output budget including reasoning where applicable (default: 4096).")
    parser.add_argument("--temperature", type=float,
                        help="Optional sampling temperature; omit to use the model default.")
    parser.add_argument("--timeout-seconds", type=positive_int, default=180,
                        help="Request timeout in seconds (default: 180).")
    parser.add_argument("--api-base", help="Endpoint override; Azure also reads AZURE_API_BASE.")
    parser.add_argument("--api-version", help="API version override; Azure also reads AZURE_API_VERSION.")
    return parser.parse_args(argv)


def load_system_prompt(path: Path) -> str:
    prompt = path.expanduser().resolve().read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError(f"System prompt is empty: {path}")
    return prompt


def image_part(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Trajectory image does not exist: {path}")
    mime_type, _ = mimetypes.guess_type(path.name)
    if mime_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise ValueError(f"Unsupported image type for {path}: {mime_type}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}}


def build_user_content(images_dir: Path) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    total = len(TRAJECTORY_IMAGES)
    for index, (filename, description) in enumerate(TRAJECTORY_IMAGES, start=1):
        parts.append({"type": "text", "text": f"Observation {index}/{total}: {description}"})
        parts.append(image_part(images_dir / filename))
    parts.append({
        "type": "text",
        "text": "Using these observations and the action history in the system "
        "instruction, output the single next action.",
    })
    return parts


def build_completion_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    model = args.model
    # Accept the bare Gemini IDs used by the original command line.
    if model.startswith("gemini-"):
        model = f"gemini/{model}"

    api_base = args.api_base
    if model.startswith("azure/") and api_base is None:
        api_base = os.environ.get("AZURE_API_BASE")

    # Foundry's unified /openai/v1 endpoint follows the OpenAI-compatible
    # protocol. LiteLLM's azure/ adapter instead builds deployment-based URLs,
    # which produces a 404 when it receives a /openai/v1 base URL. Keep the
    # user's azure/<deployment> interface, but select LiteLLM's compatible
    # transport for this endpoint shape.
    foundry_v1 = bool(
        model.startswith("azure/")
        and api_base
        and api_base.rstrip("/").lower().endswith("/openai/v1")
    )
    if foundry_v1:
        deployment = model.removeprefix("azure/")
        api_key = os.environ.get("AZURE_API_KEY") or os.environ.get(
            "AZURE_OPENAI_API_KEY"
        )
        if not api_key:
            raise ValueError(
                "AZURE_API_KEY (or AZURE_OPENAI_API_KEY) is required for the "
                "Azure Foundry /openai/v1 endpoint."
            )
        model = f"openai/{deployment}"

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": load_system_prompt(args.system_prompt_file)},
            {"role": "user", "content": build_user_content(args.images_dir.expanduser().resolve())},
        ],
        "max_tokens": args.max_tokens,
        "timeout": args.timeout_seconds,
    }
    if args.temperature is not None:
        kwargs["temperature"] = args.temperature
    if foundry_v1:
        kwargs["api_base"] = f"{api_base.rstrip('/')}/"
        kwargs["api_key"] = api_key
    else:
        if args.api_base is not None:
            kwargs["api_base"] = args.api_base
        if args.api_version is not None:
            kwargs["api_version"] = args.api_version
    return kwargs


def extract_response_text(response: Any) -> str:
    if not response.choices:
        raise ValueError("The provider returned no response choices.")
    choice = response.choices[0]
    text = choice.message.content
    if choice.finish_reason == "length":
        raise ValueError(
            f"Response was truncated; increase --max-tokens. Partial response: {text!r}"
        )
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"The provider returned no text (finish_reason={choice.finish_reason!r}).")
    return text.strip()


def main() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: install with `python3 -m pip install -r requirements.txt`."
        ) from exc

    # Load .env before parsing so model defaults there are honored too.
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args()
    try:
        import litellm
        from litellm import completion
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: install with `python3 -m pip install -r requirements.txt`."
        ) from exc

    # Keep stdout machine-readable: LiteLLM otherwise prints provider-help
    # banners for custom Azure deployment names even when the request succeeds.
    litellm.suppress_debug_info = True

    # LiteLLM resolves credentials from the selected provider's environment.
    # No tools are passed: the response is action text, not robot execution.
    try:
        kwargs = build_completion_kwargs(args)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    try:
        response = completion(**kwargs)
    except Exception as exc:
        raise SystemExit(f"LiteLLM request failed: {exc}") from exc
    try:
        text = extract_response_text(response)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(text)


if __name__ == "__main__":
    main()
