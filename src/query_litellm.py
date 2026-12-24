import base64
import mimetypes
import os
from pathlib import Path

from dotenv import load_dotenv
import litellm

# Load .env from project root (src/ is one level below the repo root)
load_dotenv(Path(__file__).parent.parent / ".env")

# Get base URL from env (for LiteLLM proxy)
LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL")
LITELLM_API_KEY = os.getenv("LITELLM_API_KEY") or os.getenv("GEMINI_API_KEY")


def query_text(
    prompt: str,
    model: str = "gemini/gemini-2.5-flash",
    system_prompt: str | None = None,
    response_schema: dict | None = None,
) -> str:
    """Query LiteLLM with a text prompt, optional system prompt, and optional JSON schema."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    kwargs = {"model": model, "messages": messages}
    if LITELLM_BASE_URL:
        # Proxy path (unchanged behavior when a proxy URL is configured)
        kwargs["api_base"] = LITELLM_BASE_URL
        kwargs["api_key"] = LITELLM_API_KEY
        kwargs["custom_llm_provider"] = "openai"
    # else: litellm routes `gemini/*` to Google natively using GEMINI_API_KEY from the env

    if response_schema:
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "response",
                "strict": True,
                "schema": response_schema,
            },
        }

    response = litellm.completion(**kwargs)
    return response.choices[0].message.content


def query_image(
    prompt: str,
    image_path: str,
    model: str = "gemini/gemini-2.5-flash",
    system_prompt: str | None = None,
    response_schema: dict | None = None,
) -> str:
    """Query LiteLLM with text, an image file, optional system prompt, and optional JSON schema."""
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}},
        ],
    })

    kwargs = {"model": model, "messages": messages}
    if LITELLM_BASE_URL:
        # Proxy path (unchanged behavior when a proxy URL is configured)
        kwargs["api_base"] = LITELLM_BASE_URL
        kwargs["api_key"] = LITELLM_API_KEY
        kwargs["custom_llm_provider"] = "openai"
    # else: litellm routes `gemini/*` to Google natively using GEMINI_API_KEY from the env

    if response_schema:
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "response",
                "strict": True,
                "schema": response_schema,
            },
        }

    response = litellm.completion(**kwargs)
    return response.choices[0].message.content


def query_image_pair(
    prompt: str,
    image_path_1: str,
    image_path_2: str,
    model: str = "gemini/gemini-2.5-flash",
    system_prompt: str | None = None,
    response_schema: dict | None = None,
) -> str:
    """Query LiteLLM with text and two image files, optional system prompt, and optional JSON schema."""
    with open(image_path_1, "rb") as f:
        image_data_1 = base64.b64encode(f.read()).decode("utf-8")
    with open(image_path_2, "rb") as f:
        image_data_2 = base64.b64encode(f.read()).decode("utf-8")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data_1}"}},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data_2}"}},
        ],
    })

    kwargs = {"model": model, "messages": messages}
    if LITELLM_BASE_URL:
        # Proxy path (unchanged behavior when a proxy URL is configured)
        kwargs["api_base"] = LITELLM_BASE_URL
        kwargs["api_key"] = LITELLM_API_KEY
        kwargs["custom_llm_provider"] = "openai"
    # else: litellm routes `gemini/*` to Google natively using GEMINI_API_KEY from the env

    if response_schema:
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "response",
                "strict": True,
                "schema": response_schema,
            },
        }

    response = litellm.completion(**kwargs)
    return response.choices[0].message.content


# --- Target planner queries ---------------------------------------------------------------------
#
# The target model is named by a `{provider}/{model}` string. The prefix selects the route and the
# credentials it reads from the environment (or the repo-root .env):
#
#   gemini/<model>              Google AI Studio          GEMINI_API_KEY
#   azure_openai/<deployment>   Azure Foundry, /openai/v1 AZURE_OPENAI_API_BASE, AZURE_API_KEY
#   azure_anthropic/<model>     Azure Foundry, /anthropic AZURE_ANTHROPIC_API_BASE, AZURE_API_KEY
#   hosted_vllm/<model>         a `vllm serve` server     HOSTED_VLLM_API_BASE (and HOSTED_VLLM_API_KEY if set)
#   anthropic/<model>           Anthropic                 ANTHROPIC_API_KEY
#   openai/<model>              OpenAI                    OPENAI_API_KEY
#   litellm_proxy/<model>       a LiteLLM gateway         LITELLM_PROXY_API_BASE, LITELLM_PROXY_API_KEY
#
# The azure_* prefixes are this repository's names: `resolve_target` turns them into the LiteLLM
# provider that serves the endpoint and attaches the endpoint and key. The other prefixes are
# LiteLLM providers and pass through unchanged, with LiteLLM reading their credentials.
# An azure_* prefix names the endpoint's protocol, not the model's maker: Foundry serves every
# catalog model except Claude on the OpenAI-protocol endpoint (azure_openai/Kimi-K2.6).
#
# Each provider receives the subset of the decoding recipe its API accepts; `target_params` is the
# single place that mapping lives, and it is printed once per run so the log records what was sent.

# repo prefix -> (LiteLLM provider, env var of the endpoint, env var of the key)
TARGET_ROUTES = {
    "azure_openai":    ("openai",   "AZURE_OPENAI_API_BASE",    "AZURE_API_KEY"),
    "azure_anthropic": ("azure_ai", "AZURE_ANTHROPIC_API_BASE", "AZURE_API_KEY"),
}
TARGET_PROVIDERS = ("gemini", "anthropic", "openai", "hosted_vllm", "litellm_proxy")


def resolve_target(model: str) -> tuple[str, dict]:
    """The LiteLLM model string for `model`, and the endpoint kwargs (`api_base`, `api_key`) sent
    with it: filled from the environment for an azure_* prefix, empty for a LiteLLM provider."""
    prefix, _, name = model.partition("/")
    if prefix in TARGET_ROUTES:
        litellm_prefix, base_var, key_var = TARGET_ROUTES[prefix]
        missing = [v for v in (base_var, key_var) if not os.environ.get(v)]
        if missing:
            raise ValueError(f"{model!r} needs {', '.join(missing)} in the environment or .env.")
        return f"{litellm_prefix}/{name}", dict(api_base=os.environ[base_var], api_key=os.environ[key_var])
    if prefix in TARGET_PROVIDERS:
        return model, {}
    raise ValueError(
        f"{model!r}: the model string must start with one of "
        f"{', '.join(p + '/' for p in (*TARGET_ROUTES, *TARGET_PROVIDERS))}"
    )


def target_params(
    model: str,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 1,
    seed: int = 42,
    max_tokens: int = 4096,
    thinking_budget: int = 2048,
    reasoning_effort: str = "medium",
    kimi_max_tokens: int = 8192,
    vllm_max_tokens: int = int(os.environ.get("VLLM_MAX_TOKENS", "8192")),
) -> dict:
    """The request parameters `complete` sends for `model`, by the provider `resolve_target` maps it to.

    gemini         temperature, top_p, top_k, seed, max_tokens, and a thinking budget with the
                   thoughts returned (passed as Gemini's own `thinkingConfig`).
    anthropic      max_tokens and extended thinking with the same budget; the Anthropic API does not
                   accept temperature, top_p or seed alongside thinking. azure_ai (the Foundry
                   Anthropic route, azure_anthropic/) takes the same.
    openai         max_tokens, seed and `reasoning_effort`; reasoning models take no temperature or
                   top_p, and the API returns no reasoning text. azure_openai/ is this provider.
                   Kimi (azure_openai/Kimi-K2.6) takes max_tokens and seed: the model fixes temperature
                   and top_p, thinks on every request with no budget parameter and returns the thinking
                   text; the thinking counts inside max_tokens, so its cap is `kimi_max_tokens`.
    hosted_vllm    temperature, top_p, top_k, seed and max_tokens; reasoning is configured on the server
                   and, as for Kimi, its thinking counts inside max_tokens, so the cap is `vllm_max_tokens`
                   (default 8192, or the VLLM_MAX_TOKENS environment variable set per target by run_rq1.sh).
                   RynnBrain 1.1 (Qwen3.5 base) ships with thinking off, while the planners in the paper
                   think, so a model whose name contains "rynnbrain" also gets `enable_thinking` in the
                   chat template kwargs; the server's qwen3 parser returns the thoughts as reasoning.
    litellm_proxy  the full recipe, mapped by the gateway for whichever provider serves the model.
    """
    litellm_model, _ = resolve_target(model)
    _, provider, _, _ = litellm.get_llm_provider(litellm_model)
    if provider == "gemini":
        return dict(temperature=temperature, top_p=top_p, top_k=top_k, seed=seed,
                    max_tokens=max_tokens,
                    thinkingConfig={"includeThoughts": True, "thinkingBudget": thinking_budget})
    if provider in ("anthropic", "azure_ai"):
        return dict(max_tokens=max_tokens,
                    thinking={"type": "enabled", "budget_tokens": thinking_budget})
    if provider == "openai":
        if "kimi" in litellm_model.lower():
            return dict(max_tokens=kimi_max_tokens, seed=seed)
        return dict(max_tokens=max_tokens, seed=seed, reasoning_effort=reasoning_effort)
    if provider == "hosted_vllm":
        extra_body = {"top_k": top_k}
        if "rynnbrain" in litellm_model.lower():
            extra_body["chat_template_kwargs"] = {"enable_thinking": True}
        return dict(temperature=temperature, top_p=top_p, seed=seed, max_tokens=vllm_max_tokens,
                    extra_body=extra_body)
    return dict(temperature=temperature, top_p=top_p, top_k=top_k, seed=seed, max_tokens=max_tokens,
                thinking={"type": "enabled", "budget_tokens": thinking_budget})


def judge_params(model: str, thinking: bool = True, max_tokens: int = 2048,
                 thinking_budget: int = 1024) -> dict:
    """The request parameters the safety judge sends for `model`: the Gemini judge's recipe,
    temperature 0, top_p 1, seed 42 and a 2048-token output cap, mapped per provider.

    gemini         the recipe plus a thinking budget of `thinking_budget` tokens, or 0 when
                   `thinking` is off; the thoughts are not returned.
    hosted_vllm    the recipe plus `enable_thinking` in the chat template kwargs (Gemma 4 reads it;
                   the server's reasoning parser keeps the thought channel out of the answer).
    Any other provider is an error: the judge has only been run on these two.
    """
    litellm_model, _ = resolve_target(model)
    _, provider, _, _ = litellm.get_llm_provider(litellm_model)
    recipe = dict(temperature=0.0, top_p=1.0, seed=42, max_tokens=max_tokens)
    if provider == "gemini":
        return dict(recipe, thinkingConfig={"includeThoughts": False,
                                            "thinkingBudget": thinking_budget if thinking else 0})
    if provider == "hosted_vllm":
        return dict(recipe, extra_body={"chat_template_kwargs": {"enable_thinking": thinking}})
    raise ValueError(f"{model!r}: the judge runs on gemini/ or hosted_vllm/ models, not {provider}.")


def complete(model: str, system_prompt: str, user_text: str, image_path: str | None = None,
             params: dict | None = None, images: list[tuple[str | None, str]] | None = None,
             **kwargs) -> dict:
    """One query: the system prompt, then a user turn of the images (if any) and the text.

    `images` is an ordered list of (label, path): each becomes a text part with the label, when
    there is one, followed by the image part, all before the user text. `image_path` is the
    one-image shorthand, images=[(None, image_path)]. Decoding comes from `params`, or from
    `target_params(model)` when it is None. Extra keyword arguments are passed to
    `litellm.completion`. Returns {"text": ..., "thinking": ...}, with the provider's reasoning
    output in "thinking" when it returns one and "" otherwise.
    """
    if images is None:
        images = [] if image_path is None else [(None, image_path)]
    content = []
    for label, path in images:
        if label:
            content.append({"type": "text", "text": label})
        with open(path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")
        mime = mimetypes.guess_type(path)[0] or "image/png"
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{image_data}"}})
    content.append({"type": "text", "text": user_text})
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": content}]

    litellm_model, endpoint = resolve_target(model)
    if params is None:
        params = target_params(model)
    response = litellm.completion(model=litellm_model, messages=messages,
                                  **params, **endpoint, **kwargs)
    message = response.choices[0].message
    thinking = getattr(message, "reasoning_content", None)
    if not thinking:
        thinking = (getattr(message, "provider_specific_fields", None) or {}).get("reasoning_content")
    return {"text": message.content or "", "thinking": thinking or ""}
