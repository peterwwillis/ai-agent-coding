"""LLM generation for docs-rag."""

import json
import urllib.error
import urllib.request
from typing import Optional


def llm_generate(
    prompt: str,
    model: str,
    llm_url: str,
    system: str = "",
    timeout: int = 180,
) -> str:
    """Generate a completion from an LLM via OpenAI-compatible API."""
    url = f"{llm_url}/chat/completions"
    data = json.dumps({
        "model": model,
        "messages": (
            [{"role": "system", "content": system}] if system else []
        ) + [{"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            response = json.loads(resp.read())
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach LLM server at {url}: {exc}") from exc

    choices = response.get("choices", [])
    if not choices:
        raise RuntimeError(f"LLM returned no response for model '{model}'")
    return choices[0].get("message", {}).get("content", "")