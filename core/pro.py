from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, Iterable, Tuple


@dataclass(frozen=True)
class ProUsage:
    day: str
    calls: int
    input_tokens: int
    output_tokens: int
    usd_estimate: float

    @staticmethod
    def empty(day: str) -> "ProUsage":
        return ProUsage(day=day, calls=0, input_tokens=0, output_tokens=0, usd_estimate=0.0)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "ProUsage":
        return ProUsage(
            day=str(d.get("day") or ""),
            calls=int(d.get("calls") or 0),
            input_tokens=int(d.get("input_tokens") or 0),
            output_tokens=int(d.get("output_tokens") or 0),
            usd_estimate=float(d.get("usd_estimate") or 0.0),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "day": self.day,
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "usd_estimate": float(self.usd_estimate),
        }


def _today() -> str:
    return date.today().isoformat()


def load_pro_usage(path: str) -> ProUsage:
    if not os.path.exists(path):
        return ProUsage.empty(_today())
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            u = ProUsage.from_dict(data)
            if u.day != _today():
                return ProUsage.empty(_today())
            return u
    except Exception:
        return ProUsage.empty(_today())
    return ProUsage.empty(_today())


def save_pro_usage(path: str, usage: ProUsage) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(usage.to_dict(), f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


# Optional built-in rough pricing (USD per 1M tokens). You can override from CLI.
DEFAULT_PRICES_PER_1M: dict[str, Tuple[float, float]] = {
    # Input, Output
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    # Keep unknown models estimate-free unless the user provides prices.
}


def estimate_usd(
    *,
    model: str,
    input_tokens: int,
    output_tokens: int,
    usd_per_1m_input: float | None,
    usd_per_1m_output: float | None,
) -> float:
    in_rate = usd_per_1m_input
    out_rate = usd_per_1m_output
    if in_rate is None or out_rate is None:
        rates = DEFAULT_PRICES_PER_1M.get((model or "").strip())
        if rates:
            in_rate, out_rate = rates
    if in_rate is None or out_rate is None:
        return 0.0
    return (float(input_tokens) / 1_000_000.0) * float(in_rate) + (float(output_tokens) / 1_000_000.0) * float(out_rate)


def can_spend(
    usage: ProUsage,
    *,
    daily_max_calls: int,
    daily_usd_budget: float,
) -> Tuple[bool, str]:
    if daily_max_calls > 0 and usage.calls >= daily_max_calls:
        return False, f"pro> daily call limit reached ({usage.calls}/{daily_max_calls})"
    if daily_usd_budget > 0 and usage.usd_estimate >= daily_usd_budget:
        return False, f"pro> daily budget reached (${usage.usd_estimate:.2f}/${daily_usd_budget:.2f} est.)"
    return True, ""


def _json_request(url: str, *, api_key: str, payload: Dict[str, Any], timeout_s: float = 60.0) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
        raw = resp.read()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError("Unexpected API response")
    return data


def _extract_output_text(resp: Dict[str, Any]) -> str:
    # Prefer the structured output array; fall back to known convenience fields.
    out: list[str] = []

    output = resp.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "output_text":
                    text = part.get("text")
                    if isinstance(text, str) and text:
                        out.append(text)

    if out:
        return "\n".join(out).strip()

    # Some SDKs expose output_text; keep a fallback for raw HTTP.
    ot = resp.get("output_text")
    if isinstance(ot, str):
        return ot.strip()

    return ""


def call_openai_responses(
    *,
    api_key: str,
    model: str,
    messages: Iterable[Dict[str, str]],
    max_output_tokens: int,
    temperature: float,
    top_p: float,
    timeout_s: float = 60.0,
    base_url: str = "https://api.openai.com/v1",
) -> Tuple[str, Dict[str, Any]]:
    url = base_url.rstrip("/") + "/responses"
    payload: Dict[str, Any] = {
        "model": model,
        "input": list(messages),
        "max_output_tokens": int(max_output_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
    }

    start = time.time()
    try:
        resp = _json_request(url, api_key=api_key, payload=payload, timeout_s=timeout_s)
    except urllib.error.HTTPError as e:
        try:
            details = e.read().decode("utf-8", errors="replace")
        except Exception:
            details = ""
        raise RuntimeError(f"OpenAI HTTP {e.code}: {details}".strip()) from e
    except Exception as e:
        raise RuntimeError(f"OpenAI request failed: {e}") from e
    finally:
        _ = start

    text = _extract_output_text(resp)
    usage = resp.get("usage")
    usage_dict = usage if isinstance(usage, dict) else {}
    return text, usage_dict

