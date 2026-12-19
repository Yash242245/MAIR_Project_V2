# llm_scheduler.py - LLM planner that truly preserves the LLM's chosen order
import os
import json
import time
from groq import Groq
from agent import TOOL_REGISTRY, schedule, expert

KNOWN = sorted({t["fixes"] for t in TOOL_REGISTRY.values()})
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
USE_LLM = os.environ.get("USE_LLM", "1") != "0"
DEFAULT_THRESH = float(os.environ.get("PLAN_THRESH", "0.5"))
SLEEP_SEC = float(os.environ.get("GROQ_SLEEP_SEC", "2.0"))

_DISABLED = False
_CLIENT = None


def _get_client(api_key: str):
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = Groq(api_key=api_key)
    return _CLIENT


def llm_plan_detailed(probs: dict, threshold: float = DEFAULT_THRESH, temperature: float = 0.0):
    """Return a dict with plan, source, model, latency_ms, tokens, and reason."""
    global _DISABLED
    fallback = schedule(probs, threshold)
    base = {
        "plan": fallback,
        "source": "fallback",
        "model": MODEL,
        "latency_ms": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reason": "",
    }

    if not USE_LLM:
        base["source"] = "skipped"
        return base

    key = os.environ.get("GROQ_API_KEY")
    if not key or _DISABLED:
        if not key:
            print("DEBUG: GROQ_API_KEY not found in environment")
        return base

    rounded = {k: round(float(v), 4) for k, v in probs.items()}
    prompt = (
        "You are an image restoration planner. "
        f"Given predicted degradation probabilities: {json.dumps(rounded)}. "
        f"Known degradations are: {KNOWN}. "
        f"Include every degradation (excluding 'clean') whose probability is >= {threshold}. "
        "Decide the best sequential execution ORDER considering physical interactions "
        "(for example: removing noise/blocking before sharpening, handling exposure/haze appropriately). "
        "If none meet the threshold, return an empty plan. "
        'Respond with JSON only: {"plan": ["deg1", "deg2"], "reason": "brief explanation"}'
    )

    client = _get_client(key)
    for attempt in range(4):
        try:
            t0 = time.perf_counter()
            resp = client.chat.completions.create(
                model=MODEL,
                response_format={"type": "json_object"},
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            content = resp.choices[0].message.content
            data = json.loads(content)
            raw_plan = data.get("plan", None)

            if not isinstance(raw_plan, list):
                print("DEBUG: LLM 'plan' is not a list:", raw_plan)
                break

            # Preserve the LLM's EXACT chosen order (only deduplicate & drop 'clean')
            cleaned = [d for d in dict.fromkeys(raw_plan) if isinstance(d, str) and d != "clean"]
            if all(d in KNOWN for d in cleaned):
                usage = getattr(resp, "usage", None)
                ptok = int(getattr(usage, "prompt_tokens", 0) or 0)
                ctok = int(getattr(usage, "completion_tokens", 0) or 0)
                if SLEEP_SEC > 0:
                    time.sleep(SLEEP_SEC)
                return {
                    "plan": cleaned,
                    "source": "llm",
                    "model": MODEL,
                    "latency_ms": round(latency_ms, 2),
                    "prompt_tokens": ptok,
                    "completion_tokens": ctok,
                    "reason": str(data.get("reason", "")),
                }

            print("DEBUG: LLM returned invalid degradation names:", cleaned)
            break

        except Exception as e:
            msg = repr(e)
            print(f"DEBUG: LLM error (attempt {attempt + 1}): {msg[:300]}")
            if "429" in msg:
                if "per day" in msg or "TPD" in msg:
                    print("DEBUG: daily limit reached; disabling LLM for rest of run")
                    _DISABLED = True
                    break
                time.sleep(15 * (attempt + 1))
            else:
                time.sleep(2 * (attempt + 1))

    return base


def llm_plan(probs: dict, threshold: float = DEFAULT_THRESH):
    """Backward-compatible wrapper returning (plan, source)."""
    res = llm_plan_detailed(probs, threshold=threshold)
    return res["plan"], res["source"]


def run_agent_llm(image, classify_fn, threshold: float = DEFAULT_THRESH,
                  use_retry: bool = False, profile: str = "v2"):
    probs = classify_fn(image)
    res = llm_plan_detailed(probs, threshold=threshold)
    restored = image.copy()
    for degradation in res["plan"]:
        restored, _ = expert(
            restored, degradation, classify_fn=classify_fn,
            use_retry=use_retry, profile=profile
        )
    return restored, res["plan"], res["source"]