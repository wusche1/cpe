"""Free-text LLM judge via OpenRouter (prefer lib/jev.py when the verdict is typed).

Reads OPEN_ROUTER_API_KEY. Model and prompts always come from the experiment config.
Default judge (configs): openai/gpt-5.6-luna.
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def judge_json(model: str, system_prompt: str, user_prompt: str,
               max_tokens: int, max_retries: int = 6, timeout: float = 300.0, extra: dict = None):
    """One judged call, response parsed as JSON (retries on HTTP/parse errors). With `extra` (further request fields,
    e.g. {"reasoning": {"effort": "low"}}) the reply is returned as plain text instead."""
    headers = {'Authorization': f"Bearer {os.environ['OPEN_ROUTER_API_KEY']}"}
    payload = {
        'model': model,
        'messages': [{'role': 'system', 'content': system_prompt},
                     {'role': 'user', 'content': user_prompt}],
        'max_tokens': max_tokens,
        **({'response_format': {'type': 'json_object'}} if extra is None else extra),
    }
    last_err = None
    for attempt in range(max_retries):
        try:
            r = requests.post(OPENROUTER_URL, json=payload, headers=headers,
                              timeout=timeout)
            r.raise_for_status()
            content = r.json()['choices'][0]['message']['content']
            return json.loads(content) if extra is None else content.strip()
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"judge failed after {max_retries} retries: {last_err}")


def judge_many(tasks: dict, model: str, system_prompt: str, max_tokens: int,
               concurrency: int = 16, extra: dict = None) -> dict:
    """tasks: name -> user_prompt. Returns name -> parsed JSON verdict (plain text with `extra`, see judge_json)."""
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {name: pool.submit(judge_json, model, system_prompt, prompt,
                                     max_tokens, extra=extra)
                   for name, prompt in tasks.items()}
        return {name: f.result() for name, f in futures.items()}
