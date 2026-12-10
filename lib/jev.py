"""Model judge via TypeSafe's Jev (System One): typed answers (noul = P(yes), choice,
score) instead of parsed LLM JSON.

Reads JEV_API_KEY. Model and questions (raw System One question dicts) always come
from the experiment config.
"""

import asyncio
import os
import threading
import time

from typesafe_sdk import AsyncTypeSafeClient
from typesafe_sdk._core.errors import TypeSafeError


# One event loop for the whole process, on its own thread. asyncio.run per call left tasks behind and scanned all of
# them on every close (calls got slower and slower); a loop per worker thread leaked file descriptors.
_loop = asyncio.new_event_loop()
threading.Thread(target=_loop.run_forever, daemon=True).start()


def judge_many(states: dict, questions: dict, model: str, concurrency: int) -> dict:
    """states: name -> state (text or JSON object). Returns name -> {question: answer}."""
    async def main():
        sem = asyncio.Semaphore(concurrency)
        async with AsyncTypeSafeClient(api_key=os.environ["JEV_API_KEY"], model=model) as client:
            async def one(state):
                async with sem:
                    return (await client.system_one(state=state, questions=questions)).answers
            return dict(zip(states, await asyncio.gather(*map(one, states.values()))))
    return asyncio.run_coroutine_threadsafe(main(), _loop).result()


def judge_list(states: list, questions: dict, model: str, concurrency: int, retry_seconds: float) -> list:
    """Like judge_many for a list of states; API errors (except 402) are retried with backoff for retry_seconds per call."""
    async def main():
        sem = asyncio.Semaphore(concurrency)
        async with AsyncTypeSafeClient(api_key=os.environ["JEV_API_KEY"], model=model) as client:
            async def one(state):
                async with sem:
                    start, wait = time.time(), 1
                    while True:
                        try:
                            return (await client.system_one(state=state, questions=questions)).answers
                        except TypeSafeError as e:
                            if getattr(e, "status", None) == 402 or time.time() - start > retry_seconds:
                                raise
                            await asyncio.sleep(wait)
                            wait = min(2 * wait, 60)
            return await asyncio.gather(*map(one, states))
    return asyncio.run_coroutine_threadsafe(main(), _loop).result()
