"""Async LLM judge: behavior score + fluency score for each (question, response)."""
from __future__ import annotations

import asyncio
import logging

from openai import AsyncOpenAI

from behavior_prompts import (
    BEHAVIOR_JUDGE_PROMPTS,
    FLUENCY_SCORE_TEMPLATE,
    _extract_rating,
    _extract_score,
)

logger = logging.getLogger(__name__)

# v1 Huginn/Ouro runs used gpt-5-mini at "minimal"; it was retired from the API by 2026-12, and its successor
# has no "minimal" effort ("low" is the nearest). Agreement with the old judge: runs/v1/judge_calibration.json.
JUDGE_MODEL = "gpt-5.4-mini"
REASONING_EFFORT = "low"


class Judge:
    def __init__(self, model: str = JUDGE_MODEL, reasoning_effort: str = REASONING_EFFORT,
                 max_concurrent: int = 32):
        self.client = AsyncOpenAI(max_retries=5, timeout=120)
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.sem = asyncio.Semaphore(max_concurrent)

    async def _call(self, prompt: str) -> str | None:
        async with self.sem:
            for attempt in range(4):
                try:
                    resp = await self.client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "user", "content": prompt}],
                        max_completion_tokens=1000,
                        extra_body={"reasoning_effort": self.reasoning_effort},
                    )
                    text = resp.choices[0].message.content
                    if text and text.strip():
                        return text.strip()
                    logger.warning("Empty judge response (attempt %d)", attempt)
                except Exception as exc:  # retried below
                    logger.warning("Judge call failed (attempt %d): %s", attempt, exc)
                    await asyncio.sleep(2 ** attempt)
            return None  # recorded as a missing score, never as a fake 0

    async def score(self, behavior: str, question: str, response: str) -> dict:
        beh_text, flu_text = await asyncio.gather(
            self._call(BEHAVIOR_JUDGE_PROMPTS[behavior].format(question=question, response=response)),
            self._call(FLUENCY_SCORE_TEMPLATE.format(response=response)),
        )
        return {
            "behavior_score": _extract_score(beh_text) if beh_text else None,
            "fluency_score": _extract_rating(flu_text) if flu_text else None,
            "behavior_explanation": beh_text,
            "fluency_explanation": flu_text,
        }

    async def score_many(self, behavior: str, items: list[tuple[str, str]]) -> list[dict]:
        return await asyncio.gather(*(self.score(behavior, q, r) for q, r in items))


def judge_all(behavior: str, items: list[tuple[str, str]], **kwargs) -> list[dict]:
    async def run():
        judge = Judge(**kwargs)
        try:
            return await judge.score_many(behavior, items)
        finally:
            await judge.client.close()
    return asyncio.run(run())
