"""Day 1: call DeepSeek through the OpenAI-compatible SDK.

Run from the repository root:
    .venv\\Scripts\\python.exe src\\day1_api_smoke.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value or value.startswith("replace-with"):
        raise RuntimeError(f"请在 .env 中填写 {name}")
    return value


def main() -> int:
    try:
        api_key = require_env("LLM_API_KEY")
        base_url = require_env("LLM_BASE_URL")
        model = require_env("LLM_MODEL")
    except RuntimeError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 1

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=60.0,
        max_retries=2,
    )

    started = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "你是一名耐心、简洁的 AI 学习教练。回答不超过 80 个汉字。",
                },
                {
                    "role": "user",
                    "content": "请用一句话说明：Agent 和普通聊天机器人最大的区别是什么？",
                },
            ],
            max_tokens=200,
            # Day 1 uses non-thinking mode: faster and cheaper for a smoke test.
            extra_body={"thinking": {"type": "disabled"}},
        )
    except Exception as exc:
        # Do not print request headers or environment values.
        print(f"API 调用失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - started
    message = response.choices[0].message
    answer = (message.content or "").strip()
    if not answer:
        print("API 返回了空回答，请检查模型和参数。", file=sys.stderr)
        return 1

    print("模型：", response.model)
    print("回答：", answer)
    print(f"耗时：{elapsed:.2f}s")
    if response.usage is not None:
        print(
            "Tokens：",
            f"input={response.usage.prompt_tokens}, "
            f"output={response.usage.completion_tokens}, "
            f"total={response.usage.total_tokens}",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
