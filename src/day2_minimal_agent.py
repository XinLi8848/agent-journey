"""Day 2: a minimal tool-calling agent, written without an agent framework.

Flow:
    user question -> model -> (optional tool calls) -> tool results -> model ... -> final answer

The model decides whether to call a tool. Python validates the arguments, executes
the function, and puts the result back into the conversation as a "tool" message.
The loop stops when the model returns text without tool calls, or after max_steps.

Run from the repository root:
    .venv\\Scripts\\python.exe src\\day2_minimal_agent.py
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from openai import OpenAI


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DEFAULT_QUESTION = "请查一下现在的时间，并计算 125 × 48 等于多少。把两个结果都告诉我。"
SYSTEM_PROMPT = """你是一个用于学习的最小 Agent。
你需要当前时间或精确计算时，必须调用提供的工具，不能自己猜测或心算后声称是工具结果。
拿到工具结果后，用中文简洁地回答用户。
如果工具返回错误，请检查参数后重试，或向用户说明失败原因。"""

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "计算只包含数字、括号和 + - * / // % ** 的数学表达式。"
                "不要用它查询事实或执行代码。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "例如：(128 + 256) * 3",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取服务器当前的日期、时间和星期。不接收任何参数。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate_math(node: ast.AST) -> int | float:
    """Safely evaluate a tiny arithmetic AST; never use eval on model output."""
    if isinstance(node, ast.Expression):
        return _evaluate_math(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError("只允许数字常量")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_evaluate_math(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _evaluate_math(node.left)
        right = _evaluate_math(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 20:
            raise ValueError("指数绝对值不能超过 20")
        result = _BINARY_OPS[type(node.op)](left, right)
        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError("计算结果不是有限数字")
        return result
    raise ValueError("表达式只允许数字、括号和 + - * / // % **")


def calculate(expression: str) -> str:
    """Evaluate a simple arithmetic expression."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression 不能为空")
    if len(expression) > 200:
        raise ValueError("表达式不能超过 200 个字符")
    result = _evaluate_math(ast.parse(expression, mode="eval"))
    if isinstance(result, float):
        if result.is_integer():
            return str(int(result))
        return f"{result:.10g}"
    return str(result)


def get_current_time() -> str:
    """Return the server's current local date, time and weekday."""
    now = datetime.now().astimezone()
    weekdays = "一二三四五六日"
    zone = now.tzname() or ""
    return f"{now:%Y-%m-%d %H:%M:%S} 星期{weekdays[now.weekday()]} {zone}".strip()


TOOL_IMPLEMENTATIONS: dict[str, Callable[..., str]] = {
    "calculate": calculate,
    "get_current_time": get_current_time,
}


def execute_tool(name: str, raw_arguments: str) -> str:
    """Validate arguments, run one tool, and turn failures into feedback for the model."""
    try:
        arguments = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as exc:
        return f"工具执行失败：参数不是合法 JSON（{exc.msg}），请检查后重试。"
    if not isinstance(arguments, dict):
        return "工具执行失败：参数必须是 JSON 对象。"
    implementation = TOOL_IMPLEMENTATIONS.get(name)
    if implementation is None:
        return f"工具执行失败：不存在名为 {name!r} 的工具。"
    try:
        result = implementation(**arguments)
    except TypeError as exc:
        return f"工具执行失败：参数与工具说明不匹配（{exc}）。"
    except Exception as exc:
        return f"工具执行失败：{type(exc).__name__}: {exc}"
    return str(result)


def run_agent(
    question: str,
    *,
    client: Any,
    model: str,
    max_steps: int = 5,
    log: Callable[[str], None] = print,
) -> str:
    """Run the agent loop until a final answer or max_steps."""
    if max_steps < 1:
        raise ValueError("max_steps 必须至少为 1")

    messages: list[Any] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for step in range(1, max_steps + 1):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=500,
            # DeepSeek defaults to thinking mode. This first loop uses non-thinking
            # mode, so there is no reasoning_content to carry back on later turns.
            extra_body={"thinking": {"type": "disabled"}},
        )
        message = response.choices[0].message
        tool_calls = list(getattr(message, "tool_calls", None) or [])
        content = (message.content or "").strip()

        if content:
            log(f"[步骤 {step}] 模型：{content}")
        if not tool_calls:
            if not content:
                raise RuntimeError("模型既没有返回回答，也没有调用工具")
            return content

        # Append the assistant message that requested the tools. The following
        # tool messages must reference the same tool_call_id values.
        messages.append(message)
        for call in tool_calls:
            name = call.function.name
            arguments = call.function.arguments or "{}"
            log(f"[步骤 {step}] 工具调用：{name}({arguments})")
            result = execute_tool(name, arguments)
            log(f"          工具结果：{result}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                }
            )

    raise RuntimeError(f"已达到最大步数 {max_steps}，仍未得到最终回答")


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value or value.startswith("replace-with"):
        raise RuntimeError(f"请在 .env 中填写 {name}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Day 2 最小工具调用 Agent（不依赖框架）")
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--max-steps", type=int, default=5)
    args = parser.parse_args()

    try:
        client = OpenAI(
            api_key=require_env("LLM_API_KEY"),
            base_url=require_env("LLM_BASE_URL"),
            timeout=60.0,
            max_retries=2,
        )
        model = require_env("LLM_MODEL")
    except Exception as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 1

    print(f"用户：{args.question}")
    try:
        answer = run_agent(
            args.question,
            client=client,
            model=model,
            max_steps=args.max_steps,
        )
    except Exception as exc:
        print(f"运行失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"\n最终回答：{answer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
