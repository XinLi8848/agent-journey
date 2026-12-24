from __future__ import annotations

import unittest
from types import SimpleNamespace

from src.day2_minimal_agent import calculate, execute_tool, run_agent


def tool_call(name: str, arguments: str, call_id: str = "call_1") -> SimpleNamespace:
    function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(id=call_id, type="function", function=function)


def response(content: str | None = None, tool_calls: list[SimpleNamespace] | None = None) -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeCompletions:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        completions = FakeCompletions(responses)
        self.completions = completions
        self.chat = SimpleNamespace(completions=completions)


class MinimalAgentTests(unittest.TestCase):
    def test_safe_calculator(self) -> None:
        self.assertEqual(calculate("(128 + 256) * 3"), "1152")
        self.assertEqual(calculate("1 / 4"), "0.25")
        with self.assertRaises(ValueError):
            calculate("__import__('os').system('whoami')")
        with self.assertRaises(ValueError):
            calculate("2 ** 100")

    def test_execute_tool_returns_error_text_instead_of_raising(self) -> None:
        self.assertIn("不存在", execute_tool("not_a_tool", "{}"))
        self.assertIn("合法 JSON", execute_tool("calculate", "not-json"))
        self.assertIn("工具执行失败", execute_tool("calculate", '{"expression": "1/0"}'))
        self.assertEqual(execute_tool("calculate", '{"expression": "6*7"}'), "42")

    def test_loop_calls_tool_then_returns_final_answer(self) -> None:
        fake = FakeClient(
            [
                response(tool_calls=[tool_call("calculate", '{"expression": "2+3*4"}')]),
                response(content="结果是 14。"),
            ]
        )
        logs: list[str] = []
        answer = run_agent("2+3*4 是多少？", client=fake, model="fake-model", log=logs.append)

        self.assertEqual(answer, "结果是 14。")
        self.assertEqual(len(fake.completions.calls), 2)
        second_messages = fake.completions.calls[1]["messages"]
        tool_messages = [
            message
            for message in second_messages
            if isinstance(message, dict) and message.get("role") == "tool"
        ]
        self.assertEqual(tool_messages[0]["content"], "14")
        self.assertEqual(tool_messages[0]["tool_call_id"], "call_1")
        self.assertIn("工具调用：calculate", "\n".join(logs))

    def test_tool_error_is_fed_back_to_the_model(self) -> None:
        fake = FakeClient(
            [
                response(tool_calls=[tool_call("calculate", '{"expression": "1/0"}')]),
                response(content="计算失败：不能除以零。"),
            ]
        )
        answer = run_agent("算一下 1/0", client=fake, model="fake-model", log=lambda _: None)
        self.assertIn("计算失败", answer)
        second_messages = fake.completions.calls[1]["messages"]
        tool_messages = [
            message
            for message in second_messages
            if isinstance(message, dict) and message.get("role") == "tool"
        ]
        self.assertIn("工具执行失败", tool_messages[0]["content"])

    def test_loop_stops_at_max_steps(self) -> None:
        fake = FakeClient(
            [
                response(tool_calls=[tool_call("calculate", '{"expression": "1+1"}')]),
                response(tool_calls=[tool_call("calculate", '{"expression": "1+1"}')]),
            ]
        )
        with self.assertRaisesRegex(RuntimeError, "最大步数"):
            run_agent("一直算", client=fake, model="fake-model", max_steps=2, log=lambda _: None)
        self.assertEqual(len(fake.completions.calls), 2)


if __name__ == "__main__":
    unittest.main()
