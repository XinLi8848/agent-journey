# Day 1 学习日志

日期：2026-12-24
有效学习时长：

## 今日交付

- [x] GitHub 仓库建立并完成第一次 commit
- [x] 模型 API 调用成功（不提交密钥）
- [x] 20–30 份模拟制度文档切成带来源的 chunk
- [x] 画出 Agent 六块图：模型、上下文/提示词、工具、记忆、检索、循环（见 `docs/day1-agent-map.md`，待用自己的话复述）
- [ ] 写下 Python 诊断中发现的三个缺口

## 今日证据

- 代码/commit：`src/day1_api_smoke.py`、`src/day1_chunk_docs.py`、`tests/test_chunk_docs.py`
- 截图或运行记录：
  - 基础问题：`deepseek-flash` 耗时 0.61s，input=39 / output=24 / total=63 tokens
  - 练习：把问题改为“RAG与微调的区别”后耗时 0.87s，input=35 / output=21 / total=56 tokens
  - 24 份模拟制度文档经切块得到 72 个 chunks，平均 110.3 字符；5 个单元测试通过
- 图示：`docs/day1-agent-map.md`
- 能口头解释的三件事：

## 卡点

- 卡在哪里：
- 已经尝试什么：
- 花了多久：
- 下一步怎么绕过或解决：

## 明日最重要的三件事

1.
2.
3.
