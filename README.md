# Agent Journey

从编程基础走向 **Agent 应用开发** 的学习与项目仓库：用 7 天做出一个可投递的 v0.1，再用项目、评测和面试反馈持续迭代。

## 当前目标

- **目标岗位**：Agent 应用开发 / 大模型应用开发 / LLM 应用工程师（实习或初级岗位）
- **学习投入**：每天 8 小时以上
- **投递节点**：Day 6 开始第一批投递
- **主项目 v0.1**：企业制度问答 + 工单处理助手
  - RAG 问答，回答带来源引用
  - 原生 SDK 的工具调用循环（不依赖 Agent 框架）
  - 查工单、创建工单；写操作必须经用户确认
  - 15–20 条小评测：任务成功率、重复运行稳定性、耗时/费用、失败原因

## 7 天进度

| 天数 | 重点 | 当日产出 | 状态 |
|---|---|---|---|
| Day 1 | Python 诊断、Agent 全景图、模型 API、文档切块 | API 调通 + 带来源的 chunks + Agent 六块图 | ✅ 已完成 |
| Day 2 | 手写最小 Agent、推理方式、提示词/上下文、记忆概念 | 原生工具循环 + 一页对比 + 200 字循环说明 | 🟡 代码完成，待口述复述 |
| Day 3 | RAG 最小知识库 | 带引用的问答 + 检索/生成分开评估 | ⬜ |
| Day 4 | RAG + 工具 + 人工确认 + 小评估 | v0.1 核心闭环 + 15–20 条评测记录 | ⬜ |
| Day 5 | 冻结功能、作品包装、简历 | README、演示视频、一页简历 | ⬜ |
| Day 6 | 第一批投递 | 至少 10 个真实投递 | ⬜ |
| Day 7 | 第二批投递、模拟面试、复盘 | 累计约 20 个投递 + 复盘 | ⬜ |

## v0.1 验收清单

- [ ] 20–30 份模拟制度文档完成解析和分块，每个 chunk 带来源
- [ ] 回答带引用；证据不足时明确拒答
- [ ] 至少 3 个工具：检索知识、查工单、创建工单
- [ ] 工具调用由模型发起，Python 校验参数并执行
- [ ] 最多 5 步自动终止；工具异常不会让服务崩溃
- [ ] `create_ticket` 写入前必须经用户确认
- [ ] 有 JSONL 步骤日志：工具、参数摘要、耗时、错误、token（如可得）
- [ ] 15–20 条评测用例和真实结果
- [ ] README、架构图、2–3 分钟演示视频
- [ ] `.env` 未入库，仓库中没有 API key

## 当前技术栈

| 用途 | 当前选择 | 后续升级 |
|---|---|---|
| 语言 | Python | — |
| LLM | OpenAI 兼容接口的原生 SDK | 保持抽象，不绑定单一厂商 |
| 检索 | 小规模 RAG（BM25 或向量检索，按当天可用环境选择） | 混合检索、rerank、pgvector |
| 编排 | 手写工具调用循环 | LangGraph 状态图、checkpointer、人工中断 |
| 界面 | Streamlit 或 CLI 录屏 | FastAPI + 最小前端 |
| 评测 | 15–20 条小评测、重复运行 | 80–100 条分层评测、自动化脚本 |
| 交付 | GitHub + 演示视频 | Docker Compose、在线 demo、trace |

## 仓库结构（随学习逐步长出来）

```text
agent-journey/
├─ README.md
├─ .env.example
├─ .gitignore
├─ requirements.txt
├─ docs/
│  ├─ week-01-plan.md
│  ├─ day1-agent-map.md
│  └─ day2-agent-patterns.md
├─ data/
│  ├─ README.md
│  ├─ synthetic_docs/        # 24 份模拟制度文档
│  └─ chunks.jsonl           # 由切块脚本生成
├─ progress/
│  ├─ day-01.md
│  └─ day-02.md
├─ src/
│  ├─ day1_api_smoke.py
│  ├─ day1_chunk_docs.py
│  └─ day2_minimal_agent.py
└─ tests/
   ├─ test_chunk_docs.py
   └─ test_minimal_agent.py
```

## 配置

1. 复制环境变量模板：`copy .env.example .env`（macOS/Linux 用 `cp`）。
2. 在 `.env` 中填入自己的模型服务地址、模型名和 API key。
3. **不要提交 `.env`**，不要把密钥写进代码、README、截图或日志。

## 快速开始

```powershell
# 在仓库根目录执行
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\day1_api_smoke.py
```

首个脚本会用 `.env` 里的配置调用 DeepSeek，并打印回答、耗时和 token 用量。它关闭了思考模式，适合第一次跑通链路。

### Day 1：把制度文档切成带来源的 chunks

```powershell
.\.venv\Scripts\python.exe src\day1_chunk_docs.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

当前数据：24 份完全虚构的制度文档 → 72 个 chunks。每个 chunk 继承 `doc_id`、标题、部门、生效日期、`allowed_roles` 和源文件路径；块文本带“【制度标题 · 小节】”前缀。数据说明见 [data/README.md](data/README.md)。

### Day 2：手写最小 Agent

```powershell
.\.venv\Scripts\python.exe src\day2_minimal_agent.py
# 换一个问题：
.\.venv\Scripts\python.exe src\day2_minimal_agent.py --question "帮我算一下 (128 + 256) * 3"
```

脚本演示“模型决定调用工具→Python 执行→结果回填→模型继续”的完整循环。它不依赖 LangChain/LangGraph，只用原生 OpenAI 兼容接口。

### Day 3（进行中）：先写一个不调用模型的关键词检索器

```powershell
.\.venv\Scripts\python.exe src\day3_keyword_search.py
.\.venv\Scripts\python.exe src\day3_keyword_search.py --query "发票报销逾期多久不予报销"
```

这是检索的第一小步：把中文切成二字 token，按“查询 token 有多少出现在 chunk 中”打分，返回 top-k。它还不是最终检索方案——下一步会比较 BM25/embedding，并把检索结果交给模型。

## 文档

- [本周学习路线：7 天投递冲刺（文章融合版）](docs/week-01-plan.md)
- [Day 1 图解：Agent 的六个部件](docs/day1-agent-map.md)
- [Day 2：固定工作流、ReAct 与 Plan-and-Execute](docs/day2-agent-patterns.md)
- **[Day 1–2 学习手册：从 API 调用到最小 Agent](docs/day1-2-study-guide.md)**（知识总结、代码地图、自测题与实操任务）
- **[初步阶段学习补充：用《深入理解 AI Agent》第 1–2 章升级认知](docs/stage1-book-supplement.md)**（两个公式、观测/动作空间、Harness 五项功能、上下文工程、护栏与阅读路线）
- [Day 1 学习日志模板](progress/day-01.md)
- [Day 2 学习日志](progress/day-02.md)

## 工作规则

- 不编造指标：没测就写“待测”，测了保留原始结果与局限。
- 只用可公开或合成的数据，不提交真实公司资料、个人信息或用户对话。
- 参考开源代码时遵守许可证并注明出处；只把自己的真实改动写成自己的贡献。
- AI 可以辅助编码，但核心循环、检索和评测必须能自己讲清楚。
- 先完成可演示、可复现的 v0.1，再升级复杂度。

## 后续路线

- **第 2 周**：LangChain → LangGraph（State、节点、边、条件路由、checkpointer）
- **第 3 周**：RAG 深水区（分块、混合检索、rerank、评测扩到 80–100 条）
- **第 4 周**：工程化 v1（FastAPI、SQL、测试、Docker、权限、MCP、trace、部署）
- **第 5 周起**：上下文工程、第二项目、面试深挖

详细学习计划见本地完整路线文档；本仓库以可运行代码和真实评测为准。
