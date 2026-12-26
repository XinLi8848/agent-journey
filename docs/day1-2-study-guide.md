# Day 1–2 学习手册：从一次 API 调用到一个最小 Agent

> 对应仓库：[XinLi8848/agent-journey](https://github.com/XinLi8848/agent-journey)  
> 适用：刚学完 Day 1、Day 2，希望把“知识”和“代码”真正连起来的人。  
> 目标：读完之后，你不只会运行脚本，还能讲清原理、指出代码在哪里做这件事、改得动、写得出，并知道**自己现在还不能声称会什么**。

## 怎么用这份文档

建议分三遍，不要一口气只“看完”：

1. **第一遍（约 30 分钟）**：读第 1–3 节，只看图和每节的小结，回答“我现在应该会什么”。
2. **第二遍（约 60–90 分钟）**：打开源码，按第 4 节的代码地图逐块对照；边读边运行。
3. **第三遍（约 40 分钟）**：合上文档，做第 5 节自测题和第 6 节实操任务；答不出来的回到对应章节。

最终检验标准不是“读过”，而是下面四件事都能做到：

- **说得出**：不看笔记能用自己的话解释概念。
- **找得到**：能把概念指到具体文件、函数和消息字段上。
- **改得动**：会改提示词、参数、工具和测试，并观察结果变化。
- **说得清**：能用 1–3 分钟向面试官讲清“我做了什么、为什么、局限是什么”。

---

## 1. 两天之后，你应该站在哪里

### 1.1 一句话总结

这两天你完成了三段最小闭环的原料和骨架：

1. **会调用模型**：通过 OpenAI 兼容 SDK 调用 DeepSeek；会读 `content`、`usage`，理解 `messages`、`max_tokens` 和关闭思考模式。
2. **会把知识做成可检索的原料**：把 24 份带元数据的 Markdown 制度文档按小节切成 72 个 chunks，写成 JSONL。
3. **会写最小 Agent 循环**：模型根据工具 schema 决定调用 `calculate` 或 `get_current_time`，Python 执行后把结果以 `tool` 消息回填，再让模型生成最终回答；最多 5 步，工具错误可回传。

> **注意：现在还没有 RAG。**  
> 你已经有“文档 → chunks”的数据处理部分，但还没有“用户问题 → 检索相关 chunks → 放进上下文 → 带引用回答”的完整流程。Day 3 才会把这个缺口补上。不要现在就在简历里写“我做了 RAG 项目”；准确的写法是“完成了知识库切块和最小工具调用 Agent”。

### 1.2 总图：这两天搭好的部分和还没搭的部分

```mermaid
flowchart LR
    D["24 份模拟制度 Markdown<br/>带 YAML 元数据"] --> C["day1_chunk_docs.py"]
    C --> J["data/chunks.jsonl<br/>72 个 chunks"]
    J -. "Day 3：检索" .-> R["检索器<br/>BM25 / embedding"]
    R -. "把相关片段放入上下文" .-> A["run_agent 循环"]

    U["用户问题"] --> A
    A --> M["DeepSeek 模型<br/>deepseek-flash"]
    M -->|"tool_calls"| T["execute_tool<br/>Python 执行"]
    T -->|"role=tool 结果"| A
    M -->|"没有 tool_calls"| O["最终回答"]

    subgraph "已完成：Day 1–2"
        D
        C
        J
        U
        A
        M
        T
        O
    end
    subgraph "下一步：Day 3"
        R
    end
```

### 1.3 能力清单：哪些必须会，哪些只需知道

| 层级 | 内容 | 你应该达到的水平 |
|---|---|---|
| **A. 必须能讲清** | LLM API 的输入/输出结构；`messages` 四种角色；上下文窗口；token；工具调用循环；`tool_calls` 与 `tool_call_id`；停止条件；chunk 与元数据；当前局限 | 不看笔记能画出流程，回答“为什么” |
| **A. 必须能上手** | 配 `.env`；运行三个脚本；跑测试；改提示词/参数；读 JSONL；把一个报错定位到代码 | 独立运行、独立改一个小地方 |
| **B. 先知道即可** | embedding、向量检索、BM25、rerank、LangChain/LangGraph、MCP、长期记忆、评测框架 | 能说出“下一步学它做什么”即可，今天不要求实现 |
| **C. 必须避免的误解** | 工具结果来自模型记忆；存进去模型就知道；有 chunk 就等于有 RAG；循环上限只有 `max_steps` 就够；关闭思考模式没有代价 | 见第 3.4 节“常见误解” |

### 1.4 现在你**不应该**声称会的东西

- “我熟悉 LangChain/LangGraph”：还没有用过。
- “我做过 RAG 问答系统”：还没有检索、上下文组装、引用、拒答和评测。
- “我做过生产级 Agent”：当前没有持久状态、真实业务工具、权限、人工审批、监控和评测。
- “我精通大模型原理”：只用了 API，没有训练或微调模型。

诚实地描述当前进度，比夸大会更容易通过面试：

> “我用原生 SDK 从零实现了一个最小工具调用 Agent，并独立完成了带元数据的知识库切块；接下来正在补 RAG 的检索、引用和评测。”

---

## 2. Day 1 知识：模型调用与 RAG 数据准备

### 2.1 先理解：模型、对话和上下文

#### 模型本身不做的事

- 模型不执行 Python 函数；它只会生成文本或结构化的“调用工具请求”。
- 模型不自动读取你的数据库、文件或互联网；你不放进去，它看不到。
- 在这个 Chat Completions 接口里，**服务端不会替你保存上一轮对话**。每次请求你都要把需要的历史 `messages` 一起传过去，模型才能“看见”之前聊过什么。

#### 一次请求里的四种常见角色

| role | 谁写的 | 作用 | 本项目中的例子 |
|---|---|---|---|
| `system` | 开发者 | 设定身份、规则、输出要求 | “你是一个用于学习的最小 Agent……” |
| `user` | 用户 | 当前的问题或任务 | “请查一下现在的时间……” |
| `assistant` | 模型 | 模型的回答，或**带 `tool_calls` 的请求** | 模型返回：请调用 `calculate` |
| `tool` | 你的程序 | 工具执行结果，供模型继续推理 | `"6000"`、`"2026-12-24 ..."` |

> 工具消息必须通过 `tool_call_id` 和上一条 `assistant` 消息里的工具调用一一对应。它们不是普通聊天内容，而是同一轮工具调用协议的一部分。

#### 什么是“上下文”

**上下文 = 这一次模型调用实际能看到的所有 token 信息**，由你通过 `messages`、`tools` 等参数传进去，不只是用户最后那句话。

```
本次调用给模型看的内容（示意）
┌──────────────────────────────────┐
│ system：你是……规则是……            │
│ user：请查一下现在的时间……         │
│ assistant：我要调用 get_current_time │
│ tool：2026-12-24 21:43:00 星期四  │
│ assistant：我要调用 calculate       │
│ tool：6000                         │
└──────────────────────────────────┘
                 ↓
             模型生成最终回答
```

这些内容是**程序拼出来传过去的**。因此你可以控制：放哪些历史、放哪些工具说明、放哪些检索片段、何时裁剪。上下文窗口有上限；即使窗口很长，塞入过多无关内容也会降低准确性——这就是后面“上下文工程”要解决的问题。

### 2.2 一次 DeepSeek API 调用的结构

对照 [`src/day1_api_smoke.py`](../src/day1_api_smoke.py)：

| 代码位置 | 在做什么 | 你必须理解的点 |
|---|---|---|
| 第 18–19 行 | `ROOT` + `load_dotenv` | 找对 `.env` 路径，把配置读进环境变量；密钥不写进代码 |
| 第 22–26 行 | `require_env` | 检查变量存在，且不是 `replace-with...` 占位符 |
| 第 38–43 行 | `OpenAI(api_key=..., base_url=...)` | 用 OpenAI 兼容 SDK；实际请求发到 DeepSeek 的服务地址 |
| 第 47–62 行 | `client.chat.completions.create(...)` | 输入：模型、消息、最大输出 token、DeepSeek 的思考模式开关 |
| 第 63–66 行 | 捕获异常 | 只打印错误类型和信息，不打印请求头/密钥 |
| 第 68–84 行 | 取回答、耗时、token | `response.choices[0].message.content`；`response.usage` |

#### 请求侧的关键字段

- `model`：使用哪个模型，例如 `deepseek-flash`。
- `messages`：按顺序发给模型的消息列表。
- `max_tokens=200`：限制**输出**长度；不会限制输入长度，也不等于 `input+output` 的上限。
- `extra_body={"thinking": {"type": "disabled"}}`：DeepSeek 特有参数，关闭思考模式。SDK 的 `extra_body` 会把不属于 OpenAI 标准参数的内容一起放进请求体。
- `timeout=60.0`、`max_retries=2`：客户端超时和 SDK 层重试。它们不能替代你自己的业务重试、幂等和降级设计。

#### 响应侧的关键字段

```python
response.model                              # 实际响应的模型名
response.choices[0].message.content         # 最终文本（可能为空）
response.choices[0].message.tool_calls      # 需要调用的工具，可能为 None
response.usage.prompt_tokens                # 输入 token
response.usage.completion_tokens            # 输出 token
response.usage.total_tokens                 # 总计
```

#### 为什么要记录 token 和耗时

- 面试时“效果”不只有正确率，还包括**成本**和**延迟**。
- 同样的任务，提示词变长、工具结果变长、循环次数变多，都会让 token/费用上升。
- 后面做评测时，每个任务都应记录耗时和 token，形成可比较的数据。

#### DeepSeek 思考模式：现在为什么关掉

DeepSeek 的思考模式默认开启。开启时，模型会在最终回答前产生 `reasoning_content`（思维链）；当请求同时携带 `tools` 时，**后续所有请求都必须把历史 `reasoning_content` 原样回传**，否则 API 会报 400。[官方说明](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)

为了把 Day 1–2 的注意力放在“消息协议、工具循环”本身，我们暂时关闭了思考模式：

- 成本更低、速度更快；
- 没有 `reasoning_content` 回传问题；
- 仍然可以调用工具。

这不是说思考模式没用。以后需要更强推理时可以打开，但必须相应处理 `reasoning_content` 的持久化与回传；这是后续的工程点。

### 2.3 RAG 的第一段：把文档变成可引用的 chunks

#### 完整 RAG 是什么（现在只完成左半部分）

```text
离线的知识准备（已完成 Day 1）
文档 → 解析 → 清洗 → 分块 → 元数据 → （后续）embedding/索引

在线的问答（Day 3 才做）
用户问题 → 检索相关 chunks → 组装上下文 → 模型生成 → 引用/拒答 → 评测
```

#### 为什么不能把 24 份文档整个放进上下文

- 文档变多时，token 成本和延迟会上升，且上下文有窗口上限；
- 太多无关内容会分散模型注意力，降低答案准确性；
- 整篇文档无法说明“答案是哪段依据”；
- 没有权限过滤和生效日期控制，会把不该看的/已过期的内容混进去。

分块的目标：**把知识切成小而完整、能定位、能引用的单元**。

#### 本项目的文档结构

每份文档开头是 YAML frontmatter：

```yaml
---
doc_id: IT-001
title: 办公网络与 VPN 使用规范
department: IT 运维部
category: IT 运维
effective_date: "2026-01-01"
version: "1.0"
allowed_roles:
  - employee
  - it_support
  - security
---
```

然后是一级标题和若干 `##` 小节。**元数据不是装饰**：

| 字段 | 以后用来做什么 |
|---|---|
| `doc_id` / `chunk_id` | 唯一标识，方便引用、评测、找 bug |
| `title` / `section` | 给模型和用户看“依据来自哪份制度哪一节” |
| `department` / `category` | 定位责任部门、按业务范围筛选 |
| `effective_date` / `version` | 处理多版本、过期、冲突；简历可写“可追溯” |
| `allowed_roles` | 做权限过滤：不是每个员工都能看全部制度 |
| `source_path` | 从 chunk 回到原文，便于核查与引用 |

#### 切块流程：逐函数对照

文件：[`src/day1_chunk_docs.py`](../src/day1_chunk_docs.py)

1. **`parse_document`（第 34–51 行）**
   - 检查是否以 `---` 开头；
   - 用 `split("---", 2)` 分为 frontmatter 和正文；
   - `yaml.safe_load` 解析元数据，检查必填字段；
   - 把日期和版本转成字符串；
   - 返回 `(metadata, body)`。

2. **`split_sections`（第 54–81 行）**
   - 丢弃一级标题 `#`（它只是标题，不是知识内容）；
   - 按 `##` 把正文拆成小节；
   - 保留小节名（如“接入规则”“故障处理”）；
   - 没有 `##` 时退化为整篇一个“正文”小节。

3. **`_sentence_units`（第 84–95 行）**
   - 按空行分段落；
   - 用正则按中文句号、问号、感叹号、分号、英文句末标点和换行切句；
   - 保留标点，不丢句尾信息。

4. **`chunk_text`（第 98–146 行）**
   - 贪心把整句装进一个 chunk，直到再加下一句就超过 `max_chars`；
   - 下一块从上一块末尾若干整句的重叠部分开始（`overlap`，默认 60 字符）；
   - 如果单句本身超过上限，就按字符硬切（第 118–127 行）；
   - 保证每次至少前进，不会陷入无限循环（第 141–144 行）。

5. **`build_document_chunks`（第 149–184 行）**
   - 每个小节加前缀：`【制度标题 · 小节】\n`；
   - 预留前缀长度：`available = max_chars - len(prefix)`；
   - 生成 `chunk_id = doc_id-序号`，如 `IT-001-001`；
   - 把元数据、来源、正文、字符数写进 chunk。

6. **`load_documents` / `write_chunks`（第 187–210 行）**
   - 只读 `*.md`；按文件名排序；
   - 拒绝重复的 `doc_id`；
   - 一行一个 JSON 写入 `data/chunks.jsonl`。

#### 为什么用 JSONL

JSONL = 每行一个独立的 JSON 对象。它适合“记录集合”：

- 可以一行一行追加或读取，不需要把整个文件解析成一个大数组；
- 人眼可检查，Python 标准库 `json` 可直接读写；
- 后面的评测、检索、微调/索引都能复用。

#### 当前真实数据（不要夸大）

- 24 份虚构文档、5 类（IT、HR、财务、客服、安全）；
- 72 个 chunks，每个文档恰好 3 个；
- chunk 字符数 66–165，中位数 109，平均约 110；
- 默认 `max_chars=360`、`overlap=60`；
- **当前所有小节都短于上限，所以“重叠切分”和“超长句硬切”没有在真实数据上触发**，只在单元测试里验证过。以后文档变长、做检索评测时，要重新看效果。

#### 一个 chunk 长什么样

```json
{
  "chunk_id": "FIN-001-001",
  "doc_id": "FIN-001",
  "title": "采购申请与审批权限",
  "section": "先审批后采购",
  "department": "财务部",
  "effective_date": "2026-01-01",
  "allowed_roles": ["employee", "finance", "manager"],
  "text": "【采购申请与审批权限 · 先审批后采购】\n所有采购须先在 OA 提交……",
  "char_count": 122
}
```

#### 这部分的知识边界

- 会解释为什么分块、怎么分块、元数据什么用；
- 能运行脚本并检查结果；
- **还不会**检索、embedding、rerank、引用、拒答、评测 —— 那是 Day 3 及以后。

---

## 3. Day 2 知识：工具调用循环到底怎么跑

### 3.1 最小 Agent 的骨架

文件：[`src/day2_minimal_agent.py`](../src/day2_minimal_agent.py)

```text
① 组装 messages：system + user
② 调模型，并把工具 schema 一起给它
③ 模型没有 tool_calls → 返回 content → 结束
④ 模型有 tool_calls → 把 assistant 消息加入 messages
⑤ 对每个 tool_call：取 name / arguments，执行工具
⑥ 把工具结果以 role="tool"、对应 tool_call_id 加入 messages
⑦ 回到 ②；最多 max_steps 轮
```

**模型决定“调用什么工具、传什么参数”，Python 负责“校验、执行、记录、返回”。** 模型不会直接执行任何函数。

### 3.2 工具 schema：模型看到的是什么

在 `TOOLS`（第 40–69 行）里，每个工具是一个 JSON schema：

```python
{
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "计算只包含数字、括号和 + - * / // % ** 的数学表达式。不要用它查询事实或执行代码。",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "例如：(128 + 256) * 3"
                }
            },
            "required": ["expression"]
        }
    }
}
```

四个要点：

- **name**：模型调用时用的精确名字，必须和 `TOOL_IMPLEMENTATIONS` 的 key 一致；
- **description**：告诉模型什么时候用、什么时候不用；写得含糊，模型就容易选错；
- **parameters**：JSON Schema，告诉模型参数名、类型、必填项；
- **required**：模型应按它填，但模型不保证永远填对，所以 Python 还要校验。

`tool_choice="auto"`（第 175 行）表示由模型决定不调用、调用一个或同时调用多个工具。在我们的真实运行里，模型在第 1 步同时调用了 `get_current_time` 和 `calculate`。

### 3.3 消息协议：为什么必须按这个顺序 append

真实的一次运行变成下面这样的消息状态（简化）：

```text
[1] system: 你是一个用于学习的最小 Agent……
[2] user: 请查一下现在的时间，并计算 125 × 48 等于多少。
[3] assistant: tool_calls=[
        {id:"call_A", name:"get_current_time", arguments:"{}"},
        {id:"call_B", name:"calculate", arguments:"{\"expression\":\"125 * 48\"}"}
    ]
[4] tool (tool_call_id="call_A"): 2026-12-24 21:43:00 星期四 中国标准时间
[5] tool (tool_call_id="call_B"): 6000
        ↓ 第二次调用模型
[6] assistant: 现在时间是……；125 × 48 = 6000。
```

代码第 194 行先 `messages.append(message)`（保留 [3]），随后第 201–207 行按每个 `tool_call_id` 生成 [4]、[5]。**顺序和 ID 配对是协议要求，不是风格问题。**

如果缺少 assistant 的 `tool_calls` 消息，只放 tool 消息，API 不知道这条结果是在回应谁；如果 `tool_call_id` 不匹配、少了某个工具的返回，或把两个工具的结果顺序乱了，API 会拒绝请求。一个工具调用对应一条 `tool` 消息，必须在同一轮全部回填后，才发起下一次模型调用。

为什么两个工具结果都要回填？因为第 1 步模型同时发出了两个调用；它下一步需要两个结果才能组织最终回答。我们的代码用 `for call in tool_calls` 逐一处理，正是这个原因。

### 3.4 工具执行：安全计算器与错误处理

#### `calculate`：为什么不用 `eval`

模型生成的参数不可信。`eval("__import__('os').system(...)")` 能执行任意代码，绝不能用在工具里。

我们的 `_evaluate_math`（第 83–102 行）只允许 AST 里出现：

- 数字常量（排除 bool）；
- 一元 `+`/`-`；
- 二元 `+ - * / // % **`；
- 指数绝对值 ≤ 20；表达式长度 ≤ 200；
- 结果必须是有限浮点数或整数。

遇到 `__import__`、变量名、下标、属性访问、函数调用，全部拒绝。`calculate` 的捕获会把失败变成字符串返回给模型。**安全计算器不是“禁止所有复杂算式”，而是明确只支持可证明安全的一小部分。**

#### `get_current_time`

返回服务器当前带时区的日期、时间和星期，不接受参数。它是真实系统时间，不是模型“回忆”出来的。

#### `execute_tool`（第 133–150 行）的四条路径

1. 参数不是合法 JSON → 返回错误文本，让模型修正；
2. 参数不是 JSON 对象 → 返回错误；
3. 工具名不存在 → 返回错误；
4. 执行时抛异常（缺参、类型错、除零等）→ 捕获并返回错误文本。

**工具执行失败不应让 Agent 进程直接崩掉。** 把错误作为 Observation 交还给模型，模型可以重试或向用户说明。这与“无限静默重试”不同：后续还要有限重试、超时和次数上限。

### 3.5 循环怎么停下来

`run_agent`（第 153–209 行）的停止逻辑：

- 模型返回 `tool_calls` 为空且有 `content` → 返回最终答复；
- 模型返回空内容且没有工具调用 → 抛 `RuntimeError`；
- 达到 `max_steps` 仍有工具调用 → 抛“已达到最大步数”；
- `max_steps` 限制的是**模型调用轮数**，不是工具调用次数。一次模型响应里可能有 2 个工具调用，仍算 1 步。

当前不足（要主动说出来）：

- 没有 token/费用预算；
- 没有总耗时上限；
- 没有检测“模型反复调用同一个失败工具”；
- 没有跨多次运行的持久状态；
- 没有面向用户的优雅兜底，只是抛错。

### 3.6 记忆 ≠ 上下文

- `messages` 在 `run_agent` 内创建，是**本次运行的上下文**；运行结束就随进程消失。
- 没有把对话写入数据库或文件，因此再运行一次不会记得上次内容。
- 长期记忆必须“保存 + 以后检索回上下文”两件事都做；只写入数据库并不会让模型自动知道。

### 3.7 为什么用 FakeClient 测试

真实测试若每次都调模型，会：慢、花钱、结果不稳定（温度/模型更新），还难以覆盖异常路径。测试用 `FakeClient` 代替真实模型，按脚本返回“第一次我要调用 calculate”“第二次我说答案是 14”，就能确定性地检查：

- 循环是否调用了两次模型；
- 是否把 `tool_call_id` 对应的结果回填；
- 工具报错是否作为文本回到模型；
- 达到 `max_steps` 是否停止；
- 安全计算器是否拒绝恶意表达式和超大指数。

这是**依赖注入 / 替身测试**的入门：`run_agent` 只依赖一个“能调用 `.chat.completions.create` 的对象”，所以真客户端和假客户端都能传进去。

---

## 4. 代码地图：从入口到关键行

### 4.1 `src/day1_api_smoke.py`

| 位置 | 看什么 | 读完要能回答 |
|---|---|---|
| 18–19 | 找到仓库根目录，加载 `.env` | 为什么路径要用 `Path(__file__).resolve().parents[1]`？ |
| 22–26 | 环境变量检查 | 占位符为什么也要检查？ |
| 38–43 | 创建 OpenAI 兼容客户端 | `base_url` 指向哪里？SDK 会自动拼接路径吗？ |
| 47–62 | 发请求 | system/user 各写了什么？`extra_body` 为什么必要？ |
| 69–84 | 取结果、打印 usage | `max_tokens` 限制的是输入还是输出？ |
| 88–89 | 入口 | 为什么用 `raise SystemExit(main())`？退出码表示什么？ |

### 4.2 `src/day1_chunk_docs.py`

| 位置 | 函数 | 一句话职责 |
|---|---|---|
| 34–51 | `parse_document` | 解析 frontmatter，校验必填元数据 |
| 54–81 | `split_sections` | 丢弃 H1，按 H2 拆小节 |
| 84–95 | `_sentence_units` | 把段落变成带标点的句子列表 |
| 98–146 | `chunk_text` | 按 `max_chars` 贪心装块，带 overlap、长句硬切 |
| 149–184 | `build_document_chunks` | 加标题前缀、稳定 ID，继承元数据 |
| 187–203 | `load_documents` | 读目录、检查重复 doc_id、计算源路径 |
| 206–210 | `write_chunks` | 写 JSONL |
| 213–249 | `main` | 命令行参数、汇总统计、写文件 |

### 4.3 `src/day2_minimal_agent.py`

| 位置 | 看什么 | 读完要能回答 |
|---|---|---|
| 35–38 | `SYSTEM_PROMPT` | 系统提示如何约束模型必须用工具、不能编造？ |
| 40–69 | `TOOLS` | 工具名称、描述、参数 schema 各在哪？ |
| 83–116 | `_evaluate_math` / `calculate` | 白名单是哪几类 AST 节点？为什么不用 eval？ |
| 119–124 | `get_current_time` | 为什么说它是工具结果，不是模型记忆？ |
| 127–130 | `TOOL_IMPLEMENTATIONS` | 工具名到 Python 函数的映射 |
| 133–150 | `execute_tool` | 非法参数、未知工具、执行异常怎么处理？ |
| 153–209 | `run_agent` | 循环、消息顺序、停止条件、日志 |
| 219–250 | `main` | 命令行参数、错误处理、退出码 |

### 4.4 测试文件

- [`tests/test_chunk_docs.py`](../tests/test_chunk_docs.py)：frontmatter、小节切分、chunk 上限、元数据继承、真实 24 份数据不变量。
- [`tests/test_minimal_agent.py`](../tests/test_minimal_agent.py)：安全计算、工具错误文本、两轮循环、错误回填、max_steps 停止。

读测试时问自己：**这条测试在防止什么回归？** 例如 `test_loop_stops_at_max_steps` 防止未来改循环时把终止条件弄丢。

---

## 5. 自测：先自己答，再看答案

### 5.1 概念题（必须能口述）

1. **Agent 和普通 LLM 对话最大的区别是什么？**
   <details><summary>参考答案</summary>
   普通对话是“输入→生成回复”。Agent 把模型放进一个循环：模型根据上下文决定下一步动作（调用工具或回答），外部执行后把结果作为新观察回填，模型再决定下一步，直到完成或达到停止条件。关键是模型能影响外部环境、并根据反馈调整，而不只是生成文本。
   </details>

2. **为什么工具结果必须是事实来源，而不能说“来自模型记忆”？**
   <details><summary>参考答案</summary>
   工具结果是当前任务的外部观察，具体事实来自查询/计算返回值；模型只负责理解并组织语言。模型参数里没有当前工单状态，若说是记忆，就容易为幻觉背书。只有把工具结果放进上下文，模型才能据此回答。
   </details>

3. **`messages` 里的 `tool` 消息缺了 ID 会怎样？为什么？**
   <details><summary>参考答案</summary>
   每条 tool 消息要用 `tool_call_id` 回应上一条 assistant 消息里某个具体的工具调用。若 ID 不匹配或缺一条，请求违反工具调用协议，API 无法把结果对应到调用，会拒绝请求（通常 400）。
   </details>

4. **`max_steps=5` 限制的是什么？它足以防止失控吗？**
   <details><summary>参考答案</summary>
   限制的是循环中调用模型的轮数。一次响应里可能包含多个工具调用。不够；还需要限制工具调用次数、时长、token/费用、连续相同失败调用、重试次数；写操作需要幂等与审批。
   </details>

5. **上下文和记忆有什么区别？**
   <details><summary>参考答案</summary>
   上下文是这次调用模型实际能看到的 token；记忆是保存下来供以后取回的信息。存入长期记忆不等于模型会知道，必须在需要时检索并放入上下文。我们当前只在一次 `run_agent` 调用中保留 messages，退出就丢失。
   </details>

6. **为什么 RAG 不只是“分块”？**
   <details><summary>参考答案</summary>
   RAG 还包括文档处理后的索引/检索、查询、召回、上下文组装、带依据生成、引用、无答案处理、权限/时效过滤以及检索和生成的分开评测。我们现在只有文档→chunks。
   </details>

### 5.2 代码题（必须能改）

7. **`src/day1_api_smoke.py` 中，`max_tokens=200` 如果改成 50，会影响输入长度吗？**
   <details><summary>参考答案</summary>
   不会直接限制输入；它限制输出的 completion 长度。输入 token 由 messages/工具等决定。输出被截断可能导致格式不完整，所以结构化任务要预留足够空间。
   </details>

8. **`chunk_text` 为什么使用整句装入，而不是直接每 360 字符硬切？**
   <details><summary>参考答案</summary>
   避免一句话被从中间切开，保留语义完整；同时控制块长。单句超长时才硬切，因为必须守住长度上限。
   </details>

9. **如果把 `overlap` 调得很大，会有什么影响？**
   <details><summary>参考答案</summary>
   相邻块重复内容更多，可能保留跨块上下文，但索引体积/存储/检索重复增多，上下文更容易重复；过小则可能切断跨句信息。需要用评测集比较，不能凭感觉。
   </details>

10. **你写一个第三工具，最少要改哪几处？**
    <details><summary>参考答案</summary>
    ① 在 `TOOLS` 加工具 schema（name/description/parameters）；② 写普通 Python 函数并加入 `TOOL_IMPLEMENTATIONS`；③ 若参数/异常有特殊规则，在 `execute_tool` 已有校验下补测试；④ 最好用 FakeClient 测一次“模型调用它→结果回填→回答”；⑤ 更新文档/示例。工具名必须与实现 key 一致。
    </details>

11. **`run_agent` 的 `log` 为什么默认是 `print`，测试却传 `logs.append`？**
    <details><summary>参考答案</summary>
    把输出行为做成可注入的依赖，测试不必捕获 stdout，就能断言日志；也方便以后把日志写到 JSONL/观测平台而不改循环。
    </details>

12. **如果 `execute_tool` 里不捕获异常、让异常一路抛出，会怎样？**
    <details><summary>参考答案</summary>
    一个坏参数或工具失败会让整个循环崩溃，模型失去根据错误修正的机会，用户也拿不到优雅反馈。更好的做法是捕获后返回可读错误，同时设置重试上限、日志和监控。
    </details>

### 5.3 面试快问快答

13. **为什么现在关闭 DeepSeek 的思考模式？**
    <details><summary>参考答案</summary>
    先把工具消息协议跑通并控制成本/复杂度；开启思考模式且携带 tools 时，后续请求必须回传历史 reasoning_content，否则可能 400。后续如果要开启，会补上回传逻辑。
    </details>

14. **你的最小 Agent 属于 ReAct 吗？**
    <details><summary>参考答案</summary>
    它是一个受约束的工具调用循环，行为最接近 ReAct 的“决定行动→观察→再决定”。不是固定工作流（工具由模型选），也不是严格 Plan-and-Execute（没有单独生成、执行、重规划一份计划）。现代 function calling 里模型不一定显式输出 Thought 文本。
    </details>

15. **当前项目要成为 RAG 还缺什么？**
    <details><summary>参考答案</summary>
    缺检索（BM25/向量）、把 top-k 片段组装进上下文、带引用的回答、无答案/拒答、权限/生效日期过滤、评测（检索和生成分开衡量）。现在已有带元数据的 chunks 只是基础。
    </details>

---

## 6. 实操任务（照着做，不是只看）

> 所有命令都在仓库根目录执行。本机已经创建了 `.venv`；如果 `.venv` 丢失，用带 pip 的 Python 3.11+ 重建，再安装 `requirements.txt`。不要把 `.venv` 提交到 Git。

### 任务 A：运行 API 调用并观察结果

```powershell
.\.venv\Scripts\python.exe src\day1_api_smoke.py
```

- 记录模型名、回答、耗时、input/output/total tokens；
- 打开 `src/day1_api_smoke.py` 第 47–62 行，确认 `messages` 里 system/user 分别写了什么；
- 改一下 user 的问题，观察 token 是否变化；
- 最后用 `git diff` 查看你改了什么。**不要把 `.env` 提交。**

验收：能解释“为什么我改了 `.env` 的 key，代码里却看不到 key？”

### 任务 B：运行切块、打开真实 chunk

```powershell
.\.venv\Scripts\python.exe src\day1_chunk_docs.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

然后用 Python 查看指定 chunk：

```powershell
@'
import json
from pathlib import Path
rows = [json.loads(line) for line in Path("data/chunks.jsonl").read_text(encoding="utf-8").splitlines()]
target = next(row for row in rows if row["chunk_id"] == "IT-001-001")
print(target["chunk_id"], target["title"], target["section"])
print(target["text"])
print(target["allowed_roles"])
'@ | .\.venv\Scripts\python.exe -
```

再运行一次，临时改小上限看变化（不覆盖默认数据可写到临时文件）：

```powershell
.\.venv\Scripts\python.exe src\day1_chunk_docs.py --max-chars 120 --overlap 30 --output data/chunks_120.jsonl
```

观察：chunk 数从 72 变成 **88**（如果可复现）；是否有块被拆分？这个实验说明 `max_chars` 如何影响切块，但**不要**仅凭感觉断定哪个参数“更好”——要等 Day 3 的检索评测。实验输出的 `chunks_120.jsonl` 是临时产物，不要当成最终索引提交。

验收：能解释 `chunk_id`、`section`、`allowed_roles`、`source_path` 各有什么用。

### 任务 C：运行最小 Agent 并看循环轨迹

```powershell
.\.venv\Scripts\python.exe src\day2_minimal_agent.py
```

观察输出里的“步骤 1 / 步骤 2”。期望看到：

- 步骤 1 有两次工具调用（`get_current_time`、`calculate`）；
- 两次工具结果都回填后，步骤 2 才得到最终回答。

再试一个故意很小的步数：

```powershell
.\.venv\Scripts\python.exe src\day2_minimal_agent.py --max-steps 1
```

预期：步骤 1 仍会执行工具，但因为不允许第二次调用模型，循环以“已达到最大步数”失败。想一想：这是不是意味着“max_steps=1 就不允许调用工具”？不是，它只允许一轮模型调用；工具调用可以在这一轮内发生，但没有下一轮让模型总结结果。

再改一个问题：

```powershell
.\.venv\Scripts\python.exe src\day2_minimal_agent.py --question "帮我计算 (128 + 256) * 3"
```

验收：不看代码能说出第二次模型调用前，`messages` 从 2 条变成 5 条的过程（system、user、assistant(tool_calls)、两条 tool 结果；最终回答只作为返回值，不再 append）。

### 任务 D：写一个自己的第三工具（可选，强烈推荐）

目标：新增 `count_text(text)`，返回“字符数（含空格）”或一个你设定的简单统计。

你需要改：

1. `TOOLS` 增加对应 schema（`name`、`description`、`parameters`、`required`）；
2. 写普通 Python 函数；
3. 在 `TOOL_IMPLEMENTATIONS` 注册；
4. 在 `tests/test_minimal_agent.py` 加一个 FakeClient 测试，证明模型调用它后结果会回填；
5. 运行全套测试。

提示：不要硬编码结果，不要用 `eval`。工具必须自己校验输入；出错返回可读文本比抛异常更友好。

### 任务 E：讲出来 / 写下来

- 合上文档，画一次完整请求的图；
- 在 `progress/day-02.md` 写 200 字：Agent 为什么能跑起来？工具结果怎么回到模型？循环怎么停下来？
- 把 `docs/day2-agent-patterns.md` 的三个自测题口头回答一遍，卡住就记下来。

---

## 7. 常见问题排查

| 现象 | 可能原因 | 处理 |
|---|---|---|
| 401 / 403 / 余额或权限错误 | key 填错、服务商侧无权限/额度 | 不打印 key；检查 `.env` 和平台控制台；不要反复重试到锁定 |
| 404 或 base_url 不识别 | `LLM_BASE_URL` 填了错误路径（如手动拼 `/chat/completions`） | DeepSeek 的 base_url 用 `https://api.deepseek.com`；SDK 负责拼接口路径 |
| 400，提示 tool 消息/ID 不合法 | 丢掉了 assistant 的 `tool_calls`，或 tool 结果未配对 | 检查 `messages.append(message)` 和 `tool_call_id` |
| 400，开启思考模式且带 tools 后报错 | 后续请求没有回传历史 `reasoning_content` | 按官方文档回传，或像当前脚本一样先关闭思考模式 |
| 输出被截断/JSON 不完整 | `max_tokens` 太小 | 该任务提高输出上限；结构化输出还要做 schema 校验 |
| 执行 `.venv\Scripts\python.exe` 找不到 | 虚拟环境被删/换机器 | 用有 pip 的 Python 重建 `.venv`，再 `pip install -r requirements.txt` |
| `python` 和虚拟环境混用，导入找不到 openai | 用了系统 Python 而不是 `.venv` | 始终用 `.\.venv\Scripts\python.exe`（或先激活虚拟环境） |
| 终端中文乱码 | Windows 控制台编码 | 临时设 `$env:PYTHONIOENCODING='utf-8'` 和 UTF-8 输出编码；不影响程序本身 |
| tools 在 schema 里但从不被调用 | 工具描述太模糊、系统提示未要求用工具、模型判断可直接回答 | 改进 description 与系统提示，并用评测集检查；不要只靠“求它” |
| 测试明明通过，真实 API 却失败 | FakeClient 测的是循环逻辑，不测网络/模型/协议 | 单元测试 + 真实 smoke test 都要做；把真实失败的响应结构记录下来 |

---

## 8. 两天的常见误解与纠正

| 误解 | 正确认识 |
|---|---|
| “工具调用后，最终回答来自模型记忆。” | 事实来源是工具结果；模型只负责组织回答。工具结果是当前上下文里的 Observation。 |
| “模型能记住上一轮。” | 当前脚本没有服务端/本地状态；每次运行只带本次构建的 messages，程序退出即丢。会话历史靠调用方维护。 |
| “把记忆写入数据库，模型就自动知道了。” | 写入不等于取回；必须保存并在需要时检索进上下文，还要处理过期、冲突、权限。 |
| “有 chunks 就是 RAG。” | chunks 是原料；还差检索、上下文组装、引用、拒答、过滤和评测。 |
| “设了 max_steps 就不会出问题。” | 能防无限循环，但不够防费用、延迟、重复失败、越权；还要预算、超时、重试上限、幂等、审批。 |
| “所有问题都交给自主 Agent 最好。” | 固定工作流更可预测、便宜、易测；只有需要根据环境动态决定下一步时才让模型选工具。 |
| “工具失败就让程序崩掉。” | 优先把可理解的错误反馈给模型；同时限制重试、记录日志；不可恢复时再优雅失败或转人工。 |
| “测试通过就说明真实调用也会成功。” | 单测用 FakeClient 检查编排逻辑；真实调用还要 smoke test 和评测。两者互补。 |

---

## 9. 下一步：从最小 Agent 到 RAG 应用

Day 3 要补的是把 `data/chunks.jsonl` 变成可用的知识：

1. **检索**：先用 BM25/关键词或 embedding，从 72 个 chunks 找 top-k；
2. **组装上下文**：把相关片段（带来源）放入模型上下文，而不是把全部 chunks 都塞进去；
3. **带引用的回答**：回答中引用 `chunk_id` 或 `doc_id + section`；
4. **拒答**：检索不到或证据不足，明确说不知道/转人工；
5. **分开评测**：检索有没有找到正确资料？拿到资料后答案是否正确、是否有依据？不要把它们混成一个“准确率”；
6. 之后再做：混合检索、rerank、权限/生效日期过滤、LangGraph、人工审批、MCP、LangChain 等。

**下一步开始前，先确认：** 你能不看文档画图、说出当前 `run_agent` 的停止条件，并解释为什么我们还没有资格说“完成 RAG”。这些确认之后，Day 3 的检索代码就不难理解了。

---

## 10. 资料与命令索引

### 仓库文件

- [Day 1 API 调用脚本](../src/day1_api_smoke.py)
- [Day 1 切块脚本](../src/day1_chunk_docs.py)
- [Day 2 最小 Agent](../src/day2_minimal_agent.py)
- [测试：切块](../tests/test_chunk_docs.py)
- [测试：最小 Agent](../tests/test_minimal_agent.py)
- [Agent 六个部件图解](day1-agent-map.md)
- [固定工作流、ReAct 与 Plan-and-Execute](day2-agent-patterns.md)
- [Day 1 复盘日志](../progress/day-01.md)
- [Day 2 学习日志](../progress/day-02.md)

### 常用命令（在仓库根目录）

```powershell
# 调用模型
.\.venv\Scripts\python.exe src\day1_api_smoke.py

# 切块
.\.venv\Scripts\python.exe src\day1_chunk_docs.py

# 运行最小 Agent
.\.venv\Scripts\python.exe src\day2_minimal_agent.py

# 全部测试
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 检查改动、提交（先确认没有 .env）
git status --short
```

### 官方文档

- [DeepSeek API 首次调用](https://api-docs.deepseek.com/zh-cn/)
- [DeepSeek 思考模式](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)
- [DeepSeek Tool Calls](https://api-docs.deepseek.com/zh-cn/guides/tool_calls/)
- [OpenAI 兼容 SDK](https://github.com/openai/openai-python)
- [Anthropic: Building effective agents](https://www.anthropic.com/research/building-effective-agents)

> 版本说明：本文按 2026-12-24 的仓库版本和官方文档整理。模型名称、价格、SDK 接口可能变化，遇到差异以官方文档和实际运行结果为准。
