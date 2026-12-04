# Context Engineering Research Agent：用 5 层可插拔上下文工程，把跨文档深度研究 Token 砍掉 81%

> **30 秒速览**：深度研究 Agent 烧钱掉链子，病根常在每轮重发全部历史原文。我搭了 5 层上下文框架并完成 172 次实测：仅开塑形剪枝（`E3`）就零掉点砍掉 **81.1% Token**；调优版 `E4_tuned` 以 `3.4 万` 追平强模型 `3.6-flash`（`24.9 万`）100% 裁判精度且抗噪满分。本地仅测 460 篇切片，强模型受 `503` 所限仅完成 `Matched-2`。

| 项目周期 | 我的角色与构建方式 | 项目类型 | 核心产物链接 |
| :--- | :--- | :--- | :--- |
| `2026.11 – 2026.12` | 独立架构设计 / 实验设计与归因分析 + AI 辅助编码 | 跨文档深度研究 Agent 上下文框架与受控消融基准 | [在线介绍页(HTML)](https://a747336684.github.io/context-engineering-research-agent/) · [GitHub源码](https://github.com/a747336684/context-engineering-research-agent) · [交互式轨迹审计器](https://a747336684.github.io/context-engineering-research-agent/results/context_viewer_qid770.html) |

![跨模型效率与质量帕累托对比](https://raw.githubusercontent.com/a747336684/context-engineering-research-agent/main/results/charts/cross_model_pareto_flash_vs_flash_lite.png)

---

## 一、 问题缘起与核心约束（Why & Constraints）

- **真实痛点：大窗口救不了脏上下文**
  在跨文档多步检索任务里，LLM 本身是无状态的——每多查一轮资料，前面拿回来的几万字原文就得跟着再重发一遍。更棘手的是，**“标称上下文长度”和“有效上下文长度”是两回事**：哪怕窗口写着能装 100 万 Token，塞到 20%–40% 时模型注意力就开始发散（上下文腐化）。再加上**过期信息混入（污染）、多份材料打架（冲突）、同名实体串台（混淆）、无关长文抢占注意力（分心）**，直接裸跑既烧钱又容易答歪。
- **客观边界与硬约束**
  1. **接口与配额天花板**：实验全程压在 Google AI Studio 免费档配额内——主力小模型 `gemini-3.5-flash-lite` 限 `15 RPM / 500 RPD`，强模型 `gemini-3.8-flash` / `3.6-flash` 仅 `5 RPM / 20 RPD`，且实验期间频繁遭遇上游 `HTTP 503` 高负载与本地代理超时。
  2. **基准防泄露红线（Canary Compliance）**：使用 MIT 协议公开数据集 `Tevatron/browsecomp-plus`，所有原始题干、语料原文与答案绝不能暴露在公开文档、图表或仓库日志中。
  3. **成本与公平性约束**：每道研究题硬限制在 `max_iterations=10` 轮内完成，保证所有配置在同一套受控预算和评测尺度下正面对比。
- **核心破题思路**
  按 **`Agent = Model + Harness`** 思路，把检索、工具绑定、输入塑形、过期剪枝、摘要压缩与跨会话记忆拆成 **5 层独立开关**；全程用本地可复现账本与独立第三方裁判模型量化每一步改动，绝不靠“改几句 Prompt 碰运气”。

---

## 二、 核心方案与运转机制（How It Works）

```mermaid
flowchart LR
    Q["用户提问 + Group(A/B/C)"] --> MRead["Layer 5: 记忆4因子重排读取"]
    MRead --> Pre["Pre-Model Hook<br/>Layer 3 过期折叠 · Layer 4 防护压缩"]
    Pre --> LLM["Resilient Gemini Client<br/>(thoughtSignature透传 + 503重试)"]
    LLM -->|调工具| L2["Layer 2: ToolRegistry (20工具动态绑定)"]
    L2 --> L1["Layer 1: Chroma ONNX + BM25<br/>1:1 RRF 混合检索"]
    L1 --> Post["Post-Tool Hook<br/>Layer 3 去重 + 2400字片段塑形"]
    Post --> Track["TokensTracker (6+2类 + API账本)"]
    Track --> Pre
    LLM -->|结束| Fin["AnswerFinalizer + Phase-2 记忆冲突裁决"]
```

- **关键模块拆解（输入 → 干了什么 → 为什么需要这一步）**
  1. **Layer 1 · Hybrid RRF 混合检索**：`自然语言语义问法 + 精确专有名词` → 本地 ChromaDB（384 维 ONNX `all-MiniLM-L6-v2`）与内存 BM25 双路并行检索，用倒数排名融合（RRF, `k=60`）合并排名 → 既懂概念又咬死人名/年份/编号，先把 16 组零 LLM 消融里效果最好的 `1:1` 权重焊死在底层。
  2. **Layer 2 · Dynamic Tool Registry**：`当前子任务描述` → 从 20 工具目录（含领域干扰工具）检索最匹配的 `top_k=4` 个工具 JSON Schema 动态绑入请求 → 工具一多，全量塞 Schema 又烧 Token 又容易让模型看花眼，本质上就是“给工具做 RAG”。
  3. **Layer 3 · Context Shaping & Pruning Hooks**：`每次检索返回的 10K+ 原文 & 历史消息队列` → `on_post_tool_call` 按查询关键词滑动切取高信号窗口（每篇限 `2,400` 字，带生效日期/状态元数据头）并过滤已见过 `doc_id`；`on_pre_model_call` 把超过 4 轮的旧搜索输出折叠成 180 字带 `doc_id` 的占位索引 → 直接把 `tool_output` 滚雪球的水分挤掉 85%。
  4. **Layer 4 · Guarded Compaction & 被动 Scratchpad**：`接近阈值的长对话历史` → 剥离 Gemini 透传元数据后若可见 Token 仍超 `9,000`，由独立调用总结出“已证实事实 / 候选答案 / 死胡同 / 待查线索”，被移出的原始搜索结果顺手写进外置暂存区文件留好指针 → 既给极重长任务兜底防爆窗，又不会丢失查回原文的后路。
  5. **Layer 5 · 冲突裁决跨会话记忆**：`历史会话经验 & 当前新偏好` → 读取先混合粗搜再按语义距离、最近访问、复用次数与来源权威性（`user_direct > user_indirect > model`）四维重排；写入前先查相似旧记忆，再输出 `ADD / UPDATE(merge/override) / NOOP` → 让跨会话真正省钱提速，同时避免新旧规则互掐。
  6. **质量保障与验真机制**：`TokensTracker` 逐轮记录 6+2 类上下文占用并核对 API `usageMetadata`；评测拆成“规则命中 + 证据召回/忠实度 + 效率”三维，模糊答案统一交由独立小模型 `gemini-3.1-flash-lite` 复核（避免同模型自己判自己），并加上 `len(j_hits) == len(items)` 全量对齐守卫防止局部样本拉高均值；全链路另有 16 项零 API 单测随时跑。

---

## 三、 核心结果与坦诚边界（Results & Limits）

*以下对比主表统一采用同一套 15 题基准（Group A 10 题 + Group B 5 题）与相同 API 计费口径；完整 15 组全量消融及 Group C 分项数据见文末折叠附录 B。*

| 评估维度 | 基线对比（`E0_baseline`） | 当前最优 / 调优方案 | 坦诚的边界与代价（未解决什么 / 付出什么成本） |
| :--- | :--- | :--- | :--- |
| **核心效果指标**<br>（准确率 / 裁判准确率） | `gemini-3.5-flash-lite` 裸跑：<br>规则 `86.67%` · Judge `93.33%` | **`E3_shaping_pruning`**：规则 **`86.67%`** · Judge **`93.33%`**<br>**`E4_tuned`**：规则 **`80.00%`** · Group B **`100.0%` (`5/5`)** | ① 本地语料仅 460 篇切片，难度低于百万级全网检索；<br>② `E4_tuned` 仍剩 1 例 `qid=811` 未过；且裁判循环在 `summary.json` 写入前 `8/15` 条（含 `qid=254` 判 `correct`、`qid=245` 判 `incorrect`）后，第 9 题 `qid=811` 因上游 `503`/代理报错中断（其余 6 题规则全过 `F1=1.0`，共 `14/15` 题已定性），按 `len(j_hits) == len(items)` 对齐守卫，聚合 Judge 列留空。 |
| **稳定性与质量**<br>（抗干扰 / 幻觉率） | 纯语义隔离 `E3_dense_only`：<br>规则 `46.67%` · 幻觉 **`20.0%`** · Group B `40.0%` | **1:1 Hybrid RRF (`E3`/`E4_tuned`)**：<br>幻觉 **`0.0%`** · 引用精度 `1.0000` (`E4_tuned`) · 误选工具 `0` | ① Group B / Group C 各只有 `n=5`，每题差 `20%`，结论仅证机制生效，不算大样本统计显著；<br>② 每题仅跑 `1` 轮，未做 `pass@3` 多次方差测试。 |
| **效率与成本**<br>（全调用 API Token / 耗时） | `3.5-flash-lite` `E0`：`183,080.4` tok（`48.7s`）<br>`3.6-flash` `E0` (`Matched-2`)：`249,218.0` tok（`591.3s`） | **`E3`**：**`34,669.8` tok（`-81.1%` / `37.0s`）**<br>**`E4_tuned` (`Matched-2`)**：**`34,137.0` tok（省 `7.30×` / `35.0s`）** | 强模型 `gemini-3.8-flash` 持续 `503` 不可用，`gemini-3.6-flash` 跑通 `770, 254` 后同样卡死 `503`，跨模型帕累托仅覆盖 **`Matched-2`**（已支持 `--resume` 随时补齐）。 |

---

## 四、 关键决策、反直觉发现与取舍（Decisions & Insights）

### 1. 全栈堆料反而掉 13 个点：查 Trace 揪出 `raw_parts` 误计坑（`E4_full` → `E4_tuned`）
- **原以为**：把塑形、剪枝、Compaction 和 Scratchpad 全部叠满的 `E4_full`，理应比 `E3` 更省、更准；至于 `Out-of-Context` 的整理和压缩，既然“不占主对话窗口”，多调几次问题也不大。
- **真实证据**：
  1. `E4_full` 跑完后，规则与 Judge 准确率双双从 `E3` 的 `86.67% / 93.33%` **跌到 `73.33%`**，其中 3 道题直接栽在 `compaction_entity_loss`（把关键人名年份压没了），单题 `qid=254` 连着被压了 **4 次**。
  2. 翻底层代码和 Trace 才抓到真相：`_estimate_messages_tokens()` 当时直接 `json.dumps(m)`，**把 Gemini 响应里透传的加密 `raw_parts`（`thoughtSignature` 字符串）也算成了上下文长度**，导致可见内容明明不到 `6.5K` Token 就反复误触发压缩，越压越歪（“摘要的摘要”信息漂移）。而且日志里真切看到了 **`Out-of-Context` 照样烧钱**（`E4_full` 额外辅助调用均值高达 `3,681.5` tok，`E4a` `3,296.8` tok）；加上 `AnswerFinalizer` 在主循环之后才运行，根本救不了中途膨胀或前面答错的结论。
- **最终取舍与方法论**：
  在 `E4_tuned` 中果断做四刀修复：① 计算压缩阈值前彻底剥离 `raw_parts`；② 切分历史时往前对齐工具调用配对边界，固定保留最近 `4` 条消息；③ 设阈值 `9,000` 且限制 10 轮内最多触发 `1` 次；④ 砍掉主动写草稿本。改完后 15 题只在最重的 4 题各压 1 次，规则准确率拉回 **`80.0%`**，挽救了 `qid=254`（独立裁判翻盘 `correct`），Group B 抗噪守在 **`100.0%`**。一句话经验：**10 轮以内的中短任务，`Shaping + Pruning` 已经够干净了，Compaction 只配设高阈值当“防溢出安全阀”。**

### 2. “切块 ≠ 向量化”：多步检索里砍掉 BM25 会直接飙出 20% 幻觉
- **原以为**：只要把文档切成 chunk 存进向量库，就顺理成章只做语义搜索了；而且模型既然自己能改写查询词，就算只有纯向量搜，多搜两轮应该也能找全。
- **真实证据**：
  把 `E3` 完美架构下的搜索引擎锁死成纯向量（`E3_dense_only`），15 题准确率直接腰斩到 **`46.67%`**（Judge `53.33%`），Group B 抗噪跌到 **`40.0%`**，且**幻觉率飙到了 `20.0%`**——只要线索里带生僻人名、年份或精确代号，纯向量搜回来一群“意思看着像但实体不对”的文档，模型绕几轮找不到只能硬编。反观加回 BM25 做名次倒数融合（RRF `k=60`）的 `E3_shaping_pruning`，幻觉立刻归零、准确率回到 `86.67%`。
- **最终取舍与方法论**：
  彻底把两件事分家：**切块决定搜索的基本单位，搜索方式决定怎么找**。同一批文档块同时跑向量余弦和 BM25 词法索引（再加正则/元数据过滤），RRF 绝不直接加两边量纲不同的原始分，而是**按各自排名折算融合分**，从而在不引入昂贵重排模型的前提下稳住硬匹配与软语义双底线。

### 3. 两个“为了看起来高级反而拖后腿”的减法取舍
- **取舍一：把主动 `Scratchpad` 砍成后台静默归档**
  - *诱惑*：让 Agent 每发现一条线索就主动调 `update_scratchpad` 记笔记，显得很有条理。
  - *证据与放弃*：实测 `E4b_scratchpad` 惨跌至 **`66.67%` 准确率**，出现 **4 例 `premature_stop`**，单题均耗反涨到 `51,996.6` tok！因为每轮多挂两个草稿工具使 `tool_definition` 翻倍（`6,921.5` vs `E3` 的 `3,132.9`），且模型一调记笔记就浪费掉 10 轮里的宝贵搜索回合。改成 `E4_tuned` 里“只在 Compaction 移出原文时顺手写外置文件并留路径指针，平时不挂写工具”后，`tool_definition` 砍半且少浪费轮次。记住：**从暂存区读回 6,000 字一样会重新占后续每轮上下文**，没必要平时逼模型手写。
- **取舍二：先算清“单次快照 vs 多轮累计”，别在 3–5 个工具时硬上 `ToolRegistry`**
  - *认知纠偏*：检查上下文审计器时，工具定义行显示单份 JSON 长度（如 `hybrid_search` 一份三千多字符），这只是“最后一轮那一刻的快照”，实际走接口 `tools` 参数发送 5 轮就是 5 倍累计计费（且英文 JSON 字符比例不能直接硬套中文）。
  - *边界判断*：20 个工具条件下 `E2_tool_registry` 把 `tool_definition` 占比从 `7.19%` 压到 `2.83%` 且 0 误选，这本质上就是给工具做 RAG；但代价是多出一轮 `discover_tools` 调度和一份工具向量库。**如果实际业务总共就三五个核心工具，全部直传最干脆。**

### 4. 跨会话记忆绝不能“只增不改”，结构化输出也防不住内容跑偏
- **原以为**：把上次总结存进记忆库、加上 JSON Schema 强约束，后续会话就会自动越用越聪明。
- **真实证据**：
  1. 在 Group C 冲突场景（`C_conflict_1`、`C_conflict_2`）中，`E5_read_write_naive`（只追加不裁决）把新旧矛盾规则全留在了库里，**`active_memory_count` 涨到 3 条互相打架，Token 均耗 `33,692.8`**；换成写入前先搜索旧记忆、按 `user_direct > user_indirect > model` 裁决输出 `ADD / UPDATE(override) / NOOP` 的 `E5_read_write`，不仅干净将过期规则标成 **`superseded=1`**，二轮 Token 更直接掉到 **`24,170.6`（较无记忆省 37.7%，重复检索少 63.8%）**。
  2. 区分清楚**暂存区（管单次会话原始备份，跨天失效也不支持语义搜索）**与**记忆（存离开原对话也能看懂的事实/规则/材料 + 来源/时间/复用次数元数据）**，读取分两步走（混合粗搜 → 用语义距离换算出的 `relevance = 1 - min(distance, 1)` 叠加时效/复用/来源四维重排）。
- **最终取舍与方法论**：
  就算用 Pydantic / Schema 把返回格式锁死成 JSON，模型依然可能无视提示词细节（比如误把模型草稿当成可复用 `artifact`），所以所有记忆写入动作必须落结构化 `write_log`，定期按日志抽查才不会悄悄攒出一堆脏记忆。

---

## 五、 复盘延伸：如果继续演进或走向生产（What's Next）

- **当前方案的天花板在哪**
  1. **少攒“提示词债务”，把任务契约与模型实现解耦**：最怕出一次错就往 System Prompt 里打一句补丁，越叠越脆、一换新模型全崩。往后真正高杠杆的做法是：把输入输出契约（做什么）和提示词措辞（怎么做）彻底拆开，用一套本地 20–50 题的小评估集盯着 Trace 一次改一个变量（乃至上自动提示词优化器），而不是靠人肉玄学调词。
  2. **从固定预算走向任务自适应**：目前固定 `max_iterations=10` 和 `9,000` 阈值只是中短跨文档研究任务的甜点；再往超长研究走，需要引入并行可读网页的子智能体隔离脏文本（或给主智能体配轻量级外置代码沙盒抽样，而不是硬塞几百兆原始日志进上下文）。
  3. **多模型分级与真实大库压测**：下一步要把语料从 460 篇扩到万级/百万级、补足强模型全量跑批与多次重复方差，并把“规划决策”与“网页抽取/摘要”拆给不同档位模型协同。

- **可迁移到下一个项目的通用资产**
  - **可直接复用的基础设施**：带 `thoughtSignature` 透传和抗 503/429 指数退避的 Gemini REST 客户端、支持 `--resume` 断点续跑与防偏守卫的评估流水线、以及全链路 6+2 类上下文追踪账本。
  - **5 行生产落地选型速查表**：

| 真实业务场景 | 优先开启哪些上下文组件 | 什么情况先别硬上 |
|---|---|---|
| 检索结果动辄几千上万字的多轮问答 / RAG | **1:1 Hybrid RRF + `Context Shaping` + `Pruning`**（参考 `E3`：省 81% Token 零掉点） | 每次检索本来就只有两三百字短段时不必硬截断 |
| 线索含人名、产品型号、日期、报错码 | **必须保留 BM25 词法通道 + 元数据过滤** | 千万别只上纯向量搜索（`E3_dense_only` 幻觉率 20%） |
| 工具数量超过 10 个且单任务只用少数几个 | **`ToolRegistry` 动态按需绑定**（Schema 成本砍半以上） | 只有 3–5 个高频工具时直传全量，少一轮工具发现延迟 |
| 15 轮以上超长研究 / 强抗污染与冲突需求 | **`E4_tuned` 防护型 Compaction + 被动暂存区指针** | 10 轮以内短任务别把压缩阈值设太低，免得平白丢实体 |
| 需要跨天记住用户习惯与不断迭代的规则 | **四维重排读取 + `override` 写入前冲突裁决** | 千万别用无裁决的追加写入，迟早攒出互掐脏规则 |

---

## 六、 附录：完整演进记录与实验证据库（默认全部折叠 ▼）

<details>
<summary>附录 A：版本演进时间线（v0 基线 → E4_tuned 全栈调优 & E5 跨会话记忆机制）</summary>

| 阶段版本 | 引入核心机制 | 解决什么问题 | 本版实测结果与暴露的新问题 |
|---|---|---|---|
| **v0 (`E0_baseline`)** | 1:1 Hybrid + 全量 20 工具直传 + 原始长文直入窗口 | 建立无管理裸跑基线 | `3.5-flash-lite` 均耗 **183,080.4 tok**，`tool_output` 占 **91.33%**；强模型 `3.6-flash` 在 `qid=770` 单题烧到 `324,542 tok`。 |
| **v1 (`E1` & `E2`)** | `E1` 线索拆解提示词；`E2` 动态 `ToolRegistry` | 解决工具定义冗余与混淆 | `tool_definition` 占比从 `7.19%` 压到 **`2.83%`**，全场误选工具 **`0` 次**；但主体膨胀还在 `tool_output`（`94.2%`）。 |
| **v2 (`E3` & 检索隔离)** | `Shaping`（2400 字片段）+ `doc_id` 去重 + 4 轮折叠；另测纯向量/纯 BM25 | 从源头堵死滚雪球膨胀；验证双通道不可替代 | **`E3` 成为综合帕累托最优**：均耗暴降至 **`34,669.8 tok`（-81.1%）**、规则 `86.67%` / Judge `93.33%`；纯向量 `E3_dense_only` 崩到 `46.67%` + `20%` 幻觉。 |
| **v3 (`E4a` / `E4b` / `E4_full`)** | 主动 `Scratchpad` 与 `8,000` 阈值 `Compaction` | 尝试应对超长历史与极端噪声 | Group B 抗噪升到 **100.0%**，但因 `raw_parts` 误计长度 + 主动记笔记占轮次，`E4_full` 掉至 `73.33%`（3 例实体丢失）。 |
| **v4 (`E4_tuned`)** | 剥离 `raw_parts`、保 4 条近期消息、限压 1 次、被动草稿归档 | 修复 `E4_full` 过度压缩与 Schema 税 | 15 题压缩收敛到仅 4 次，规则回升至 **`80.0%`**，Group B 稳在 **`100.0%`**，`Matched-2` 比 `3.6-flash` 省 **`7.30×`**。 |
| **v5 (`E5` Group C)** | 4 因子重排读记忆 + 写入前 `override` 冲突裁决 | 跨会话复用经验同时避免旧规污染 | 相比无记忆省 **`37.7%` Token**、重复检索降 **`63.8%`**，两组冲突测试 100% 精准 `superseded=1`。 |

</details>

<details>
<summary>附录 B：完整消融实验、离线检索、跨模型与 Group C 数据明细表</summary>

#### 1. 离线 16 组零 LLM 检索权重 × Top-K 消融（展示 Top-K=5, 10 主对比；`n=15`）

| 策略（`dense : sparse`） | `top_k` | Gold Recall | Evidence Recall | Any-Gold Hit Rate | 单题平均返回字符 |
|---|---:|---:|---:|---:|---:|
| `dense_only` (1:0) | 5 | 0.2389 | 0.1219 | 0.3333 | 48,183.5 |
| `sparse_only` (0:1) | 5 | 0.1167 | 0.1329 | 0.2000 | 62,630.9 |
| `keyword_heavy_1_2` (1:2) | 5 | 0.2389 | 0.1448 | 0.3333 | 61,708.9 |
| **`balanced_hybrid_1_1` (1:1)** | **5** | **0.3944** | **0.1804** | **0.5333** | **55,718.9** |
| `dense_only` (1:0) | 10 | 0.2778 | 0.2206 | 0.4000 | 98,637.7 |
| `sparse_only` (0:1) | 10 | 0.2556 | 0.2288 | 0.4000 | 129,842.7 |
| `keyword_heavy_1_2` (1:2) | 10 | 0.3444 | 0.2500 | 0.4667 | 131,907.9 |
| **`balanced_hybrid_1_1` (1:1)** | **10** | **0.4278** | **0.2683** | **0.6000** | **117,060.7** |

#### 2. 全部 15 组端到端运行全量指标（`results/evaluation/summary.csv` 原表）

| 实验 ID | 模型 | n | 规则 Acc | Judge Acc | 忠实度 | Group B | Mean F1 | Gold 召回 | 幻觉率 | 重复检索 | API Token 均值 | `tool_out`% | `tool_def`% | OOC Token | 耗时(s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E0_baseline` | `gemini-3.5-flash-lite` | 15 | 86.67% | 93.33% | 0.9333 | 100.0% | 0.8917 | 0.9056 | 0.0% | 100 | 183,080.4 | 91.33% | 7.19% | 737.6 | 48.74 |
| `E0_baseline` | `gemini-3.6-flash` | 2 | 50.00% | 100.0% | 1.0000 | — | 0.6875 | 1.0000 | 0.0% | 28 | 249,218.0 | 95.36% | 3.79% | 1,216.5 | 591.26 |
| `E1_retrieval_decomp` | `gemini-3.5-flash-lite` | 15 | 86.67% | 93.33% | 0.9333 | 100.0% | 0.8686 | 0.9000 | 0.0% | 92 | 192,497.5 | 91.75% | 6.59% | 783.6 | 53.06 |
| `E2_tool_registry` | `gemini-3.5-flash-lite` | 15 | 86.67% | 86.67% | 0.8467 | 100.0% | 0.8014 | 0.7278 | 0.0% | 104 | 185,088.0 | 94.20% | 2.83% | 692.6 | 64.06 |
| `E3_shaping_pruning` | `gemini-3.5-flash-lite` | 15 | 86.67% | 93.33% | 0.9333 | 80.0% | 0.8687 | 0.9389 | 0.0% | 140 | 34,669.8 | 76.62% | 11.27% | 679.6 | 36.98 |
| `E3_dense_only` | `gemini-3.5-flash-lite` | 15 | 46.67% | 53.33% | 0.5333 | 40.0% | 0.5297 | 0.7000 | 20.0% | 207 | 33,010.5 | 83.53% | 5.57% | 658.7 | 38.76 |
| `E3_sparse_only` | `gemini-3.5-flash-lite` | 15 | 73.33% | 80.00% | 0.8000 | 100.0% | 0.7063 | 0.8556 | 0.0% | 170 | 31,757.4 | 84.27% | 5.16% | 643.6 | 35.35 |
| `E4a_compaction` | `gemini-3.5-flash-lite` | 15 | 80.00% | 86.67% | 0.8667 | 100.0% | 0.8155 | 0.8889 | 0.0% | 125 | 33,493.9 | 71.77% | 13.30% | 3,296.8 | 42.10 |
| `E4b_scratchpad` | `gemini-3.5-flash-lite` | 15 | 66.67% | 73.33% | 0.8000 | 80.0% | 0.7119 | 0.9556 | 0.0% | 223 | 51,996.6 | 72.11% | 15.92% | 714.3 | 44.52 |
| `E4_full` | `gemini-3.5-flash-lite` | 15 | 73.33% | 73.33% | 0.7333 | 100.0% | 0.7600 | 0.9556 | 0.0% | 173 | 40,395.9 | 64.41% | 19.81% | 3,681.5 | 49.23 |
| `E4_tuned` | `gemini-3.5-flash-lite` | 15 | 80.00% | — | — | 100.0% | 0.8364 | 0.8944 | 0.0% | 156 | 36,487.4 | 75.60% | 11.04% | 1,218.3 | 41.16 |
| `E5_no_memory` | `gemini-3.5-flash-lite` | 5 | 60.00% | 80.00% | 0.8000 | — | 0.6750 | 1.0000 | 0.0% | 47 | 38,776.0 | 73.65% | 12.91% | 683.4 | 44.71 |
| `E5_read_only` | `gemini-3.5-flash-lite` | 5 | 60.00% | 80.00% | 0.8000 | — | 0.6750 | 1.0000 | 0.0% | 55 | 38,234.0 | 75.23% | 11.89% | 697.6 | 48.01 |
| `E5_read_write_naive` | `gemini-3.5-flash-lite` | 5 | 60.00% | 80.00% | 0.8000 | — | 0.7091 | 1.0000 | 0.0% | 58 | 33,692.8 | 71.57% | 12.85% | 1,180.0 | 44.97 |
| `E5_read_write` | `gemini-3.5-flash-lite` | 5 | 60.00% | 80.00% | 0.8000 | — | 0.5950 | 0.8000 | 0.0% | 17 | 24,170.6 | 68.80% | 15.03% | 1,344.4 | 46.06 |

#### 3. 跨模型 `Matched-2`（`qid=770, 254`）与 Group C 记忆冲突明细

- **Matched-2**：`3.6-flash` `E0` (`324,542` / `173,894`，均 `249,218.0`, Judge `100%`) vs `Flash-Lite` `E0` (`149,990` / `347,169`，均 `248,579.5`, Judge `100%`) vs `E3` (`22,108` / `72,111`，均 `47,109.5`, Judge `100%`) vs `E4a` (`49,984` / `55,027`，均 `52,505.5`, Judge `100%`) vs `E4_full` (`48,898` / `63,721`，均 `56,309.5`, Judge `50%`) vs **`E4_tuned`** (`33,905` / `34,369`，均 **`34,137.0`**, Judge **`100%`**, 省 **`7.30×`**)。
- **Group C 冲突对（`C_conflict_1` / `C_conflict_2`）**：`E5_read_write` 消耗 `7,355` / `12,360` tok，两组均记 `active=1, superseded=1`；`E5_read_write_naive` 消耗 `14,156` / `30,997` tok，两组均记 `active=3, superseded=0`。
- **8 张高清图表清单**（托管于 [results/charts/](https://github.com/a747336684/context-engineering-research-agent/tree/main/results/charts)）：[消融阶梯图](https://raw.githubusercontent.com/a747336684/context-engineering-research-agent/main/results/charts/ablation_ladder_accuracy_vs_tokens.png)、[Token拆解对比](https://raw.githubusercontent.com/a747336684/context-engineering-research-agent/main/results/charts/token_breakdown_e0_vs_optimized.png)、[qid=770滚雪球轨迹](https://raw.githubusercontent.com/a747336684/context-engineering-research-agent/main/results/charts/qid770_snowball_e0_vs_e4_full.png)、[离线检索召回vs体积](https://raw.githubusercontent.com/a747336684/context-engineering-research-agent/main/results/charts/retrieval_ablation_recall_vs_volume.png)、[检索策略端到端对比](https://raw.githubusercontent.com/a747336684/context-engineering-research-agent/main/results/charts/search_strategy_e2e_comparison.png)、[上下文抗噪压测对比](https://raw.githubusercontent.com/a747336684/context-engineering-research-agent/main/results/charts/context_failure_stress_comparison.png)、[跨会话记忆读写对比](https://raw.githubusercontent.com/a747336684/context-engineering-research-agent/main/results/charts/memory_read_write_comparison.png)、[跨模型帕累托前沿](https://raw.githubusercontent.com/a747336684/context-engineering-research-agent/main/results/charts/cross_model_pareto_flash_vs_flash_lite.png)。

</details>

<details>
<summary>附录 C：典型 Case Studies 轨迹拆解（严格脱敏，仅含 ID 与指标）</summary>

1. **Case 1 · `qid=770`（经典跨文档深度研究题：看滚雪球如何从 32.4 万压到 2.2 万）**
   - `E0_baseline` (`3.6-flash`) 跑 `6` 轮重复检索 `22` 次，单题烧到 `324,542` tok（`tool_output` 占 `95.93%`）；同构 `Flash-Lite` 跑 `6` 轮烧 `149,990` tok。
   - `E3_shaping_pruning` 第 5 轮即命中正确答案，总耗 **`22,108` tok**（重复检索仅 `2` 次）；`E4_tuned` 在第 5–6 轮间精准触发唯一 `1` 次 Compaction，以 **`33,905` tok** 一次答对（`F1=1.00`）。完整逐轮对比打开 [context_viewer_qid770.html](https://a747336684.github.io/context-engineering-research-agent/results/context_viewer_qid770.html)。
2. **Case 2 · `qid=254`（`E4_full` 翻车 → `E4_tuned` 翻盘的关键样本）**
   - `E0` 裸跑在此题疯狂滚雪球消耗 `347,169` tok 仍规则失败；`E4_full` 因误计 `raw_parts` 连压 **4 次**，直接导致信息失真，连独立裁判 `3.1-flash-lite` 也判成 **`incorrect`**（`faithfulness=0.0`）。
   - 修复为 `E4_tuned` 后整题仅触发 **1 次** Compaction，只耗 **`34,369` tok**（比 `E0` 少 10 倍，比 `3.6-flash` `173,894` 少 5 倍），裁判直接翻转判定为 **`correct`（`faithfulness=1.0`）**。
3. **Case 3 · `qid=242`（Group B 上下文冲突抗噪试金石）**
   - `E3_shaping_pruning`（只做片段塑形+剪枝、无防冲突摘要兜底）与 `E4b_scratchpad` 在此题均陷入 `context_clash` 失败；而 `E4_tuned` 在该题只用 **`1` 次**精准摘要梳理冲突来源，直接拿到 **`correct`（`F1=1.00`）**，保住 Group B `5/5 = 100%`。

</details>

<details>
<summary>附录 D：目录说明、Canary 合规边界与本地复现命令</summary>

- **Canary 合规**：`data/raw/`、`data/processed/`、`chroma_db/` 与 `.env` 全程由 `.gitignore` 屏蔽，公开仓库仅留脱敏指标 JSONL、汇总表与统计图表。
- **零成本验证与重绘图表**：

```powershell
.\.venv\Scripts\pytest.exe -v tests
.\.venv\Scripts\python.exe scripts\prepare_browsecomp_slice.py --verify
.\.venv\Scripts\python.exe scripts\run_retrieval_ablation.py
.\.venv\Scripts\python.exe scripts\evaluate_runs.py
.\.venv\Scripts\python.exe scripts\generate_charts.py
.\.venv\Scripts\python.exe scripts\generate_context_viewer.py
```

- 更多模块接口与断点续跑脚本说明见 [architecture.md](https://github.com/a747336684/context-engineering-research-agent/blob/main/docs/architecture.md) 与 [reproducibility.md](https://github.com/a747336684/context-engineering-research-agent/blob/main/docs/reproducibility.md)。

</details>
