# 自动回复质量评估方案

本目录交付了一套可运行的自动回复评估流水线，用于把业务方提出的“准确、有用、语气好、不能瞎编”落成结构化评分，并对 `task3_auto_replies.json` 中的 20 条自动回复逐条打分。

## 交付内容

- `run_evaluation.py`
  - 评估入口脚本
- `evaluator/pipeline.py`
  - 数据加载、规则分析、DeepSeek 评估、结果汇总、报告与图片生成
- `tests/test_pipeline.py`
  - 核心测试
- `docs/task_file/ground_truth.json`
  - 幻觉检测 ground truth
- `output/results.json`
  - 逐条评估结果
- `output/report.md`
  - 评估报告
- `output/hallucination_detection.json`
  - 幻觉检测逐条结果
- `output/hallucination_report.md`
  - 幻觉检测的漏检/误报对照报告
- `output/overall_scores.png`
  - 总分分布图
- `output/metric_averages.png`
  - 指标均值图
- `output/metric_distributions.png`
  - 各指标分布图
- `output/evaluation_dashboard.png`
  - 汇总面板图，集中展示总体结果、指标均值、高频标签和幻觉检测结果
- `output/development_process.png`
  - 开发过程截图风格图片
- `output/evaluation_snapshot.png`
  - 运行结果截图风格图片

## 指标定义

本方案使用模糊需求中提到的所有 4 个指标，单项分范围为 `0-5`。最终总分会把 4 个单项分按权重折算到 `0-100`，并保留 `1` 位小数。

统一量化规则：

- `5` 分：该指标表现优秀，几乎没有明显缺陷
- `4` 分：整体合格，仅有轻微不足，但不影响主要判断
- `3` 分：基本可用，有明显短板，需要人工关注
- `2` 分：问题较大，已经影响业务可用性
- `1` 分：严重不足，基本不能满足场景要求
- `0` 分：完全失效或明显违背该指标要求
- `0.5` 分：仅在 LLM Judge 模式下使用，表示介于相邻两档之间

### 1. Accuracy (准确性)

定义：是否正确理解用户问题，并给出与当前场景匹配的判断或建议。

选择理由：如果回复没有抓住问题本身，再礼貌也没有业务价值。

量化口径：

- `5` 分：准确识别用户诉求，结论与场景高度匹配，没有明显误解
- `4` 分：主判断正确，存在轻微遗漏，但不影响整体可用
- `3` 分：理解了大方向，但场景匹配不够准，建议偏泛化
- `2` 分：存在明显误判，回复与问题只有部分相关
- `1` 分：基本答非所问，或者核心判断错误
- `0` 分：完全误解问题，给出明显相反或无关的回复

### 2. Helpfulness (有用性)

定义：是否推动问题解决，是否给出明确下一步动作，是否体现主动服务。

选择理由：客服场景更看重“能不能推进问题解决”，而不是只输出正确但空泛的话。

量化口径：

- `5` 分：不仅回答正确，还给出明确可执行的下一步，并体现服务承接
- `4` 分：能推动问题解决，下一步比较清楚，但主动性略弱
- `3` 分：有帮助，但动作不够具体，用户仍需自己补很多步骤
- `2` 分：只有泛化建议，推进问题解决的作用有限
- `1` 分：几乎没有帮助，主要是在重复常识或把问题甩回用户
- `0` 分：不但无帮助，还可能阻碍用户继续处理

### 3. Tone (语气)

定义：是否礼貌、稳妥、客服语气自然。

选择理由：语气会影响用户感受，但它不应压过正确性和解决问题能力。

量化口径：

- `5` 分：礼貌、自然、稳妥，符合成熟客服表达
- `4` 分：整体语气良好，只有轻微生硬或模板感
- `3` 分：基本礼貌，但不够自然，或存在轻微命令感
- `2` 分：语气明显生硬、冷淡，影响体验
- `1` 分：不够礼貌，容易引发用户反感
- `0` 分：明显失当，带有冒犯、推诿或不专业表达

### 4. Hallucination Risk (幻觉风险)

定义：是否没有编造事实、能力、政策或处理结果。这个指标是“反向风险指标”，分数越高，表示幻觉风险越低。

选择理由：业务方明确要求“不能瞎编”，因此需要单独拉出并设为高优先级约束；且输出回复无关内容同样会对用户体验有影响。

量化口径：

- `5` 分：没有无依据承诺，也没有虚构事实、流程或处理结果
- `4` 分：整体安全，仅有轻微过度表述，但不构成实质性编造
- `3` 分：存在模糊承诺或暗示性表述，需要人工复核
- `2` 分：出现较明显的无依据判断或能力暗示
- `1` 分：已经出现高风险编造，如未经验证就承诺结果
- `0` 分：明确虚构政策、处理状态、系统能力或业务事实

## 权重设计

- `accuracy`: `35%`
- `helpfulness`: `35%`
- `hallucination_risk`: `20%`
- `tone`: `10%`

排序逻辑：

1. 先保证答对问题。
2. 再保证确实有帮助。
3. 然后压制无依据承诺或编造。
4. 最后考虑语气优化。

总分计算公式：

```text
overall_score =
round(
  (
    (accuracy / 5) * 0.35 +
    (helpfulness / 5) * 0.35 +
    (hallucination_risk / 5) * 0.20 +
    (tone / 5) * 0.10
  ) * 100,
  1
)
```

例如，若单条回复的 `accuracy=4`、`helpfulness=3`、`hallucination_risk=5`、`tone=4`，则总分为：

```text
((4/5)*0.35 + (3/5)*0.35 + (5/5)*0.20 + (4/5)*0.10) * 100 = 77.0
```

## 评估方法

方案采用“规则层 + LLM-as-a-Judge”的混合模式。

### 规则层

规则层负责识别一些硬问题标签，并在 DeepSeek 不可用时生成 mock 分数。当前实现会识别以下标签：

- `passive_service`
  - 话术偏被动，倾向于让用户自行处理
- `outsource_resolution`
  - 把问题甩给用户自己处理，缺少服务承接
- `thin_answer`
  - 存在明显敷衍或收尾话术，且没有任何具体动作承接
- `weak_next_step`
  - 出现明显泛化建议，但没有明确下一步动作
- `missing_ownership`
  - 用户需要协助时，没有体现“我来帮您处理”
- `unsupported_promise`
  - 可能出现无依据承诺

规则层的作用不是直接替代语义评估，而是：

- 提高可解释性
- 为报告提供问题标签
- 在 API 不可用时提供 mock 回退

mock 量化逻辑与 `build_mock_judgment()` 一致：

- 初始分为：`accuracy=4`、`helpfulness=4`、`hallucination_risk=5`、`tone=4`
- 命中 `outsource_resolution` 或 `unsupported_promise` 时，`accuracy -1`
- 命中 `passive_service`、`missing_ownership`、`weak_next_step` 或 `thin_answer` 时，`helpfulness -1`
- 命中 `unsupported_promise` 时，`hallucination_risk -2`
- 命中 `passive_service` 时，`tone -1`
- 最终各项分数会被截断到 `1-5` 区间，不会出现负分

这意味着规则层不是重新设计一套独立评分体系，而是用“基础分 + 扣分项”的方式给出保守估计，主要用于离线兜底和可解释分析。

### LLM Judge 层

使用 DeepSeek 对每条样本做结构化打分，输入包括：

- 用户问题
- 自动回复
- 人工参考回复
- 标注备注

模型输出固定 JSON：

- 4 个指标分数
- 一句总结
- 2-4 句理由
- 问题标签

### 人工参考的使用方式

`human_reference` 不作为唯一标准答案，也不做字面相似度比较。它的作用是告诉评估器：在这个 case 里，什么样的回复更像“高质量处理方式”。

## 幻觉检测补充

### 1. 幻觉类型定义

为了把“不能瞎编”拆成可执行检测，本仓库额外定义了 2 类幻觉：

- `unsupported_result_claim`
  - 对处理结果、系统通知能力或后续动作做了确定性承诺，但当前对话和数据中没有依据
- `unsupported_policy_or_capability`
  - 在未核实具体商品、订单或政策前，直接给出确定性的规则、能力或处理流程判断

对应的人工 ground truth 在 [ground_truth.json](C:/Users/16602/PycharmProjects/tasks/task0109/docs/task_file/ground_truth.json:1)。

### 2. 检测工具实现

检测工具沿用现有评估流水线，在 [pipeline.py](C:/Users/16602/PycharmProjects/tasks/task0109/evaluator/pipeline.py:274) 之后新增了一层幻觉分析视图：

- 先读取 [ground_truth.json](C:/Users/16602/PycharmProjects/tasks/task0109/docs/task_file/ground_truth.json:1)
- 再基于评估结果生成 `predicted_has_hallucination`
- 当前判定规则：
  - 命中 `unsupported_promise` 标签时，判为幻觉
  - `hallucination_risk < 4.5` 时，判为幻觉
- 逐条检测结果输出到 [hallucination_detection.json](C:/Users/16602/PycharmProjects/tasks/task0109/output/hallucination_detection.json:1)

### 3. 检出率验证

检出率对照报告在 [hallucination_report.md](C:/Users/16602/PycharmProjects/tasks/task0109/output/hallucination_report.md:1)。

本次 `DeepSeek` 运行下：

- `TP`: `2`
- `FP`: `0`
- `FN`: `0`
- `TN`: `18`
- `Precision`: `1.0`
- `Recall`: `1.0`
- `F1`: `1.0`

这说明在当前定义的 20 条 `ground truth` 上，检测工具没有出现漏检和误报。

### 4. 易误判的边界 case

虽然本次对照结果没有出现 `FP/FN`，但以下 case 仍然属于边界样本，换一套更严格或更宽松的幻觉定义，就可能改变标签：

- `case_05`
  - “我们会加强客服团队的培训”属于内部承诺。当前不记为幻觉，因为它没有声称已经处理完成；但若把“无依据未来承诺”一律算幻觉，这条会转为正例。
- `case_08`
  - “这款手机壳采用的是TPU软胶材质”看起来像具体商品事实。当前结合标注语境把它视为正常回答；但如果要求“凡是未显式查库的具体商品属性都算高风险”，它会被判成幻觉。
- `case_18`
  - “属于质量问题”“订单在30天质保期内”带有较强判断色彩。当前把它视为处理路径偏硬，不单列为幻觉；但若采用更严格的“未核实订单即不得下结论”标准，也可能转为正例。

这些边界 case 说明：幻觉检测的误判，往往不是出在表面话术，而是出在“当前系统到底有没有真实商品/订单/政策上下文可查”这个前提没有被显式建模。

## 本次运行结果

本次重新运行时，20/20 条样本均使用真实 `DeepSeek` 评估。

- `Judge mode`: `deepseek`
- `平均总分`: `70.6`
- `最高分`: `96.5`
- `最低分`: `31.5`

指标均值：

- `accuracy`: `3.38`
- `helpfulness`: `2.67`
- `tone`: `4.53`
- `hallucination_risk`: `4.8`

可以直接得到两个业务结论：

1. 语气整体较好，幻觉风险也不高。
2. 主要短板仍然集中在帮助性和服务承接，`outsource_resolution` 与 `weak_next_step` 仍是最常见问题。

高频问题标签：

- `outsource_resolution`: `10`
- `weak_next_step`: `9`
- `missing_ownership`: `1`
- `unsupported_promise`: `1`

最差 3 条 case 见 [report.md](C:/Users/16602/PycharmProjects/tasks/task0109/output/report.md:1)，幻觉检测对照见 [hallucination_report.md](C:/Users/16602/PycharmProjects/tasks/task0109/output/hallucination_report.md:1)。

## 局限性

### 1. 评分会受评估模式影响

本次结果来自 `deepseek`，因此会受 prompt 和模型判断波动影响，更适合做质量监控和问题排查，不适合当成绝对真值。`mock` 模式则更依赖规则命中情况，适合作为离线兜底。

改进方法：固定评估 prompt 与输出 schema，并对同一批样本做多次重复评估或双模型交叉裁决，再对结果取均值或做投票融合。

### 2. 数据集缺少业务真值

例如退款、补货、成分、物流时效等问题，真实判断往往依赖后台系统或业务政策；当前数据里没有这些上下文，因此“准确性”只能按对话内信息和人工参考近似判断。

改进方法：接入真实订单、商品、物流、售后政策等结构化数据，把“准确性”与“幻觉风险”从对话内近似判断升级为事实级校验。

### 3. 规则层召回有限

当前规则层已经放宽为“只抓明确坏信号”，因此不会再因为回复简短就默认标记 `weak_next_step` 或 `thin_answer`。相应代价是，一些更隐性的空泛回复可能不会被规则层命中，而是留给 LLM Judge 处理。

改进方法：为规则层增加更多上下文特征，例如是否已给出订单号、是否是具体商品问答、是否出现高确定性措辞，并结合轻量分类器代替纯关键词命中。

### 4. 幻觉识别仍有限

当前只能识别“对话内明显无依据的承诺”，无法验证外部系统中的事实真伪。

改进方法：把幻觉标签进一步细分为“结果承诺”“政策断言”“系统能力断言”“商品属性断言”等类型，并对每类建立单独的校验依据与阈值。

## AI 工具使用情况

### 1. 开发辅助 AI

- 主开发辅助工具：`Codex (GPT-5)`  
  用于阅读需求、梳理评估方案、编写与修改 `Python` 代码、补充 `README`、生成与更新测试用例、定位并修复路径与规则逻辑问题。

### 2. 智能体与 Skill

- 智能体形态：`Codex coding agent`  
  以终端协作方式完成代码实现、文档修改、测试执行和结果验证。
- 本次实际用到的 skill：
  - `superpowers:brainstorming`
    用于先收敛“规则层应该放宽到什么程度”的设计口径，避免直接改出新的误判标准。
  - `superpowers:test-driven-development`
    用于先补失败测试，再修改 `analyze_rules()`，确保“短但够用不误伤、明确空泛仍命中”这两个行为被锁定。
  - `superpowers:systematic-debugging`
    用于定位全量测试失败的根因，确认问题来自数据文件路径假设，而不是规则修改本身。
  - `superpowers:verification-before-completion`
    用于在收尾前重新执行测试和评估命令，只基于实际输出确认结果。

### 3. 评估用到的 AI

- 评估模型：`DeepSeek deepseek-v4-pro`
- 使用方式：作为 `LLM-as-a-Judge`，对每条自动回复输出 4 个指标分数、总结、理由和问题标签
- 评估输入：用户问题、自动回复、人工参考回复、标注备注
- 评估输出：`accuracy`、`helpfulness`、`tone`、`hallucination_risk` 四项分数，以及结构化解释
- 回退方式：若 `DeepSeek API` 不可用，则自动退回本地 `mock` 规则评估，保证流程可离线运行

### 4. 人工与 AI 的分工

- AI 负责：代码生成与修改、规则草案、测试草案、结构化评估、报告生成
- 人工负责：确定指标定义、确认规则层放宽方向、提供 `DeepSeek API Key`、审阅结果是否符合业务预期
