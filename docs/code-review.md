# 架构代码审查报告

日期：2026-12-05
对象：`geolognet/`（configuration / modeling / generation / memory / `__init__`，共 1931 行）
范围：仅库本体、库测试与审查工具。`geolog/`、`models/`、网页、CLI、语料均未改动。

---

## 结论

**发现并修复 4 个真实缺陷（3 个会产生错误结果或死参数，1 类配置字段静默失效），另有 1 个是我的审查脚本自身的错误。**

修复后：98 项库测试通过、9 组不变量全部成立、因果性 leak = 0.0、真实规模运行正常、既有 43 项研究测试未受影响。

---

## 1. 先建立可自动检查的不变量

读代码找缺陷效率低且容易漏。我先写 `tools/audit_invariants.py`，用 9 组可证伪的检查横扫配置与路径：

| 不变量 | 覆盖 | 结果 |
| --- | --- | --- |
| 27 种几何组合可构建且输出有限 | 无专家、单专家、全激活、最小池、多布局、无 reasoner、分块 1/7… | ok |
| 所有参数获得梯度 | 3 布局 × 3 序列长度 | ok |
| 因果性成立 | 5 变体 × 3 处扰动 | ok |
| 增量等于完整前向 | 15 组长度/分块组合 | ok |
| 读出遵守预算 | 预算 1/2/4/8 | ok |
| 生成边界行为 | 零预算、超长提示、上下文耗尽、单 token、会话 | ok |
| 检索有界且因果 | 4 种记忆规模 + 空记忆 | ok |
| 淘汰后位置可寻址 | 容量 1/2/5 | ok |
| 保存加载往返 | 3 种布局 | ok |

**9/9 全部成立**（修复后）。

---

## 2. 修复的真缺陷

### 2.1 输出超出上下文上限一个 token（真实缺陷）

**触发条件**：提示长度正好等于 `max_position_embeddings`。

**症状**：实测 `prompt=24, 上限=24, budget=4` → 输出 **25 个 token**，越界 1。

**根因**：容量检查放在追加之后。提示占满时，`prefill` 仍成功并产出首 token，而首 token 走的是 prefill 的 logits，没经过循环体内的检查。

**修复**：在采样**前**先检查 `len(sequence) >= limit`。

**验证**：

| 提示 | 预算 | 修复前 | 修复后 |
| --- | --- | --- | --- |
| 20 | 99 | 24 | 24 |
| 23 | 99 | 24 | 24 |
| 24 | 4 | **25（越界）** | **24（new=0）** |
| 24 | 1 | — | 24（new=0） |

### 2.2 `node_key` 在 `key_width == hidden_size` 时成为死参数（真实缺陷）

**症状**：该几何下 `retriever.node_key.weight` 永远无梯度。

**根因**：`score_nodes` 用宽度推断「是否已投影」：

```python
if keys.shape[-1] != self.config.key_width:   # 等宽时跳过
    keys = self.node_key(keys)
```

当 `key_width == hidden_size`，条件恒假，投影被永久跳过。

**修复**：改为显式 `projected: bool = False` 契约，不再靠宽度猜测；宽度不符时抛错而不是静默继续。

**验证**：`key_width ∈ {8, 32, 64}` 三种情况均 **0 死参数**；`projected=True` 配错误宽度会抛 `ValueError`。

### 2.3 配置校验遗漏两类非法值（真实缺陷）

| 输入 | 修复前 | 修复后 |
| --- | --- | --- |
| `propagation_chunk=-5` | **接受**（0 才是「整段一块」的合法言，负值不是尺寸） | 拒绝 |
| `expert_layout='nope'` | **接受**，直到建模时才报错 | 构造期拒绝 |
| `context_candidates=0` | 接受 | 拒绝 |

放在构造期而非建模期，是因为配置文件写错时应该立刻知道。

### 2.4 四个配置字段声明了但无人读取（静默失效）

**症状**：改动它们对模型毫无影响，使用者无法察觉。

| 字段 | 处理 |
| --- | --- |
| `context_candidates` | **删除**——与已生效的 `retrieval_max_spans` 语义重复 |
| `span_capacity` | **删除**——跨度记录容量由记忆模块自行管理 |
| `memory_slots` | **删除**——摘要宽度就是 `hidden_size`，无独立槽位数 |
| `commit_encoded_blocks` | **删除**——「提交时编码、跨请求复用」功能未实现，留开关会误导 |
| `expert_balance_weight` | **接入**——原先损失里硬编码 `0.01`，现改为读配置，且 0 可真正关闭 |

字段总数 44 → 40（`architectures`、`model_type` 属外部工具用的元数据，保留）。

新增测试 `test_every_declared_field_is_actually_read_somewhere` 扫描源码，防止再引入空字段。

**验证**：`expert_balance_weight` 取 0 / 0.05 / 0.5 时损失分别为 4.8724 / 4.8729 / 4.8767，确认生效；旧配置若仍带已删键，加载时被忽略而非报错。

---

## 3. 我的审查脚本自身的错误（不是库的缺陷）

首轮审查报「增量与完整前向在短序列不一致，L=7 差 8.31e-03」。追查后确认是**审查脚本的 off-by-one**：

```
prefill 的 logits 预测位置 L 的 token
decode_step 的 logits 预测位置 L+1 的 token
```

我在循环里先追加 token、再拿 `prefill` 的旧 logits 与 `full(L+1)` 比，位置差了一位。库本身正确：

```
full(prompt) vs prefill          : 0.0
full(L+1)    vs decode_step      : 2.98e-08
```

库内已有测试的写法是正确的（先比后追加）。已修正审查脚本，并在注释中记录这个坑。

---

## 4. 逐项人工复核（自动化覆盖不到的部分）

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| `_masked_softmax` 全屏蔽行 | 读码 + 实测预算 1/2/3 | 先填零再 softmax，无 NaN，反向也安全 |
| 候选池是否读未来 | 直接打印各位置候选 | 无未来索引；仅位置 0 自引用（无可读前文） |
| 缓存块与完整前向一致性 | 逐步比对块数与块值 | 8 步全部一致，差 **0.0** |
| `prompt_length` 语义 | 比对 `_reasoned` 张量 | 提示内逐位变化，正文复用边界计划 ✓ |
| padding 隔离 | 改填充 token 看有效位置 | 有效位置 logits 差 **0.0** |
| 部分候选被 budget 屏蔽时 | 预算 1/2/4/8 实测 | 池化数始终 ≤ 预算 |
| `find` 缓存与淘汰交互 | 容量 3、40 次写入 | 返回位置全部落在活叶内 |
| 配置字段可克隆性 | 遍历 44 个字段 | 全部保值 |
| 分块解码时候选索引 | 6 步逐次记录 | 与 `position // leaf_tokens` 一致 |

---

## 5. 当前状态

| 项 | 结果 |
| --- | --- |
| 库测试 | **98 项通过**（原 84 + 新增 14） |
| 不变量审查 | **9/9** |
| 因果性 | leak = **0.0** |
| 契约检查 | consistent（导出、README 示例、签名） |
| 静态检查 | clean |
| 死参数 | **0**（含 `key_width == hidden` 边界、真实规模反向传播验证） |
| 配置字段有效性 | **40 个字段全部被读取**（元数据 2 个除外） |
| 真实规模 | 1.04 亿参数、64 token 前向 3.03s（含反向）、无 NaN |
| 保存/加载 | 3 布局 logits 一致、输出头重新绑定 |
| 既有研究测试 | 43 项通过 |
| `geolog/` 与网页 | 正常（v21 `508ebef6a52f`） |

---

## 6. 新增回归测试（14 项）

`InvariantRegressionTest` 与 config 补充：

1. 输出永不超出上下文上限（6 组边界）
2. 满上下文提示产出 0 个 token
3. `key_width == hidden` 时无死参数
4. `score_nodes` 拒绝宽度不符的 `projected=True`
5. padding 不影响有效位置
6. 候选池无未来索引
7. `prompt_length` 把共享计划限制在正文
8. 16 种几何组合可运行且无 NaN、停止概率在 [0,1]
9. 负 `propagation_chunk` 被拒
10. 未知 `expert_layout` 在配置期被拒
11. 40 个配置字段全部可克隆
12. **每个配置字段都真的被读取**（防空洞字段）
13. `expert_balance_weight` 可配置、0 可关闭、越界被拒
14. 带已删字段的旧配置仍可加载

---

## 7. 复跑命令

```bash
python -m unittest tests.test_geolognet_library
python -m tools.audit_invariants outputs/audit-v1/final.json
python -m tools.probe_causality outputs/audit-v1/causality.json
python -m tools.check_library_contract
python tools/check_static.py geolognet/*.py
```

---

## 8. 审查范围与遗留问题

1. **这是结构正确性审查，不是语义能力验证。** 修好的缺陷都属「会产生错误结果、死参数或空开关」，不代表模型输出质量提升。
2. **会话快照仍逐块重编码**：每轮请求都会对所有已提交叶块重新取嵌入并投影。这是已知的性能项，不是错误；优化需要引入跨请求缓存，审查时尚未实现。
3. **长上下文 8k+、工具使用、安全等能力维度未评估**——属于能力测量，不在代码正确性范围。
4. 审查基于 27 种几何组合与 15 组长度/分块组合的扫描，不是穷举所有配置空间。
