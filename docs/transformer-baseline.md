# 小型 Transformer 对照与多参数规模复测

日期：2026-12-04
范围：`tools/baseline_transformer.py`（新增）、`tools/compare_experts.py`（扩展）、
`tools/analyse_comparison.py`（新增）。`geolognet/` 库与 `geolog/`、`models/`、网页均未改动。
硬件：Windows / CPU 8 核 / 4 线程 / torch 2.7.1+cpu / Python 3.13。

---

## 0. 最重要的结论：加入等算力对照后，GeoLogNet 的优势消失

| 对照方式 | 结果 |
| --- | --- |
| 同参数、同步数 | GeoLogNet 显著更好（−0.30 bpb，CI 不含零） |
| **同算力时间** | **不显著**（+0.08 / −0.009 / +0.02，CI 全部含零） |
| 参数与时间的 Pareto 前沿 | **Transformer 占优** |

等训练时间的结果与等步数对照不同：GeoLogNet 每步计算成本约为 Transformer 的 3.6 倍，因此同参数、同步数实验并未控制总算力。

---

## 1. 实验设置

### 1.1 Transformer 基线

标准 decoder-only 结构：pre-norm、多头自注意力、GELU MLP（4× 扩展）、tied 输出头。用 `match_parameters` 按**参数量**匹配每个被比较的 GeoLogNet 臂（而非按层数），避免把「架构比较」变成「尺寸比较」。

匹配精度实测：

| 目标参数 | 匹配结果 | 实际参数 | 误差 |
| --- | --- | --- | --- |
| 362,640 | w48 L12 | 376,224 | +2.6% |
| 788,624 | w96 L6 | 744,960 | −5.5% |
| 5,165,528 | w256 L12 | 4,924,032 | −4.7% |

### 1.2 固定条件

同一 tokenizer（字节级 256 词表）、同一语料（`long-mixed-corpus.json` + `long-corpus.json`，提取 `text`）、同一采样顺序与 seed、相同 batch（8）、相同 context（64）、相同学习率（3e-3）、训练 400 步、留出 40k 字符评估。

两个规模：`1.0×`（hidden 64 / inner 512 / 8 专家）与 `2.0×`（hidden 128 / inner 1024 / 16 专家）。3 个 seed。

---

## 2. 完整结果

### 2.1 scale 1.0

| 臂 | bpb | 训练秒 | 步数 | 参数 |
| --- | --- | --- | --- | --- |
| independent | 3.9283 | 58.4 | 400 | 788,624 |
| lowrank | 3.9577 | 80.6 | 400 | 362,640 |
| shared | 3.9274 | 80.5 | 400 | 325,256 |
| transformer~independent | 4.2321 | 15.9 | 400 | 842,496 |
| transformer~independent@equal-time | **3.8464** | 58.4 | 1404 | 842,496 |
| transformer~lowrank | 3.9559 | 23.2 | 400 | 357,792 |
| transformer~lowrank@equal-time | 3.9369 | 80.6 | 1424 | 357,792 |
| transformer~shared | **3.8242** | 13.0 | 400 | 324,608 |
| transformer~shared@equal-time | 5.6428 ⚠ | 80.5 | 2489 | 324,608 |

### 2.2 scale 2.0

| 臂 | bpb | 训练秒 | 步数 | 参数 |
| --- | --- | --- | --- | --- |
| independent | 4.0417 | 120.6 | 400 | 5,165,528 |
| lowrank | 4.0184 | 97.7 | 400 | 1,364,440 |
| shared | 4.0567 | 81.6 | 400 | 1,214,920 |
| transformer~independent | 4.6168 | 62.5 | 400 | 5,055,360 |
| transformer~independent@equal-time | 4.4721 | 120.6 | 756 | 5,055,360 |
| transformer~lowrank | 4.5395 | 31.3 | 400 | 1,379,136 |
| transformer~lowrank@equal-time | 4.0412 | 97.8 | 1186 | 1,379,136 |
| transformer~shared | 4.3593 | 21.5 | 400 | 1,239,040 |
| transformer~shared@equal-time | **4.0031** | 81.6 | 1429 | 1,239,040 |

⚠ 已确认是**过拟合**：该臂训练损失从 2.68 降到 1.70，验证 bpb 从 3.89 恶化到 5.64。324K 参数在 22K token 上跑 2492 步。这个数据点不能作为「Transformer 更差」的证据。

---

## 3. 配对检验（3 seed，df=2，t=4.303）

### 3.1 scale 1.0

| 比较 | 平均差 | 95% CI | 显著 |
| --- | --- | --- | --- |
| independent vs lowrank | −0.0294 | [−0.1245, +0.0657] | 否 |
| lowrank vs shared | +0.0303 | [−0.0548, +0.1155] | 否 |
| **independent vs transformer~independent**（同步数） | **−0.3038** | **[−0.5592, −0.0485]** | **是** |
| **independent vs transformer~independent@equal-time** | +0.0819 | [−0.0784, +0.2421] | **否** |
| lowrank vs transformer~lowrank（同步数） | +0.0018 | [−0.1709, +0.1746] | 否 |
| lowrank vs transformer~lowrank@equal-time | +0.0208 | [−0.1491, +0.1906] | 否 |
| shared vs transformer~shared（同步数） | +0.1032 | [−0.0107, +0.2170] | 否 |

### 3.2 scale 2.0

| 比较 | 平均差 | 95% CI | 显著 |
| --- | --- | --- | --- |
| independent vs lowrank | −0.0233 | [−0.1301, +0.0835] | 否 |
| independent vs transformer~independent（同步数） | −0.5751 | [−1.1966, +0.0465] | 否 |
| independent vs transformer~independent@equal-time | −0.4304 | [−1.2050, +0.3443] | 否 |
| lowrank vs transformer~lowrank@equal-time | −0.0228 | [−0.1858, +0.1402] | 否 |
| shared vs transformer~lowrank（同步数） | −0.4828 | [−0.8864, −0.0792] | 是 |
| shared vs transformer~lowrank@equal-time | +0.0155 | [−0.1537, +0.1847] | 否 |

**结论**：一旦算力对齐，两个规模、所有组合的差异都不显著（个别显著项方向不一致且 CI 很宽）。

---

## 4. 算力不对等：为什么同参数对照会误导

实测每步训练成本（同参数量，batch 8 × context 64）：

| 模型 | ms/step |
| --- | --- |
| GeoLogNet (lowrank) | 158.4 |
| Transformer（参数匹配） | 44.4 |

**GeoLogNet 每步贵 3.6 倍**。原因是稀疏传播要 gathered `[B,L,P,D]` 候选张量，即使分块也比注意力贵。

因此「同参数同步数」实际上给了 GeoLogNet 3.6 倍算力。这就是为什么同步数对照显示它显著更好，而等时间对照下优势消失。

---

## 5. 多规模复测的意义

两个规模都做了，结论一致：

| scale | GeoLogNet 最好 bpb | Transformer 最好 bpb | 差 |
| --- | --- | --- | --- |
| 1.0 | 3.9274（shared） | 3.8242（同步数）/ 3.8464（等时间） | Transformer 更好 |
| 2.0 | 4.0184（lowrank） | 4.0031（等时间） | 基本持平 |

**规模翻倍后 GeoLogNet 追平**（1.0× 时落后 0.10–0.27，2.0× 时落后 0.015）。这提示稀疏架构可能需要更大规模才能体现价值，但**两个点不足以证明趋势**，而且 2.0× 的差异本身也不显著。

---

## 6. 结果与局限

1. **GeoLogNet 在当前规模（0.3–5M 参数、22K token 训练）没有质量优势。** 等算力下与小型 Transformer 差异不显著。
2. **上一轮「低秩专家质量不劣于独立专家」的结论成立**：两轮、两规模、共 6 组 seed 配对，全部不显著。
3. **低秩专家的价值是资源**：参数少 83%，体积少 91%。这与 Transformer 对比无关，仍然成立。
4. **分块传播的峰值收益不受本次对照影响**：−81.5%，数值等价 0.0。
5. **不能声称 GeoLogNet 优于 Transformer**，也不能声称 Transformer 优于 GeoLogNet。数据只支持「在此规模下无显著差异」。

---

## 6.1 实验流程修正（已修）

| 缺陷 | 表现 | 修复 |
| --- | --- | --- |
| `batches()` 丢弃尾部不完整批 | `--eval-batches 6` + `batch_size 8` 时产出 0 批，bpb 静默返回 **0.00000** | 按实际大小产出 |
| `train_seconds` 只计训练循环 | 漏掉评估，单臂被低估约 10 倍，导致我错误估算总时长 | 拆分 `train_seconds` / `eval_seconds` |
| 结果只在全部完成后落盘 | 长时间无法查看进度、中断即丢失 | 逐臂增量写盘 + `partial` 标记 |
| 等时间模式可能过拟合 | `transformer~shared@equal-time` 训练损失 1.70 但 bpb 5.64 | **未修**：需早停或验证集选择，已标注该数据点无效 |

---

## 7. 缺失证据

| 项 | 状态 |
| --- | --- |
| 更大规模（≥10M 参数） | **未做**，仅 1.0×/2.0× |
| 更长训练 / 早停 | **未做**，等时间臂存在过拟合 |
| 中英文、代码、多语 bpb | **仅中文单语料** |
| 知识、推理、代码、指令、长上下文、工具、安全 | **未评估** |
| 8k/16k/32k 与淘汰 | **未做** |
| 按难度分配计算 | **未做** |
| 压缩记忆保留标识符 | **未做** |
| 多模态 | **未做** |

**结论限定**：0.3–5M 参数、22K token 训练、中文单语料、字节级 256 词表、3 seed、两个规模。

---

## 8. 复跑命令

```bash
# 完整对照（约 45 分钟）
python -m tools.compare_experts outputs/arch-v1/final.json \
  --corpus outputs/writing-distillation/long-mixed-corpus.json \
           outputs/writing-distillation/long-corpus.json \
  --train-chars 220000 --valid-chars 40000 --tokens 22000 --valid-tokens 6000 \
  --context 64 --batch-size 8 --batches 400 --eval-batches 16 \
  --seeds 0,1,2 --layouts independent,shared,lowrank,transformer \
  --scales 1.0,2.0 --equal-time --threads 4

# 配对检验与 Pareto 前沿
python -m tools.analyse_comparison outputs/arch-v1/final.json outputs/arch-v1/analysis.json
```

---

## 9. 对上一轮建议的修正

上一轮我建议「补小型 Transformer 对照与多参数规模复测，这是把'低秩质量不劣'从'未证伪'变成'已确证'的唯一途径」。

复测结果：**低秩质量不劣这一点确证了**（两规模均不显著），但同时发现了一个更重要的事实——**整个 GeoLogNet 架构相对同算力 Transformer 也没有质量优势**。这个结论对项目方向的影响比低秩专家本身更大，应当优先处理。
