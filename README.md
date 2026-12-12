# GeoLogNet

**共享参数的循环稀疏神经推理框架。**

GeoLogNet（GLN）将推理组织为连续的状态传播：读取一条证据，生成中间结论，再决定继续、回退或结束。同一组神经参数在各轮复用，推理深度由执行过程决定。

当前形式化推理实现采用明确的职责分工：GLN 负责推导与执行控制，微型 Transformer 负责选址，通用执行器负责工作区、回退和预算管理。两者之间只传递整数地址。

[架构与接口](docs/propagation-framework.md) · [实验结果](docs/iterative-propagation-20261212.md) · [文档目录](docs/README.md)

## 设计特点

- **深度可变，参数共享。** 中间结论进入下一轮传播，延长推理链无需逐层增加独立网络。
- **稀疏读取，显式预算。** 读取数、路由动作、执行轮数和栈深度分别设限，预算耗尽有独立状态。
- **推导过程可追溯。** 派生节点保留因果来源，失败分支与最终证明路径可以分别审计。
- **推理与检索解耦。** 地址路由器不向 GLN 传递隐藏向量，也不承担结论生成和证明终止判断。
- **执行机制可复用。** 完整运行、逐轮调试、暂停续跑和快照分支共用一个执行器；领域扩展通过适配器接入。

这一设计把计算深度、证据访问和状态管理分开，使多步推理具备清晰的工程接口，也便于独立评估路由质量与神经推导能力。

## 安装

需要 Python 3.9 或更高版本、PyTorch 2.0 或更高版本。

```bash
pip install -e .
```

`safetensors` 为可选依赖。仓库提供架构、训练及评测工具；训练权重不随源码分发。

## 逐轮推理

```python
from geolognet import IterativeProofConfig, IterativeProofReasoner, ProofFact

# 随机初始化用于演示接口；实际推理需加载训练权重。
model = IterativeProofReasoner(IterativeProofConfig()).eval()
session = model.start_reasoning(
    [ProofFact(0, 1, 1), ProofFact(1, 2, 1)],  # A>B, B>C
    ProofFact(0, 2, 1),                      # 查询 A>C
)
model.advance_reasoning(session, rounds=1)
snapshot = session.fork()
result = model.run_reasoning(session)
print(result.status, result.trace.rounds)
```

`ProofFact` 的变量编号为 A=0 至 Z=25；关系 0 表示等式，关系 1 表示有向关系。`advance_reasoning` 仅限制本次调用的轮数，续跑不会重置整次执行预算。快照为内存状态，不是可跨进程恢复的磁盘检查点。

已有训练权重可通过 `IterativeProofReasoner.from_pretrained(path)` 加载。训练方法、预算与数据条件见[多轮传播实验](docs/iterative-propagation-20261212.md)。

## 实验结果与适用范围

当前结构化推理模型包含 16,938 个 GLN 参数和 675 个路由器参数。三个训练种子均通过同一套 1,280 道固定测试，覆盖等式、有向传递、二十跳链和分叉死路。离线审计验证了 19,394 个神经推导步骤和 1,920 条完整正例证明，详见[实验报告](docs/iterative-propagation-20261212.md)。

这些结果展示了局部神经规则与循环控制组合完成较长推导的可行性。实验使用完整事实节点、固定的 26 个符号坐标、重命名等变特征和显式控制监督；尚未覆盖 AND/OR 多前提证明、量词、否定或自然语言推理。

`not_proved` 表示当前搜索未成功，不构成逻辑否定证书；`budget_exhausted` 表示执行未完成。循环控制、回退和状态去重的贡献应结合消融实验判断，不能仅由长链正确率推断。

## 因果语言模型接口

库中保留 `GeoLogNetForCausalLM`，用于已有语言建模实验与检查点兼容。它采用稀疏传播、分层记忆和增量生成，与上述结构化证明模型使用不同的输入表示和训练路径。

```python
import torch
from geolognet import SparseGraphConfig, GeoLogNetForCausalLM, GenerationConfig, generate

config = SparseGraphConfig(hidden_size=256, cluster_count=64, idea_codes=8)
model = GeoLogNetForCausalLM(config)
ids = torch.tensor([[5, 9, 13, 21]])
output = model(ids, labels=ids)
output.loss.backward()
article = generate(model, ids, GenerationConfig(max_new_tokens=32, temperature=0.0))
```

[语言模型 API](geolognet/README.md)包含生成、会话、专家布局和配置兼容说明。[小型 Transformer 对照](docs/transformer-baseline.md)在已测试规模下未发现等训练时间的显著质量优势；结构化证明实验的结果不用于推断语言建模能力。

## 项目结构

```text
geolognet/    模型、循环执行器、领域适配器与生成接口
tests/        单元测试与接口回归测试
tools/        训练、评测、审计及性能测量工具
docs/         架构说明、实验报告与历史设计
```

## 验证

```bash
python -m unittest discover -s tests
python -m tools.check_static
python -m tools.check_library_contract
```

基础框架抽取后，三个已有检查点共 3 × 1,280 次确定性执行的结论、读取地址、控制操作和推导轨迹与原实现一致。记录见[框架验证数据](docs/measurements/propagation-framework-verification-20261212.json)。

## 许可证

[MIT](LICENSE)
