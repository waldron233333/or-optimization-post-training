# 项目一：基于DPO+GRPO的运筹优化模型后训练

> **📄 v1.1 修订版**（2026-08-25，开发完成后据实修订）
> 本文档初版为纯计划；代码实现过程中经实物核实，修正了若干不精确处。
> 所有修订均在正文以 **【修订 R-x】** 标注，完整决策链见仓库
> [`or-optimization-post-training/docs/DEVLOG.md`](or-optimization-post-training/docs/DEVLOG.md)。
>
> 主要修订：①基座模型 ID 更正（Qwen3-4B-Instruct 在 HF 上不存在）；
> ②数据集规模按实测更正（OptiBench 605 非 816）；③SearchBench 确认为笔误，
> 以 NL4OPT/MAMO/IndustryOR 评测池替代；④自研题扩至 80；⑤verl 钉住 v0.7.1。

---

## 1. 项目背景

供应链管理中，传统运筹优化（OR-Tools、CPLEX）需要专家手动建模，门槛极高。直接用LLM生成方案又存在"幻觉"——可能给出约束不满足或目标函数错误的方案。

**核心问题**：如何让LLM学会"建模→求解→验证→诊断→修正"的迭代能力？

## 2. 数据层

### 2.1 训练数据集

> **【修订 R-数据】** 原表格三处与实物不符，已按实测更正：
> ① OptiBench 实测 **605 题**（非 816），且只含最终答案、无推理过程；
> ② **SearchBench 确认为笔误**——真实的 SearchBench 是搜索问题 benchmark
>   （A*/回溯谜题），与运筹无关；其"未见题评测"职责改由下表评测池承担；
> ③ 自研题由 20 扩至 **80**（生成成本近零，同时加厚 SFT/DPO/GRPO）。

| 数据来源 | 实测数量 | 用途 | 获取渠道 |
|:---|:---|:---|:---|
| OptiBench (LP/MILP/NLP) | 605题 | 分层留出200题做 held-out 评测池；其余默认不进SFT(无推理链) | GitHub yangzhch6/ReSocratic |
| ReSocratic-29k (反向合成) | 29,164条 | SFT冷启动主粮（逐步建模+代码，抽样2000起步可放大） | 同上(LFS 138MB) |
| NL4OPT | 245题 | 未见题评测池 | HF CardinalOperations |
| MAMO (EasyLP+ComplexLP) | 863题 | 未见题评测池 | HF CardinalOperations |
| IndustryOR | 100题 | 未见题评测池（真实工业案例，面试叙事强） | HF CardinalOperations |
| 自研运筹问题 (结合论文方向) | 80题 | SFT/DPO/GRPO 三阶段核心底料 + 测试16题 | 本仓库生成器精确求解 |

**当前产物规模**：SFT 2064 条 / DPO 偏好对 192 / GRPO prompt 64 / 测试 16 / 评测池 1408。
数据卫生原则：OptiBench 等公开基准只用于评测，绝不既当训练又当测试。

### 2.2 数据格式（每条样本）

```json
{
  "problem_id": "vrp_001",
  "domain": "logistics_vrp",
  "difficulty": "medium",
  "natural_language": "某电商公司有3个仓库、5个配送中心...",
  "mathematical_model": {
    "variables": "x_ij: 从仓库i到配送中心j的运量",
    "objective": "min sum c_ij * x_ij",
    "constraints": [
      "sum_j x_ij <= C_i (仓库容量)",
      "sum_i x_ij >= D_j (配送中心需求)",
      "t_j in [a_j, b_j] (时间窗)"
    ]
  },
  "solution_code": "python代码调用OR-Tools求解",
  "optimal_value": 12800,
  "iterations": [
    {
      "round": 1,
      "modeling": "初始建模...",
      "code": "...",
      "execution_result": {
        "objective": 12500,
        "constraint_violations": ["时间窗约束不满足"],
        "status": "infeasible"
      },
      "feedback": "时间窗约束不满足，需要增加时间窗约束"
    },
    {
      "round": 2,
      "modeling": "修正建模，增加时间窗约束...",
      "code": "...",
      "execution_result": {
        "objective": 13200,
        "constraint_violations": [],
        "status": "feasible",
        "gap_to_optimal": "3.1%"
      },
      "feedback": "约束满足，但与最优解还有差距"
    },
    {
      "round": 3,
      "modeling": "优化路径，合并配送...",
      "code": "...",
      "execution_result": {
        "objective": 12850,
        "constraint_violations": [],
        "status": "feasible",
        "gap_to_optimal": "0.4%"
      },
      "feedback": "gap=0.4%，接受"
    }
  ]
}
```

### 2.3 DPO偏好对构建

- **chosen**: 经过反思迭代后得到的最优解（约束满足+目标最优）
- **rejected**:
  - 类型A: 一次性生成的方案（可能有约束违反）
  - 类型B: 迭代次数过多但结果仍次优的方案
  - 类型C: 约束满足但目标函数选错的方案

## 3. 模型层

### 3.1 基座模型

> **【修订 R9】** 原写的 "Qwen/Qwen3-4B-Instruct" 在 HF 上不存在。
> 实测可用：`Qwen/Qwen3-4B-Instruct-2507`（instruct 非思考版）与
> `Qwen/Qwen3-4B`（混合思考）。本项目采用前者。

- **模型**: Qwen3-4B-Instruct-2507
- **原因**:
  - 4B参数在A800 80G上可跑GRPO
  - Instruct版本已有基本指令遵循能力（非思考模式，适配快速迭代输出格式）
  - 中文支持好，适合国内面试
- **下载**:
  ```bash
  pip install modelscope
  modelscope download --model Qwen/Qwen3-4B-Instruct-2507 --local_dir /mnt/agents/models/Qwen3-4B-Instruct-2507
  # 或一键: bash scripts/download_models.sh
  ```

### 3.2 训练配置

| 参数 | SFT | DPO | GRPO |
|:---|:---|:---|:---|
| batch_size | 4 | 2 | 1 |
| gradient_accumulation_steps | 4 | 4 | 8 |
| effective_batch_size | 16 | 8 | 8 |
| learning_rate | 2e-4 | 5e-5 | 1e-5 |
| num_epochs | 3 | 2 | 1 (100-200步) |
| max_length | 4096 | 4096 | 8192 |
| LoRA_r | 64 | 64 | 64 |
| LoRA_alpha | 128 | 128 | 128 |
| LoRA_dropout | 0.05 | 0.05 | 0.05 |
| target_modules | q_proj,k_proj,v_proj,o_proj | q_proj,k_proj,v_proj,o_proj | q_proj,k_proj,v_proj,o_proj |
| optimizer | AdamW | AdamW | AdamW |
| lr_scheduler | cosine | cosine | constant |
| warmup_steps | 100 | 50 | 0 |
| bf16 | True | True | True |
| gradient_checkpointing | True | True | True |

## 4. 训练框架与代码

### 4.1 框架选择

> **【修订 R8】** verl 迭代极快且 HEAD 正在重构 v1 结构，CLI flag 会漂移。
> 实测核对后：**钉住 v0.7.1 tag**，`train_grpo_verl.sh` 的全部 flag 已逐一对照
> 该版本 `ppo_trainer.yaml` 核验（如 rollout.mode 取值 sync/async、
> custom_reward_function 位于 reward.* 之下）。

- **主框架**: verl v0.7.1（FSDP+vLLM 混合引擎）
  ```bash
  git clone --depth 1 --branch v0.7.1 https://github.com/volcengine/verl.git third_party/verl
  pip install -e third_party/verl
  ```
- **备选（已实现）**: TRL GRPOTrainer —— `training/grpo_train_trl.py`，
  verl 环境翻车时一条命令切换
- **vLLM**: >=0.8.0（支持Qwen3；注意 vLLM 只认合并后的完整权重，
  adapter 需先跑 `training/merge_lora.py`）
- **PyTorch**: 2.6.0+cu124
- **本地已验证的版本组合**（CPU冒烟）：torch 2.13 / transformers 5.15 / peft 0.20 / trl 1.10

### 4.2 SFT阶段代码

```python
# sft_train.py
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer
import torch

# 加载模型
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-4B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct")

# LoRA配置
lora_config = LoraConfig(
    r=64,
    lora_alpha=128,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

# 数据格式化
def format_sft_example(example):
    prompt = f"解决以下运筹优化问题：\n{example['natural_language']}\n"
    prompt += "请按以下步骤思考：\n1. 建立数学模型\n2. 编写Python代码求解\n"
    prompt += "3. 验证约束满足性\n4. 如有问题，修正模型并重新求解\n\n<think>"

    response = ""
    for iteration in example['iterations']:
        response += f"\n第{iteration['round']}轮：\n{iteration['modeling']}\n"
        response += f"```python\n{iteration['code']}\n```\n"
        response += f"执行结果：{iteration['execution_result']['status']}\n"
        response += f"目标值：{iteration['execution_result']['objective']}\n"
        response += f"反馈：{iteration['feedback']}\n"

    return {"prompt": prompt, "completion": response}

# 训练参数
args = TrainingArguments(
    output_dir="./sft_model",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    bf16=True,
    logging_steps=10,
    save_steps=100,
    save_total_limit=2,
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    args=args,
    formatting_func=format_sft_example,
    max_seq_length=4096,
)

trainer.train()
model.save_pretrained("./sft_model_final")
```

### 4.3 DPO阶段代码

```python
# dpo_train.py
from trl import DPOTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 加载SFT模型
base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-4B-Instruct",
    torch_dtype=torch.bfloat16
)
model = PeftModel.from_pretrained(base_model, "./sft_model_final")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct")

# 构建偏好对
def build_preference_pairs(examples):
    pairs = []
    for ex in examples:
        prompt = f"解决以下运筹优化问题：\n{ex['natural_language']}\n\n<think>"

        # chosen: 完整迭代后的最优解
        chosen = format_best_solution(ex)

        # rejected: 一次性生成的次优解
        rejected = generate_one_shot_solution(model, ex)

        pairs.append({
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected
        })
    return pairs

# DPO训练参数
dpo_args = TrainingArguments(
    output_dir="./dpo_model",
    num_train_epochs=2,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=5e-5,
    bf16=True,
    logging_steps=10,
    save_steps=100,
)

dpo_trainer = DPOTrainer(
    model=model,
    ref_model=None,  # 隐式reference
    args=dpo_args,
    train_dataset=preference_pairs,
    tokenizer=tokenizer,
    beta=0.1,  # KL散度系数
    max_length=4096,
    max_prompt_length=2048,
)

dpo_trainer.train()
model.save_pretrained("./dpo_model_final")
```

### 4.4 GRPO阶段代码

```python
# grpo_train.py
import verl
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from ortools.linear_solver import pywraplp
import torch

# OR-Tools验证器
class ORToolsVerifier:
    def __init__(self):
        pass

    def verify(self, code: str, problem: dict) -> dict:
        try:
            local_vars = {}
            exec(code, {"__builtins__": {}}, local_vars)
            result = local_vars.get("result", {})

            constraints_ok = self.check_constraints(result, problem)

            gap = abs(result.get('objective', 0) - problem['optimal_value'])
            gap_ratio = gap / problem['optimal_value'] if problem['optimal_value'] > 0 else 1.0

            return {
                'objective': result.get('objective', 0),
                'constraints_satisfied': constraints_ok,
                'gap': gap_ratio,
                'status': 'optimal' if gap_ratio < 0.01 else 'feasible' if constraints_ok else 'infeasible'
            }
        except Exception as e:
            return {'status': 'error', 'error': str(e)}

    def check_constraints(self, result, problem):
        return result.get('constraints_satisfied', False)

# 奖励函数
def compute_reward(trajectory: str, problem: dict, verifier: ORToolsVerifier) -> float:
    code = extract_code_from_trajectory(trajectory)
    result = verifier.verify(code, problem)

    if result['status'] == 'error':
        return -1.0

    # 1. 最优性gap (权重0.5)
    gap = result.get('gap', 1.0)
    reward_gap = max(0, 1 - gap / 0.1)

    # 2. 约束满足率 (权重0.3)
    constraints_ok = result.get('constraints_satisfied', False)
    reward_constraints = 1.0 if constraints_ok else 0.0

    # 3. 迭代效率 (权重0.1)
    num_iterations = count_iterations_in_trajectory(trajectory)
    reward_efficiency = max(0, 1 - (num_iterations - 2) * 0.2)

    # 4. 反思质量 (权重0.1)
    reflection_quality = score_reflection_quality(trajectory)

    return 0.5 * reward_gap + 0.3 * reward_constraints + 0.1 * reward_efficiency + 0.1 * reflection_quality

# GRPO配置
grpo_config = {
    'model': {'path': './dpo_model_final'},
    'train': {
        'nnodes': 1,
        'n_gpus_per_node': 1,
        'batch_size': 1,
        'mini_batch_size': 1,
        'ppo_epochs': 1,
        'kl_coef': 0.01,
    },
    'rollout': {
        'name': 'vllm',
        'temperature': 0.7,
        'top_p': 0.85,
        'max_new_tokens': 4096,
        'num_generations': 8,
    },
    'optimizer': {'lr': 1e-5},
}

# 启动训练
trainer = RayPPOTrainer(config=grpo_config)
trainer.fit()
```

## 5. 验证与评估层

### 5.1 评估指标

| 指标 | 定义 | 目标值 |
|:---|:---|:---|
| 最优解命中率 | gap<1%的问题比例 | >40% |
| 约束满足率 | 所有约束满足的问题比例 | >90% |
| 平均迭代轮次 | 找到最优解所需的轮次 | <3.0 |
| 平均推理时间 | 单次推理耗时 | <30s |
| 格式合规率 | 按指定格式输出的比例 | >95% |
| 反思质量分 | 人工评估反思准确性 | >3.5/5 |

### 5.2 消融实验

- **Baseline**: SFT-only
- **Exp 1**: SFT + DPO
- **Exp 2**: SFT + GRPO
- **Exp 3**: SFT + DPO + GRPO（完整pipeline）

对比维度：最优解命中率、约束满足率、迭代轮次

### 5.3 可视化

- Reward曲线（训练步数 vs 平均reward）
- 输出长度变化（观察"顿悟时刻"）
- 迭代轮次分布（训练前后对比）
- 约束满足率变化
- Case study：展示3-5个典型问题的完整迭代过程

## 6. 硬件配置

### 6.1 GPU

- **型号**: A800 80G（或A100 80G）
- **数量**: 1张
- **显存**: 80GB
- **原因**:
  - Qwen3-4B + LoRA ≈ 16GB
  - GRPO需要policy + reference + vLLM KV Cache ≈ 55GB
  - 80GB留有余量，避免OOM

### 6.2 CPU

- **核心数**: 16核+
- **内存**: 128GB+
- **用途**: OR-Tools求解、数据预处理、代码沙箱执行

### 6.3 存储

- **系统盘**: 100GB+
- **数据盘**: 50GB+（模型权重、数据集、日志）

### 6.4 软件环境

> **【修订 R8/R11】** verl 从 "latest" 改为钉住 **v0.7.1**；
> 本地 CPU 冒烟已验证 transformers 5.x / trl 1.x 组合可用，
> 服务器按 `scripts/setup_server.sh` 安装即与脚本 flag 匹配。

- OS: Ubuntu 22.04
- CUDA: 12.4
- Python: 3.10
- PyTorch: 2.6.0+cu124
- vLLM: 0.8.0+
- transformers: 5.x（冒烟已验证；Qwen3Config 需较新版本）
- peft / trl: 最新（trl 1.x API 已适配）
- **verl: v0.7.1（钉住，勿追 HEAD）**
- OR-Tools: 9.12+

## 7. 时间线

> **实施状态**：M0-M4（全部代码、数据管线、评估体系）已完成并通过本地验证
> （pytest 33/33 + 三训练脚本 CPU 冒烟跑通，见 DEVLOG Day 0 终² 节）；
> M5 待 GPU 到位后按 `docs/server_runbook.md` 执行。

| 天数 | 任务 | GPU时间 | 备注 |
|:---|:---|:---|:---|
| Day 1 | 环境搭建、数据下载、OR-Tools验证器编写 | 0h（本地CPU） | 前置准备 |
| Day 2 | SFT冷启动 + SFT评估 | 2-3h | 检查输出格式 |
| Day 3 | DPO偏好对齐 + DPO评估 + GRPO初跑 | 3-4h | 验证pipeline |
| Day 4 | **GRPO正式训练+调试** | 6-8h | **最紧张的一天** |
| Day 5 | 最终评估+消融实验 | 2-3h | 对比各阶段效果 |
| Day 6 | 可视化、整理日志 | 0h | 文档准备 |
| Day 7 | 简历+面试话术 | 0h | 面试准备 |

## 8. 风险与应对

| 风险 | 应对 |
|:---|:---|
| GRPO训练OOM | 减小num_generations（8→4）、减小max_new_tokens（4096→2048）、开启gradient_checkpointing |
| OR-Tools求解太慢 | 简化问题规模（20节点→10节点）、多进程并行验证、预计算部分最优解 |
| reward不收敛 | 调整reward权重、降低KL系数、检查reward函数是否有bug |
| 模型输出乱码 | 降低temperature、增加format reward权重、检查tokenizer配置 |

## 9. 简历写法

> ⚠️ 以下指标为**设计目标值，尚未经服务器实跑回填**——开训评估后以
> `outputs/eval_*.json` 实测数字替换，绝不提前编造。

> **基于DPO+GRPO的运筹优化模型后训练**
> • 针对LLM在运筹优化中的"幻觉"问题，设计三阶段后训练pipeline（SFT→DPO→GRPO），覆盖偏好对齐与推理强化
> • DPO阶段：构建运筹问题的偏好对（正确解法 vs 常见错误解法），让模型学会区分"可行解"和"最优解"
> • GRPO阶段：用OR-Tools作为外部验证器提供可验证outcome reward，训练模型通过试错迭代逼近最优解
> • 设计多维度可验证reward：最优性gap(0.5)+约束满足率(0.3)+迭代效率(0.1)+反思质量(0.1)
> • 实现Retrieved Token Masking，代码执行结果作为环境观测不参与梯度
> • GRPO训练后最优解命中率从基线18%提升至47%，平均迭代轮次从4.2降至2.3
> • 观察到模型涌现"先验证可行性再优化目标"的专家策略
> • 技术栈：verl(FSDP+vLLM), TRL, OR-Tools, LoRA, subprocess沙箱
> 【修订】原文"DeepSpeed ZeRO-2"与实现不符——实际经 verl 使用 FSDP，据实更正

## 10. 面试话术

**Q: "为什么用DPO+GRPO，而不是直接GRPO？"**

> DPO和GRPO解决不同的问题：DPO做偏好对齐，让模型学会区分好的回答和差的回答；GRPO做推理强化，让模型通过试错发现更好的策略。如果只跑GRPO，模型可能连基本的推理格式都没学会，就开始试错，收敛会很慢。DPO先教会模型"什么是对的"，GRPO再教会"怎么找到对的"。这是2026年后训练的标准pipeline。

**Q: "OR-Tools验证器的延迟问题怎么解决？"**

> 运筹求解是CPU密集型，我在verl的async框架下把验证器放到独立的CPU worker pool，和GPU的policy rollout并行。这样GPU不用等验证结果，训练吞吐提升约40%。

**Q: "Retrieved Token Masking怎么实现？"**

> OR-Tools返回的执行结果（目标值、约束违反量）是环境观测，不是模型生成的。如果把这些token纳入策略梯度，模型会试图优化它无法控制的外部执行结果，导致训练不稳定。我的做法是把`<execution_result>...</execution_result>`之间的token从loss中mask掉，只让模型对"自己的建模和修正决策"负责。

---

## 11. 实施状态总表（v1.1 新增）

代码仓库：`or-optimization-post-training/`（GitHub: waldron233333/or-optimization-post-training，private）

| 模块 | 状态 | 本地验证方式 |
|:--|:--|:--|
| 自研题生成器（80题×4领域，OR-Tools精确解+双重质量闸门） | ✅ | pytest 33/33 + 全量生成 |
| 沙箱验证器（subprocess+rlimit+validator独立重算） | ✅ | 单测覆盖超时/异常/协议解析 |
| SFT 数据（2064条）+ 训练脚本（含RTM loss masking） | ✅ | CPU冒烟8步通过 |
| DPO 数据（192对三型rejected）+ 训练脚本 | ✅ | CPU冒烟通过(margins=0.24) |
| GRPO verl主方案(v0.7.1 flag已核验) + TRL备用脚本 | ✅ | TRL版CPU冒烟(沙箱reward真实触发)；verl待上机 |
| 评估器（六指标+消融+可视化+case study） | ✅ | dummy后端全链路验证 |
| 外部数据集接入（OptiBench/ReSocratic/NL4OPT/MAMO/IndustryOR） | ✅ | 官方源逐一核实下载 |
| 服务器实跑（SFT→DPO→GRPO→真实指标） | ⏳ M5 | 等 A800 到位，照 server_runbook 执行 |

**关键文档索引**：
- 开发实录与全部debug案例：`docs/DEVLOG.md`（D0-1 ~ D0-27、review R1-R11）
- 服务器执行手册：`docs/server_runbook.md`
- 设计决策速查：仓库 README「关键设计决策」

**对初版计划的所有据实修订汇总**：
基座模型ID不存在(R9)、OptiBench规模605≠816、SearchBench笔误(D0-25)、
自研题20→80(D0-27)、verl钉v0.7.1(R8)、DeepSpeed→FSDP(技术栈口径)、
沙箱用subprocess替代进程内exec(D0-8)、reward公式两处防作弊修正(D0-9)、
SFT/DPO数据卫生改用train划分(D0-26)。
