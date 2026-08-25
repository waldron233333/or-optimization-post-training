# or-optimization-post-training

基于 **DPO + GRPO** 的运筹优化模型后训练（项目一）。

让 Qwen3-4B-Instruct 学会「建模 → 求解 → 验证 → 诊断 → 修正」的迭代能力，
用 **OR-Tools 作为外部可验证奖励（verifiable reward）** 驱动 GRPO 强化学习。

> 对应计划文档：`../project1_or_optimization_post_training.md`
> 开发全过程实录（设计决策 / 报错 / 调试）：[`docs/DEVLOG.md`](docs/DEVLOG.md)
> 服务器执行手册（开训照着敲）：[`docs/server_runbook.md`](docs/server_runbook.md)

---

## 1. Pipeline 总览

```
┌─────────────── 数据层 ───────────────┐
│ 自研20题(VRP/EOQ/选址/网络设计)        │
│ OptiBench LP子集 / ReSocratic / SearchBench │
└──────────────┬───────────────────────┘
               ▼
     ┌── SFT 冷启动 ──┐   轨迹数据(含 execution_result 的 loss masking)
     ▼                            ▼
┌── DPO 偏好对齐 ──┐      ┌── GRPO 强化 ──────────────┐
│ chosen vs rejected│      │ 四维reward:                │
│ (3类rejected)    │      │ gap .5 + 约束 .3           │
└──────────────────┘      │ + 效率 .1 + 反思 .1        │
                          │ 验证器: subprocess沙箱      │
                          │ 执行模型代码 → OR-Tools独立重算│
                          └───────────────────────────┘
               ▼
     评估: 命中率/约束满足率/迭代轮次/格式合规率 + 消融(SFT/+DPO/+GRPO)
```

## 2. 目录结构

```
├── configs/            集中配置（数据规模、LoRA超参、reward权重，全部可调）
├── data/               数据层：schemas + 自研题生成器 + 外部数据集下载解析
├── verifier/           沙箱执行 + OR-Tools 独立校验（GRPO reward 的地基）
├── reward/             GRPO 奖励函数（四维加权）
├── training/           sft_train.py / dpo_train.py / grpo_train.py(verl主+TRL备)
├── evaluation/         六指标评估器 + 消融实验 + 可视化
├── tests/              pytest 单测（本地 CPU 即可跑）
├── scripts/            服务器一键脚本（环境/模型下载/全流程）
├── docs/               DEVLOG 开发实录 / server_runbook / 架构决策
├── data/raw/           原始数据集（gitignore，不入库）
├── outputs/            模型 checkpoint（gitignore）
└── logs/               运行日志（*.log 不入库，关键摘录进 DEVLOG）
```

## 3. 快速开始

### 本地开发机（Mac / 无GPU，跑通所有 CPU 部分）

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # 仅 numpy/ortools/pytest 等轻量依赖
pytest tests/ -v                         # 全部单测
python data/generate_self_built.py       # 生成自研20题并求解出 optimal_value
```

### 训练服务器（A800 80G，Ubuntu 22.04 + CUDA 12.4）

```bash
bash scripts/setup_server.sh             # torch 2.6 + verl + vllm + trl 一键装
bash scripts/download_models.sh          # modelscope 拉 Qwen3-4B-Instruct
bash scripts/run_pipeline.sh             # SFT -> DPO -> GRPO -> eval 全流程
```

分步执行与预期输出、常见报错对照见 [`docs/server_runbook.md`](docs/server_runbook.md)。

## 4. 关键设计决策（详见 DEVLOG）

| 决策 | 选择 | 一句话理由 |
|:---|:---|:---|
| GRPO 框架 | verl 为主，TRL 备份 | 多轮 agentic rollout 能力 + FSDP/vLLM 混合引擎；TRL 版保底 |
| 沙箱方案 | subprocess + rlimit，而非进程内 exec | 计划文档里的裸 `exec` 会把死循环/OOM 直接打进训练进程 |
| 防作弊 | validator_code 独立重算，不信任模型自报告 | 模型可以谎报 objective，但重算骗不了 |
| SFT 规模 | 默认小子集(~2k)，configs 可调 | 7天时间线约束；先看进度再放大 |

## 5. 里程碑（对齐计划文档 §7 时间线）

- [x] M0: 骨架 + schemas
- [x] M1: 数据层（自研生成器 + 外部数据集接入）—— 20 题生成，pytest 33/33
- [x] M2: 验证器（沙箱 + 独立校验 + 防作弊交叉核对）
- [x] M3: SFT / DPO / GRPO 训练脚本（verl 主 + TRL 备；GPU 冒烟待服务器）
- [x] M4: 评估 + 消融 + 可视化（dummy 后端本地验证链路全通）
- [ ] M5: 服务器实跑（等 GPU 到位，照 `docs/server_runbook.md` 执行）
