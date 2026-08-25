# -*- coding: utf-8 -*-
"""
pipeline_config.py —— 全项目唯一的配置源（Single Source of Truth）
==================================================================

为什么不用 yaml/json 做配置，而是用 Python 模块？
    1) 训练脚本、数据脚本、评估脚本都要读同一份超参，Python import 天然带类型检查；
    2) 注释可以和参数写在一起（学习材料的核心诉求）；
    3) verl 侧需要的是 hydra yaml，我们在 grpo 配置生成时从这里导出，
       保证「改一处、全 pipeline 生效」。

所有数值均可在不改动代码的情况下覆盖：命令行 argparse 的默认值全部引用本模块。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# 路径约定：一切相对仓库根目录，避免 "在哪个目录下运行" 引发的经典事故
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                 # 原始数据集（gitignore）
PROCESSED_DIR = DATA_DIR / "processed"     # 处理后的 jsonl（入库）
OUTPUT_DIR = REPO_ROOT / "outputs"
LOG_DIR = REPO_ROOT / "logs"
FIGURE_DIR = REPO_ROOT / "figures"

# 服务器上的模型缓存目录（A800 那台机器的数据盘）。
# 本地开发时不会用到这个路径，只有 scripts/download_models.sh 会写它。
SERVER_MODEL_DIR = "/mnt/agents/models/Qwen3-4B-Instruct-2507"


@dataclass
class DataConfig:
    """数据层配置。对应计划文档 §2.1 的四类数据来源。"""

    # ---- 自研运筹题（结合论文方向的领域验证集）----
    # 4 个领域 × 每 domain 题数；难度按 easy:medium:hard ≈ 1:2:2 循环分布。
    # 计划文档 §2.1 原定 20 题(每域5)；D0-27 扩到 80(每域20)：生成成本近零，
    # 却同时加厚 SFT/DPO/GRPO 三个阶段的底料，并把 test 划分扩到 16 题
    # （4 题算命中率一格就是25%，统计太抖）。
    self_built_per_domain: int = 20
    self_built_seed: int = 42          # 固定种子：保证每次生成的题目一致（可复现！）

    # ---- OptiBench（LP/MILP，官方实测 605 题，非文档写的 816；来源见 D0-23）----
    # ⚠️ 实查发现它只带「最终答案」不带推理过程，直接混入 SFT 会教坏输出格式
    # （与我们的三轮迭代格式冲突），默认不进 SFT，只做 held-out 评测池。
    # 计划文档写的是"训练+测试"，这是对文档的一处有依据的偏离（DEVLOG D0-24）。
    optibench_into_sft: bool = False
    optibench_test_max: int = 200      # 按 type 分层留出的 held-out 题数

    # ---- ReSocratic-29k（SFT 冷启动的逐步推理轨迹）----
    # 💡 D0-4 决策：7 天时间线下先用小子集跑通，进度允许再放大。
    sft_resocratic_sample: int = 2000
    sft_self_built_include: bool = True    # 自研题一定进 SFT（领域验证核心）

    # （SearchBench 配置已删：D0-25 确认其为计划文档笔误，非 OR 数据集；
    #   "防背答案"职责由 optibench_holdout + 外部评测池承担）

    train_ratio: float = 0.8           # 自研题 train/test 划分（按 domain 分层）
    split_seed: int = 42


@dataclass
class ModelConfig:
    """基座与 LoRA 配置。数值对应计划文档 §3.2 训练配置表。"""

    model_name_or_path: str = SERVER_MODEL_DIR   # 服务器本地路径（离线可跑）
    # 🔴 review-R9：计划文档写的 "Qwen/Qwen3-4B-Instruct" 在 HF 上不存在！
    # 真实存在的是 Qwen3-4B(混合思考) 和 Qwen3-4B-Instruct-2507(instruct 版)。
    # 我们用后者：非思考模式的 instruct 模型，正配 SFT/GRPO 的快速迭代格式。
    hf_fallback: str = "Qwen/Qwen3-4B-Instruct-2507"  # HF 在线名

    # LoRA 三件套：r=64/alpha=128 是常见配比(alpha=2r)；只挂 attention 层是
    # 「显存紧张时的保守选择」，MLP 层效果可能更好但显存 +30% 左右。
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")

    max_length_sft: int = 4096
    max_length_grpo_prompt: int = 2048
    max_length_grpo_completion: int = 4096


@dataclass
class SFTConfig:
    """SFT 超参（§3.2 表 SFT 列）。"""
    output_dir: Path = OUTPUT_DIR / "sft_model"
    num_epochs: int = 3
    per_device_batch_size: int = 4
    grad_accum: int = 4                # 有效 batch = 4*4 = 16
    learning_rate: float = 2e-4        # LoRA 可以用比全参大一个量级的 lr
    lr_scheduler: str = "cosine"
    warmup_steps: int = 100
    logging_steps: int = 10
    save_steps: int = 100
    bf16: bool = True                  # A800 支持 bf16，比 fp16 数值更稳


@dataclass
class DPOConfig:
    """DPO 超参（§3.2 表 DPO 列）。"""
    output_dir: Path = OUTPUT_DIR / "dpo_model"
    num_epochs: int = 2
    per_device_batch_size: int = 2
    grad_accum: int = 4                # 有效 batch = 8
    learning_rate: float = 5e-5
    beta: float = 0.1                  # KL 散度系数：越大越保守(越贴 reference)
    max_length: int = 4096
    max_prompt_length: int = 2048
    num_pairs: int = 200               # Day 2 时间线：先建 200 对偏好对


@dataclass
class GRPOConfig:
    """GRPO 超参（§3.2 表 GRPO 列 + §4.4）。"""
    output_dir: Path = OUTPUT_DIR / "grpo_model"
    total_steps: int = 200             # 文档说 100-200 步；OOM 时降 num_generations
    per_device_batch_size: int = 1
    grad_accum: int = 8                # 有效 batch = 8 prompts/步
    learning_rate: float = 1e-5
    kl_coef: float = 0.01
    num_generations: int = 8           # 每个 prompt 采 8 个回答做组内对比(GRPO 核心)
    temperature: float = 0.7
    top_p: float = 0.85
    # OOM 应急预案(§8)：num_generations 8→4，completion 4096→2048
    fallback_num_generations: int = 4
    fallback_completion_len: int = 2048


@dataclass
class RewardConfig:
    """
    四维奖励权重（§4.4 reward 函数）。
    ⚠️ 权重设计是 GRPO 成败关键：gap 权重最大因为「逼近最优」是主目标，
    约束满足是硬门槛但二值化后方差小，所以 0.3。
    训练中若发现 reward 不收敛（§8 风险表），第一件事就是回来调这里。
    """
    w_gap: float = 0.5
    w_constraints: float = 0.3
    w_efficiency: float = 0.1
    w_reflection: float = 0.1
    error_penalty: float = -1.0        # 代码跑不起来直接 -1，快速淘汰坏样本
    gap_target: float = 0.01           # gap<1% 视为命中最优（§5.1 指标口径）
    gap_scale: float = 0.10            # gap=10% 时 gap 分恰好为 0


@dataclass
class SandboxConfig:
    """沙箱执行限制（verifier/sandbox.py）。

    为什么这么严？GRPO 一步要执行 num_generations × batch 次模型代码，
    一个死循环/内存爆炸就能卡死整个训练循环 —— 这是 §8 风险表里
    「OR-Tools求解太慢」的前置防线。
    """
    timeout_seconds: float = 60.0      # 墙钟上限，须 ≥ 参考求解器的 60s 时限，
                                       # 否则评估 dummy 路径会把合法慢解误杀
                                       # （实测 vrp_hard_003 求解需 ~30s，D0-21）
    mem_limit_mb: int = 1024           # RLIMIT_AS 1GB（macOS 上不生效仅告警，Linux 正常）
    cpu_seconds: int = 65              # RLIMIT_CPU 略宽于墙钟，双保险杀失控循环
                                       # ⚠️ 训练吞吐权衡：GRPO 里一次采样最多拖 60s，
                                       # 若实跑发现 reward 阶段成为瓶颈，优先调小这里
    max_output_bytes: int = 64 * 1024  # stdout/stderr 截断，防止刷爆日志
    solver_time_limit_s: float = 10.0  # 注入给模型代码的建议求解时限


DEFAULT_DATA = DataConfig()
DEFAULT_MODEL = ModelConfig()
DEFAULT_SFT = SFTConfig()
DEFAULT_DPO = DPOConfig()
DEFAULT_GRPO = GRPOConfig()
DEFAULT_REWARD = RewardConfig()
DEFAULT_SANDBOX = SandboxConfig()


def ensure_dirs() -> None:
    """启动时调用：把所有输出目录建好（幂等）。"""
    for d in (RAW_DIR, PROCESSED_DIR, OUTPUT_DIR, LOG_DIR, FIGURE_DIR):
        d.mkdir(parents=True, exist_ok=True)
