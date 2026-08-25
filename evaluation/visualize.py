# -*- coding: utf-8 -*-
"""
visualize.py —— §5.3 全部图表 + Case Study 导出
================================================

输入：outputs/eval_{stage}.json（evaluate.py 的产物，stage 顺序可配）
输出：figures/*.png + docs/case_study.md

四类图（对应计划文档 §5.3）：
    1) 各阶段六指标对比条形图   —— 消融实验的直观呈现
    2) gap 分布对比直方图       —— 看「逼近最优」的能力迁移
    3) 迭代轮次分布             —— 训练前后行为变化
    4) GRPO reward 曲线         —— 从 trainer_state.json 提取(TRL产物)；
                                   verl 的曲线在 wandb/tensorboard，脚本会提示路径

设计原则：任何一张图缺数据就跳过并说明原因，**绝不用假数据补图**
—— 简历项目最怕的就是图和数字对不上。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import pipeline_config as cfg              # noqa: E402

STAGE_ORDER = ["baseline", "sft", "dpo", "grpo"]


def setup_cjk_font() -> None:
    """让 matplotlib 能画中文：按平台候选字体列表取第一个可用的。
    不设置的话图里所有中文都是方框（DejaVu Sans 无 CJK 字形）——
    服务器上若全部候选都缺失，apt install fonts-noto-cjk 一条命令解决。"""
    import matplotlib.font_manager as fm

    candidates = [
        "PingFang SC", "Hiragino Sans GB", "Arial Unicode MS",   # macOS
        "Noto Sans CJK SC", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei",  # Linux
        "Microsoft YaHei",                                        # Windows
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            import matplotlib
            matplotlib.rcParams["font.family"] = [name]
            matplotlib.rcParams["axes.unicode_minus"] = False    # 负号跟着字体走
            return
    print("  ⚠️ 未找到中文字体，图中中文将显示为方框"
          "（Linux 服务器: apt install fonts-noto-cjk）")


def load_eval(tag: str):
    path = cfg.OUTPUT_DIR / f"eval_{tag}.json"
    if not path.exists():
        print(f"  ⏭️ 缺 {path}，跳过该阶段")
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_stage_comparison(evals: dict[str, dict]) -> None:
    import matplotlib.pyplot as plt

    stages = [t for t in STAGE_ORDER if t in evals]
    metrics = [
        ("最优解命中率", "hit_rate"), ("约束满足率", "constraint_rate"),
        ("格式合规率", "format_rate"),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
    for ax, (label, key) in zip(axes, metrics):
        vals = [evals[t]["summary"][key] for t in stages]
        ax.bar(stages, vals, color=["#9aa5b1", "#6b7cff", "#3b4fd8", "#1a2bb8"][:len(stages)])
        ax.set_title(label)
        ax.set_ylim(0, 1)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.0%}", ha="center")
    fig.suptitle("消融实验：各阶段指标对比（SFT → DPO → GRPO）")
    fig.tight_layout()
    out = cfg.FIGURE_DIR / "ablation_metrics.png"
    fig.savefig(out, dpi=150)
    print(f"  ✅ {out}")


def plot_gap_and_rounds(evals: dict[str, dict]) -> None:
    import matplotlib.pyplot as plt

    stages = [t for t in STAGE_ORDER if t in evals]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    for t in stages:                                        # gap 分布（对数刻度更易读）
        gaps = [max(r["gap"], 1e-4) for r in evals[t]["records"]]
        ax1.hist(gaps, bins=20, alpha=0.55, label=t)
    ax1.set_xscale("log")
    ax1.axvline(0.01, color="red", ls="--", lw=1, label="gap=1% 最优线")
    ax1.set_xlabel("gap (log)")
    ax1.set_title("目标值与最优的差距分布")
    ax1.legend()

    for t in stages:                                        # 轮次分布
        rounds = [r["rounds"] for r in evals[t]["records"]]
        bins = range(1, max(rounds + [2]))
        ax2.hist(rounds, bins=bins, alpha=0.55, label=t)
    ax2.set_xlabel("迭代轮次")
    ax2.set_title("迭代轮次分布")
    ax2.legend()

    fig.tight_layout()
    out = cfg.FIGURE_DIR / "gap_rounds_dist.png"
    fig.savefig(out, dpi=150)
    print(f"  ✅ {out}")


def plot_reward_curve() -> None:
    """从 TRL 产出的 trainer_state.json 提取 reward 序列。
    verl 主方案的曲线看 outputs/grpo_model/tensorboard 或 wandb（此处只做提示）。"""
    import matplotlib.pyplot as plt

    candidates = sorted(cfg.OUTPUT_DIR.glob("**/trainer_state.json"))
    if not candidates:
        print("  ⏭️ 未找到 trainer_state.json（verl 主方案请看 tensorboard/wandb 曲线）")
        return
    state = json.loads(candidates[-1].read_text())
    steps, rewards = [], []
    for h in state.get("log_history", []):
        if "reward" in h:
            steps.append(h.get("step", len(steps)))
            rewards.append(h["reward"])
    if not rewards:
        print("  ⏭️ trainer_state.json 中无 reward 字段")
        return

    plt.figure(figsize=(8, 4))
    plt.plot(steps, rewards, marker="o", ms=3)
    plt.xlabel("训练步数")
    plt.ylabel("平均 reward")
    plt.title("GRPO 训练 reward 曲线")
    plt.grid(alpha=0.3)
    out = cfg.FIGURE_DIR / "grpo_reward_curve.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print(f"  ✅ {out}")


def export_case_study(evals: dict[str, dict], n_cases: int = 3) -> None:
    """挑「有故事性」的 case：优先取训练后阶段（grpo>dpo>sft>其他），
    在其中各找一个 optimal 与 invalid 样本，展示完整判定过程 —— 面试素材的核心来源。"""
    priority = [t for t in ("grpo", "dpo", "sft", "baseline") if t in evals]
    main_tag = priority[0] if priority else next(iter(evals), None)
    if not main_tag:
        print("  ⏭️ 无可用评估结果，跳过 case study")
        return
    records = {r["problem_id"]: r for r in evals[main_tag]["records"]}
    samples = evals[main_tag].get("case_samples", [])

    lines = [f"# Case Study（阶段: {main_tag}）\n"]
    picked = []
    by_status: dict[str, str] = {}
    for s in samples:
        st = records.get(s["problem_id"], {}).get("status", "?")
        by_status.setdefault(st, s["problem_id"])
    for status in ("optimal", "feasible", "invalid"):
        if status in by_status:
            picked.append((by_status[status], status))
    picked = picked[:n_cases]

    rec_meta = {r["problem_id"]: r for r in evals[main_tag]["records"]}
    comp_by_pid = {s["problem_id"]: s["completion"] for s in samples}
    for pid, status in picked:
        r = rec_meta.get(pid, {})
        lines.append(f"## {pid} — 判定: {status}")
        lines.append(f"- gap: {r.get('gap')} | 轮次: {r.get('rounds')} | "
                     f"违规: {r.get('violations')}\n")
        lines.append("```text")
        lines.append(comp_by_pid.get(pid, "(样本未留存)"))
        lines.append("```\n")

    out = cfg.REPO_ROOT / "docs" / "case_study.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  ✅ {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="*", default=STAGE_ORDER)
    args = ap.parse_args()

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("❌ 需要 matplotlib（本地开发环境 requirements 已含）")
        sys.exit(1)

    evals = {}
    for tag in args.stages:
        ev = load_eval(tag)
        if ev:
            evals[tag] = ev
            s = ev["summary"]
            print(f"  📊 [{tag}] hit={s['hit_rate']:.0%} constraint={s['constraint_rate']:.0%}")

    if not evals:
        print("没有任何评估结果可画。先跑 evaluation/evaluate.py --tag dummy_smoke --backend dummy")
        return

    setup_cjk_font()
    plot_stage_comparison(evals)
    plot_gap_and_rounds(evals)
    plot_reward_curve()
    export_case_study(evals)


if __name__ == "__main__":
    main()
