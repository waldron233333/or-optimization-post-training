# DEVLOG —— 开发全过程实录

> 这份文档是**边写边记**的开发日志，不是事后总结。目标：让没参与的人（包括未来的自己、面试官）
> 能看清每一步是**怎么想的、踩了什么坑、怎么定位、怎么修的**。
>
> 记录约定：
> - `[日期]` 开头；`✅ 成功 / ❌ 报错 / 🔧 修复 / 💡 决策 / ⚠️ 风险` 打标
> - 命令和报错**原样保留**，不做美化
> - 每个模块完成后 commit，commit hash 记录在案

---

## 2026-08-25 · Day 0：对齐与立项

### 💡 D0-1 项目范围锁定

两个项目双轨并行（见 `../projects_summary.md`），本次先完成项目一全部代码，
做到「服务器到位即可开训」。项目二仓库已建好占位，代码后置。

### 💡 D0-2 GitHub 仓库创建

原以为仓库已建好，实际检查 `gh repo list waldron233333` 发现没有 → 当场创建：

```bash
gh repo create waldron233333/or-optimization-post-training --private --description "..."
gh repo create waldron233333/agentic-rl-central-dispatcher --private --description "..."
# 输出:
# https://github.com/waldron233333/or-optimization-post-training
# https://github.com/waldron233333/agentic-rl-central-dispatcher
```

⚠️ 注意到本地 `or-optimization-post-training/` 目录嵌在一个更大的泊位调度 git 仓库里，
直接在里面 `git init` 形成嵌套仓库——git 允许这样做（外层把它当普通目录），
但要小心外层仓库将来 `git add .` 时会把它当成 gitlink 嵌入。这里选择嵌套独立仓库，
因为两个项目的提交历史需要完全独立。

### 💡 D0-3 训练框架：verl 为主，TRL 保底

计划文档 §4.1 写「主框架 verl，备选 TRL」，而 projects_summary.md 写 TRL。
最终拍板 **verl 为主**：

- 理由① verl 的多轮 rollout（agent loop）能力是真·agentic RL 的地基，
  「Retrieved Token Masking / 执行结果进上下文」这条简历叙事只有 verl 能落地成真实现；
- 理由② FSDP + vLLM colocate 在单卡 A800 上显存利用更优；
- 风险对策：verl 依赖重（ray/vllm/fsdp/torch 版本耦合），新服务器上翻车概率不低
  → 同时交付一份 TRL 版 GRPO 脚本作为 plan B（切换成本 ≈ 改一个启动命令）。

### 💡 D0-4 SFT 数据规模：可配置，默认小子集

ReSocratic 全量 29k 与 7 天时间线矛盾。决策：`configs/pipeline_config.py` 里做成参数
`SFT_RESOCRATIC_SAMPLE = 2000`（默认），跑通后按 GPU 进度决定放大或缩小。
**这个数会直接影响 Day 2 的训练时长，服务器实跑后回填真实依据。**

### 💡 D0-5 本地开发环境策略

本地是 Mac（Apple Silicon，无 NVIDIA GPU）：
- torch/trl/verl/vllm **不在本地装**（体积大且无 GPU 意义）；
- 本地装 CPU 可验证的部分：`numpy / ortools / pytest / pandas / matplotlib`；
- 训练脚本用「微型随机权重模型」做结构冒烟测试（验证接线正确，不求效果），
  这个技巧本身值得记录：`AutoModelForCausalLM.from_config(小尺寸config)`
  可以在无权重的情况下把 dataloader→forward→loss 的整条链路跑通。

### ⚠️ D0-6 环境事实记录

```
$ python3 --version        # Python 3.12.10 (本机)
$ which python3.10         # 不存在 —— 服务器要求 3.10，本地用 3.12 开发需注意语法兼容
                           # （只用两边都支持的特性；f-string/dataclass 都没问题）
```

---
