# Server Runbook —— A800 服务器开训手册

> 目标：服务器到位后，**照着本页从上到下敲命令**就能开训。
> 每步都标注了「预期输出」和「报错了看哪」。
> 所有真实排错过程记回 `DEVLOG.md`（保持边跑边记的习惯）。

---

## 0. 开机自检（5 分钟）

```bash
nvidia-smi                # 预期: A800 80GB, 驱动 550+, CUDA 12.4
df -h /mnt                # 预期: 数据盘 ≥100GB 可用
free -g                   # 预期: 内存 ≥120GB
python3 --version         # 预期: 3.10.x
```

不满足时的处理：
- CUDA 版本 ≠12.4 → 记录实际版本，改 `scripts/setup_server.sh` 里 torch 的 cuXXX 索引
- python3 ≠3.10 → `conda create -n orpt python=3.10 -y && conda activate orpt`

## 1. 拉代码 + 环境（30-60 分钟）

```bash
git clone https://github.com/waldron233333/or-optimization-post-training.git
cd or-optimization-post-training
bash scripts/setup_server.sh          # 全程 tee 输出，失败从报错处重试该步
```

验证三连（setup 脚本结尾会打印）：

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.__version__)"   # True 2.6.0+cu124
python -c "import verl; print(verl.__file__)"                                   # 无异常即通过
python -c "from ortools.linear_solver import pywraplp; s=pywraplp.Solver.CreateSolver('SCIP'); print(s)"  # 非 None
```

⚠️ SCIP 为 None 的兜底：参考求解器会自动退回 CBC；若 CBC 也为 None 说明 ortools 安装异常，`pip install --force-reinstall ortools`。

## 2. 模型 + 数据（1 小时）

```bash
MODEL_DIR=/mnt/agents/models/Qwen3-4B-Instruct bash scripts/download_models.sh
# 预期: tokenizer 校验脚本打印 token 数且无报错

python scripts/download_datasets.py --all
# 官方源已核实: GitHub yangzhch6/ReSocratic（论文 arXiv:2407.09887）
#   - OptiBench.json 605题（普通文件，秒下）
#   - resocratic-29k.json ~138MB（LFS，走 media 直链，支持断点续传 -C -）
# ⚠️ SearchBench 未定位到官方源（HF 上同名数据集均非 OR 领域），
#    未见题评测由 optibench_holdout(200题) + 自研 test 承担 —— 详见 DEVLOG D0-23/24

python data/generate_self_built.py           # 本地已验证过，服务器上是复跑确认
pytest tests/ -q                             # 预期: 全绿
python data/prepare_sft_data.py              # 并入 ReSocratic 抽样(默认2000条)
python data/build_dpo_pairs.py
python training/prepare_grpo_parquet.py
```

## 3. SFT（2-3h）

```bash
# 正式训练前 10 秒保险丝：微型随机模型走一遍链路
python training/sft_train.py --smoke-test    # 预期: 8条样本、1 epoch、loss 有数值

nohup python training/sft_train.py > logs/sft_run.log 2>&1 &
tail -f logs/sft_run.log                     # 观察 loss 从 ~2+ 缓慢下降
tensorboard --logdir outputs/sft_model       # 另一终端看曲线
```

完成后先合并 adapter 再评估（vLLM 不认裸 PEFT 目录，review-R7）：

```bash
python training/merge_lora.py --adapter outputs/sft_model/final   # → outputs/merged_sft_model
python evaluation/evaluate.py --model outputs/merged_sft_model --backend vllm --tag sft --limit 40
```

**检查点（Day 2）**: 格式合规率 >85% 才进 DPO；不达标 → 加大 SFT 数据量或 epoch。

## 4. DPO（1-2h）

```bash
python training/dpo_train.py --sft-model outputs/sft_model/final
```
日志里关注 `rewards/chosen` 与 `rewards/rejected` 的 margin 是否逐渐拉开。

## 4.5 合并 DPO（进 GRPO 前置）

```bash
python training/merge_lora.py --adapter outputs/dpo_model/final   # → outputs/merged_dpo_model
```

## 5. GRPO（6-8h，最紧张的阶段）

```bash
# 先 10 步试跑：把 trainer.total_steps 相关参数临时调小
bash scripts/train_grpo_verl.sh outputs/merged_dpo_model
tail -f logs/grpo_verl_*.log                 # 关注 reward 均值与 KL
```

⚠️ verl 版本漂移提示：脚本里的 CLI 覆盖项以写稿时的 verl 为准。若启动报
"unknown config key"，先跑 `python -m verl.trainer.main_ppo --help | grep <关键词>`
或查 third_party/verl/examples/ppo_trainer.yaml 核对 flag 新名字（如
ppo_micro_batch_size → ppo_micro_batch_size_per_device），改完再跑。

| 症状 | 处置（§8 风险表落地版） |
|:---|:---|
| OOM | `rollout.n` 8→4、`data.max_response_length` 4096→2048、`gpu_memory_utilization` 0.5→0.4 |
| reward 全在 -1 | reward 函数没收到 ground_truth → 检查 parquet 的 `reward_model` 列 |
| reward 不动 | 组内无区分度 → 提高 temperature 到 0.9 重试 |
| NaN loss | KL 系数过大 → `kl_loss_coef` 0.01→0.001 |
| verl 起不来（依赖地狱）| 切 TRL 备份：`python training/grpo_train_trl.py --base-model outputs/merged_dpo_model` |

## 6. 终评 + 图表（Day 5）

```bash
BACKEND=vllm bash scripts/run_ablation.sh    # 四阶段消融 + 全部图
cat docs/case_study.md                       # 挑面试素材
```

## 7. 收尾纪律

- 每个阶段结束：把关键数字 + 遇到的问题**当场**写进 DEVLOG.md 并 commit/push
- checkpoint 只留最近 2 个（磁盘预算），最终 adapter 备份到 `/mnt/agents/output/project1_or/`
