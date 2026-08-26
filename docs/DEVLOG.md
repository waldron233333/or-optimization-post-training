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

## 2026-08-25 · Day 0（续）：全量代码实现中的设计决策

> 本节按模块顺序记录「为什么这么写」。代码里的注释讲**这一行为什么**，
> 这里讲**这个模块的取舍过程**。

### 💡 D0-7 数据层：ground truth 的可信度设计

自研 20 题不是手写题面+手填答案，而是「参数化实例生成 → OR-Tools 精确求解 →
validator 自检通过才入库」的三段式流水线：

- **求解器选型**：VRP 用 SCIP 三下标 MTZ 公式而不是 OR-Tools RoutingModel，
  因为 RoutingModel 是启发式搜索、不给最优性证明 —— ground truth 要的是
  certified optimum。EOQ 干脆不用 MIP：带容量约束的多品种 EOQ 有拉格朗日闭式解，
  对乘子 λ 二分到机器精度，比任何离散化 MIP 都准。
- **难度=规模**：easy/medium/hard 只放大实例尺寸（4→10 客户等），不改变建模套路。
  刻意压小规模换「秒级出可证明最优」—— 题目大而解不准是自欺欺人。
- **防作弊层**（`data/validators.py`）：validator 只信原始决策变量
  （routes/order_quantities/assignments/flows），独立重算目标值再与模型自报值交叉核对。
  模型可以谎报分数，但重算骗不过去 —— 这是 reward hacking 的第一道闸。
  硬约束：validator 全部零第三方依赖（纯 stdlib），因为它们要在受限命名空间里 exec。
- **踩坑①**：最初只把 validator 函数体抽成字符串存进数据集，结果函数引用了
  模块级的 `_close`/`TOL`，在空命名空间里 NameError。修复 = 存「preamble+函数」
  的完整可 exec 片段（`build_validator_program`），并加了回归测试
  `test_validator_program_executes_standalone`。
- **可复现性**：每题独立子种子 `seed-domain-idx`，增删题目不影响已有题目的内容。

### 💡 D0-8 沙箱：与计划文档的一处刻意偏离

文档 §4.4 的验证器示例用进程内 `exec(code, {"__builtins__": {}})`。没有采用：

1. 空 builtins 挡不住 `import os`（而模型代码必须 import ortools）；
2. 死循环/OOM 会直接打死训练主进程 —— GRPO 一步要跑
   num_generations × batch 次模型代码，一次事故=一次训练崩溃。

改为 subprocess 双进程方案（`verifier/sandbox_worker.py` + `sandbox.py`）：
rlimit 三重限制（CPU 秒数/内存/文件大小）+ 墙钟超时 + **按进程组击杀**
（`start_new_session=True` 后 `killpg`，只 kill 子进程杀不死 ortools 的线程池）。
诚实定位写在代码注释里：这是「防训练事故」级沙箱，不是防黑客级；
真要上强度见 runbook 的 docker/gVisor 建议。

协议设计：结果优先读执行命名空间的 `result` 变量，回退扫描 stdout 里
最后一行含 `objective` 的 JSON —— 兼容模型的自由发挥。
worker 内 exec 用户代码时用 `redirect_stdout` 捕获输出（否则自己扫不到自己）。

### 💡 D0-9 奖励函数：两处对文档公式的修正（面试主动讲的点）

文档公式 `0.5·gap分 + 0.3·约束分 + 0.1·效率 + 0.1·反思` 有两个漏洞：

1. 「目标值很近但约束违反」的样本能拿满 gap 分 —— 这是在奖励碰巧算对数字的
   错误建模。修正：不可行 ⇒ gap 分清零。
2. 报错轨迹给 -1 与"没写代码"同罪，梯度信号太粗。修正分级：
   没代码 = -1.0；执行报错 = -0.5（有尝试行为，负得轻些）。

反思质量分是词面启发式，存在 Goodhart 风险（堆关键词刷分）——权重压到 0.1
+ 评估阶段保留人工抽检，缓解手段写进了代码注释。后续可升级 LLM-as-judge。

### 💡 D0-10 SFT 的 Retrieved Token Masking 实现

RTM 不是口号，落在 `training/sft_train.py::SFTDataset`：
completion 用 `return_offsets_mapping=True` 编码拿每个 token 的字符区间，
与 `<execution_result>...</execution_result>` 的字符 span 求交集，
交集 token 的 label 置 -100。prompt 整体也置 -100（只学回答不背题）。
首样本打印 mask 比例，训练日志可追溯。

### 💡 D0-11 SFT 轨迹合成的数据诚信边界

三轮迭代轨迹（犯错→修正→收敛）由确定性启发式真实计算产生：
R1 是故意漏掉关键约束类的构造解（真实跑出违规明细），
R2 是可行但次优的朴素解（真实算出 gap），R3 用参考精确解。
**没有任何数字是编造的**。已知限制：R1/R2 展示给模型的代码是示意版 stub
（数值结果由生成器内部同逻辑的真实实现产生），后续应把 stub 升级为
完全可独立运行的脚本 —— 记入下方「遗留事项」。

### 💡 D0-12 DPO 三型拒绝样本

A(一次性生成)/B(多轮仍次优)/C(目标函数错) 分别教三件事：
要验证、要逼近最优、目标本身不能错。C 型的灵魂：错误目标值不是随手改数字，
而是用**系统性错误公式真实重算**（VRP 用距离平方和 / EOQ 只算订货成本 /
FL 只算运输成本 / ND 只算固定成本）—— 都是人类建模者真会犯的错。
chosen 与 SFT 轨迹同源（复用 make_sample），保证两阶段分布一致。

### 💡 D0-13 GRPO：verl 主 + TRL 备的双轨交付

verl 版以 CLI 覆盖项形式写在 `scripts/train_grpo_verl.sh`（每个 flag 一行注释，
OOM 应急参数直接标在脚本尾部）。TRL 备份在 `training/grpo_train_trl.py`，
切换成本 = 一条命令。当前 rollout 采用单轮设定（模型一次输出完整迭代轨迹，
reward 执行最终代码）；真·执行反馈进上下文的多轮 agent-loop 作为 verl 进阶项
列入遗留事项 —— 单轮版已足够支撑全部四维 reward 与消融叙事。

### 💡 D0-14 外部数据集 ID 不硬编码

写下载脚本时开发机无法联网核实 OptiBench/ReSocratic/SearchBench 的准确
HF repo id。硬编码一个记错的 ID 会在服务器上浪费排错时间 —— 改为运行时
HF API 搜索（关键词+下载量排序挑最匹配），并支持 --repo-id 显式覆盖。
找到确认后应回填 SEARCH_TERMS 注释（见脚本头）。

### 💡 D0-15 评估器的 dummy 后端

评估链路（格式提取→沙箱执行→独立校验→六指标聚合）不依赖 GPU 就能完整验证：
dummy 后端用参考解包装成标准轨迹当假输出。这把「评估器对不对」和「模型好不好」
解耦 —— 服务器上指标异常时能立刻排除评估器自身的 bug。

---

### 🐛 D0-18 「求解器太慢」的误诊与真凶：genexp 自由变量死循环

**这是本项目目前最有教学价值的一个 debug 案例**，完整还原：

1) **现象**：`python data/generate_self_built.py` 跑了 10 分钟无输出，
   `ps` 看进程 98.7% CPU —— 第一反应：VRP 的三下标 MTZ 公式 LP 松弛弱 +
   车辆对称性，hard 实例(10客户×3车)把 SCIP 磨爆了。
2) **第一轮处置（基于错误假设）**：给 solve_vrp 加 60s 时限 + 写了
   `tests/probe_vrp_timing.py` 打算实测各规模耗时再定难度尺寸。
3) **疑点**：探针脚本连 n=4 的最小实例都 90 秒无输出 —— 规模假说崩塌，
   问题不在求解器。
4) **定位**：`faulthandler.dump_traceback_later(45, exit=True)` 拿到挂起时的
   Python 栈 —— 卡在 `solve_vrp` line 111 的路径反解 `<genexpr>`，根本没进
   SCIP 的 C 代码（否则栈会停在 `Solve()` 那行）。
5) **对照实验**：手抄建模代码内联重跑 + dump 最优弧 → 弧集合是合法回路
   （如 `[(0,2),(1,0),(2,3),(3,1)]`），建模无误；但用真函数跑同一实例必挂
   ⇒ 差异锁定在反解代码本身。
6) **根因**：
   ```python
   cur = next(j for (i, jj, kk) in x if i == cur and kk == k and ...)
   #         ^ yield 的 j 从未在 genexp 内绑定！
   ```
   生成器表达式有自己的作用域，`(i, jj, kk)` 是它的绑定名，而 yield 的
   `j` 是自由变量 → 解析到外层函数残留的局部变量（line 92 循环结束后
   `j == n_cust`）。于是无论最优弧指向哪，`cur` 永远被赋同一个值 → 死循环。
   上一行的 start 查找恰好写成 `(i, j, kk)` 所以侥幸正确 —— 这种
   「一行对一行错」的同型代码是最阴险的 bug 形态。
7) **修复**：统一改名为 `(ii, jj, kk)` 并逐字核对 yield 名 = 绑定名；
   加回归测试 `test_vrp_route_reconstruction_terminates`。
8) **误诊修正**：修好后探针实测 —— `n=4:0.1s / n=6:0.1s / n=8:2.9s /
   n=10,K=3:8.6s`。SCIP 从来不慢，最初「加时限」的处置保留（防御性正确），
   但「缩小实例规模」的结论撤回，DIFFICULTY_PLAN 维持 easy(4,1)/medium(8,2)/hard(10,3)。

**方法论沉淀**：
- 进程高 CPU ≠ 计算密集 —— 先用 faulthandler/py-spy 看栈，再决定优化哪；
- 「对照实验」是定位利器：同输入分别喂『真函数』和『手抄版』，差异即嫌疑范围；
- genexp/comprehension 的名字绑定规则值得背下来：
  for 子句绑定的名字是局部的，其余名字全部向外层作用域查找。

### 🐛 D0-17 本地装依赖卡死：PyPI 直连超时 → 换清华镜像

`pip install -r requirements-local.txt` 直连 PyPI 超过 10 分钟无进展
（site-packages 里只有 pip 自己）。处置：杀掉进程，换清华镜像源重装：

```bash
.venv/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements-local.txt
```

这条经验已同步写进 server_runbook 的 HF 镜像注意事项 —— 国内服务器上
torch/vllm 这类大包直连官方源大概率同样卡住，**开训前先把镜像配好是省命的习惯**
（pip 用清华/阿里源，HF 用 hf-mirror.com，modelscope 本身就是国内源）。

### 🐛 D0-16 集成走查抓到的真 bug：INSTANCE 协议不一致

写完所有模块后做了一遍跨模块协议走查（不运行、纯读代码），抓到一个
单测很难第一时间暴露的集成 bug：

- `reference_solvers.py` 生成的 `solution_code` 模板：`open(os.environ["INSTANCE_PATH"])`
- 沙箱 worker 实际注入的是**全局变量** `INSTANCE`，从未设置 `INSTANCE_PATH`

后果：评估器 dummy 后端/消融基线里「参考解进沙箱」的链路会 KeyError 崩掉。
修复：worker 里两种约定都支持（设环境变量 + 注入全局变量），
并在两处代码里注释了协议的双约定 —— 教训：**跨进程协议必须在单一地方定义**，
后续如果再加第三种获取方式，应该把协议收敛到一个 constants 模块。

### 💡 D0-23 外部数据集来源核实：计划文档的坑与实物修正

用户问「数据还没下载对吗」→ 顺势把外部数据落地。过程比预想曲折：

1. **网络实测**：huggingface.co 直连超时，hf-mirror.com 通（200, 0.9s）
   → 国内环境结论再次确认：一切下载先想镜像。
2. **HF 搜索证伪**：`optibench`/`resocratic` 在 HF 数据集搜索里**零结果**；
   `searchbench` 的命中全是网页检索/代码检索领域，非 OR。
   D0-14 的"运行时搜索"方案对这三个数据集失效 —— 不是搜索姿势问题，
   是它们根本不在 HF。
3. **GitHub 定位**：`gh api search/repositories?q=ReSocratic` 一发命中
   **yangzhch6/ReSocratic**（★35）—— OptiBench 与 ReSocratic 同仓发布
   （论文 arXiv:2407.09887 "OptiBench Meets ReSocratic"）。
4. **实物 vs 文档的差异**（都要以实物为准）：
   - OptiBench 实测 **605 题**（linear-notable 342 / nonlinear-notable 133 /
     linear-table 80 / nonlinear-table 50），不是文档写的 816；
   - 答案在 `results` 字段，是字符串化字典 `"{'最大利润': '3600.0'}"`，
     只有最终值**没有推理过程**；
   - resocratic-29k.json 是 Git LFS 文件 ~138MB，仓库本体才 2.7MB。
5. **下载通道实测**：raw.githubusercontent.com 超时；gh api 稳定（小文件秒下）；
   media.githubusercontent.com 可达但慢（~15KB/s，138MB 需数小时，挂后台 +
   curl -C - 断点续传）。download_datasets.py 已按此重写。

### 💡 D0-24 数据卫生决策：OptiBench 不进 SFT（对计划文档的又一处偏离）

计划文档 §2.1 写 OptiBench 用途是「训练+测试」。实查其数据形态后决定：

- **留出 200 题（按 type 分层）作 held-out 评测池**
  （`data/processed/optibench_holdout.jsonl`），永不参与训练 ——
  「用公开基准训练再用它自测」是简历项目最容易被戳穿的硬伤；
- 剩余 ~405 题**默认不进 SFT**（`configs.optibench_into_sft=False`）：
  它只有 Q→最终答案，没有推理链。混进 SFT 会教模型跳过
  「建模→代码→验证」直接吐数字，与我们三轮迭代格式正面冲突
  （SFT 数据分布互相打架是冷启动失败的常见暗因）。
- SFT 主粮仍是 ReSocratic 抽样（逐步推理，与轨迹格式同构）+ 自研 20 题。
- SearchBench 未定位到官方源 → 其"防背答案测试集"职责由
  optibench_holdout + 自研 test 承担；面试被问就说清这个替代方案与理由。

### 💡 D0-25 SearchBench 笔误确认 + 评测池数据集落地

**用户亲自核实了 SearchBench 疑点**：它是 2024 年提出的搜索问题 benchmark
（A* 搜索、回溯等逻辑谜题，GPT-4 正确率仅 1.4%），与运筹优化完全无关 ——
计划文档 §2.1 把它写成"约束修改过的 OR 测试集"确系笔误。教训记档：
**引用数据集前先打开实物看一条样本，名字对得上≠领域对得上。**

用户同时给出修正后的 OR 数据集清单。逐一查证官方源并下载：

| 数据集 | 官方源 | 实测条数 | 文档口径 | 用途定位 |
|:--|:--|:--|:--|:--|
| OptiBench | GitHub yangzhch6/ReSocratic | 605 | 文档写816 ❌ | held-out 主池(200) |
| ReSocratic-29k | 同上(LFS 138MB) | **29164** ✓ | 29k ✓ | SFT 主粮 |
| NL4OPT | HF CardinalOperations/NL4OPT | **245** | 表格写289 ⚠️ | 评测池 |
| MAMO EasyLP | HF CardinalOperations/MAMO | **652** ✓ | 652 ✓ | 评测池 |
| MAMO ComplexLP | 同上 | **211** ✓ | 211 ✓ | 评测池 |
| IndustryOR | HF CardinalOperations/IndustryOR | **100** ✓ | 100 ✓ | 评测池(工业级叙事) |
| ORQA / BWOR | — | — | — | 不采用(QA格式/规模过小) |

发现：NL4OPT/MAMO/IndustryOR 三个基准同属 HF 的 **CardinalOperations** 组织
（港中深运营研究组），镜像直链秒下。字段统一为 en_question/en_answer。

数据卫生结论（沿用 D0-24 政策）：这批评测池数据只有"题面+最终答案"、
无推理过程 → 全部不进 SFT，只做未见题评测。当前评测池总量：
200(OptiBench holdout) + 245 + 863 + 100 = **1408 题未见题**，
远超原计划单靠 SearchBench 的设计。

工程落点：download_datasets.py 已扩展 `--dataset nl4opt/mamo_*/industryor`
（HF 镜像直链）；外部题接入 evaluate.py 的降级评估模式仍列遗留事项 #4
（无 validator 时只能核对答案+gap，不能独立重算约束）。

### 💡 D0-27 自研题扩容：20 → 80

用户问「数据为啥这么少」→ 复查时连带发现并修掉两处数据卫生问题，然后拍板扩容：

1. **泄漏修复（D0-26）**：prepare_sft_data / build_dpo_pairs 原来读
   `self_built_all.jsonl`，4 道 test 题的轨迹和偏好对泄漏进训练 ——
   消融指标会虚高。改读 train 划分。教训：**split 之后所有下游脚本
   都应该只看得见 train 文件，test 只允许出现在评估器里。**
2. **扩容决策**：`self_built_per_domain` 5 → 20（总 80）。理由：
   - 生成成本近零（实测 4 分钟跑完含拒绝采样），却同时加厚 SFT/DPO/GRPO；
   - test 从 4 → 16 题：4 题算命中率一格就是 25%，统计太抖没法看消融趋势；
   - GRPO 的 prompt 多样性直接决定策略泛化，16→64 是最划算的一笔投入。
3. **扩容后的量**：SFT 2064 条(ReSocratic 2000 + 自研 64)、DPO 192 对、
   GRPO 64 题、test 16 题。评测池 1408 题不变。
4. 拒绝采样在 80 题规模下触发 69 次——课程质量闸门在大规模下依然在工作，
   这正是当初把它做成自动机制而非人工抽查的回报。

---

## 2026-08-25 · Day 0（终²）：上线前全面 review —— 11 个问题与三脚本冒烟实录

> 用户要求「review 所有代码，不要服务器买了才发现问题」。
> 方法：静态精读全部模块 + **本地安装 CPU 版训练栈把三个训练脚本真实跑通**
> （此前它们是纯"纸面代码"，一次都没执行过）。

### 环境事实（冒烟基线）

```
torch 2.13.0(CPU) / transformers 5.15.1 / peft 0.20.0 / trl 1.10.0
tokenizer: modelscope Qwen/Qwen3-4B-Instruct-2507 (仅分词器文件,~11MB)
运行方式: LOCAL_TOKENIZER_DIR=<modelscope缓存> python training/<x>.py --smoke-test --cpu
```

### 🔴 训练必崩类（静态发现，未跑就修了）

- **R1 词表越界**：冒烟微型模型曾把 vocab 缩到 2048，但分词器是真 Qwen 词表
  (151669)，token id 越界 embedding 直接崩。教训：**同一条数据管线里
  「分词器词表」和「模型词表」必须一致，任何"缩小的优化"都要过一遍兼容性**。
- **R2 LoRA+梯度检查点崩溃**：`enable_input_require_grads()` 缺失，
  正式训练第一步 backward 就报 "does not have a grad_fn"。冒烟模式关闭了
  checkpointing 所以永远暴露不出——**最危险的 bug 藏在冒烟配置和正式配置的
  差异里**。DPO 的 PeftModel.from_pretrained 分支同样补上（R6 一并修）。
- **R4 TRL 整除约束**：GRPOConfig 要求 batch×accum 能被 num_generations 整除，
  冒烟参数 1×1 vs 2 启动即报错。改 bs=2。
- **R11 TRL 1.x API 漂移**：DPOConfig 删了 max_prompt_length；
  GRPOConfig 同样没有；GRPOTrainer 构造签名也变了。**教训：requirements 里的
  `>=` 下限约束在今天装出来的就是最新版，代码必须对着新版 API 写**。

### 🟡 资源浪费/健壮性

- R3 sft_train 的 tokenizer 参数三元表达式优先级晦涩 → 改显式分支。
- R5 TRL 对话式 completion 可能是消息列表而非字符串 → reward 里统一归一化。
- R6 dpo_train 非冒烟分支重复加载两次 4B 基座（显存翻倍）→ 单次加载。

### 🔴 集成必崩类

- **R7 vLLM 不认 PEFT adapter 目录**：evaluate.py 的 vllm 后端和 verl 的
  model.path 都需要完整权重。新增 training/merge_lora.py，runbook/pipeline
  在每个 vllm 评估和 GRPO 启动前插入合并步骤。
- **R8 verl flag 漂移**：拉取上游 v0.7.1 的 ppo_trainer.yaml 实际核对，发现
  ① rollout.mode 合法值是 sync/async（我写的 colocate 不存在）；
  ② custom_reward_function 移到了 reward. 之下；
  且 HEAD 正在重构 v1 结构 → setup_server.sh 改为钉住 --branch v0.7.1。
  **教训：对迭代快的框架，部署脚本必须钉版本+对照该版本的默认配置写 flag。**
- **R9 基座模型 ID 不存在**：计划文档写的 "Qwen/Qwen3-4B-Instruct" 在 HF 上
  查无此模型！实测存在的是 Qwen3-4B(混合思考) 与 **Qwen3-4B-Instruct-2507**
  （instruct 版）。configs/download_models.sh 全部修正。这是继 OptiBench 605≠816、
  SearchBench 笔误之后，计划文档被实锤的第三处不精确。
- **R10 peft target_modules 匹配规则**：列表=精确后缀匹配，单字符串才是正则。
  曾传正则列表导致注入失败。真实/微型模型后缀名一致，统一普通列表。

### ✅ 三脚本冒烟结果（CPU，微型随机模型）

| 脚本 | 结果 | 关键观测 |
|:--|:--|:--|
| sft_train --smoke | ✅ 8 步 3.2s | RTM mask 比例打印正常；adapter 保存成功 |
| dpo_train --smoke | ✅ 4 步 7s | rewards/margins=0.24、accuracies=1 —— trainer 接线完整 |
| grpo_train_trl --smoke | ✅ 1 步 5s | **沙箱 reward 真实触发**：乱码输出得分 -1（error_penalty 如实生效）；frac_reward_zero_std=1 → 零优势 → loss=0，逻辑自洽 |

### 📋 遗留事项（按优先级）

| # | 事项 | 触发时机 |
|:--|:--|:--|
| 1 | R1/R2 轨迹代码 stub 升级为可独立运行脚本 | 服务器实跑后若 SFT 格式合规率低 |
| 2 | verl 多轮 agent-loop（执行反馈进上下文）| GRPO 单轮版收敛后的增强实验 |
| 3 | 外部评测池(nl4opt/mamo/industryor/optibench_holdout)接入 evaluate.py 降级评估模式 | 需要大规模未见题评测时 |
| 4 | 反思质量分升级 LLM-as-judge | 人工抽检发现启发式分与人工分背离 |
| 5 | SFT 规模参数依据实跑时长回填 | Day 2 SFT 完成 |

---

---

## 2026-08-25 · Day 0（终）：本地真实运行 —— 5 个真 bug 与修复实录

> 代码写完 ≠ 写对了。以下是首次真实执行暴露的问题，按发现顺序记录。
> 最终状态：**pytest 33/33 通过**；20 题全部生成；SFT/DPO/GRPO 数据产物齐全；
> dummy 后端评估链路六指标全通（100% 命中率证明的是「评估链路本身正确」，
> 不是模型能力）。
### 🐛 D0-19 ND validator 符号反了 —— 被自家自检闸门拦截

生成器跑到 network_design 时 `[自检失败] 源点净流出 -45 ≠ 需求 45`。
定位：`validate_nd` 累计时约定「流出记负、流入记正」，则源点 balance 应为 **-Q**，
但判据写成了 `balance[s] == Q` —— 符号约定与检查方向相反。
**亮点复盘：这正是生成器「带病不入库」机制的设计目的 —— 参考解过不了自家
validator 就当场炸，错误数据永远进不了数据集。** 若无此闸门，这批题的
ground truth 会带着错误的可行性判定流向 GRPO reward。

### 🐛 D0-19b 随机图不连通导致 INFEASIBLE

修完符号问题后第二题就 `status=INFEASIBLE`——纯随机撒弧根本不保证 s→t 可达。
v2 修复：先铺一条容量≥需求的 s→t 骨干路径再补随机弧（构造性可行）。

### 🐛 D0-20 沙箱三连 bug（同一轮测试暴露）

1. **`__name__` 陷阱**：worker 把命名空间设为 `"__sandbox__"`，
   而所有带 `if __name__ == "__main__":` 的脚本（含参考解模板）在 exec 下
   只定义不执行 → 永远 no_result。改为 `"__main__"`，语义=「当脚本运行」。
2. **函数名不匹配**：solution_code 模板调用通用名 `solve()`，
   但注入源码定义的是 `solve_vrp/solve_eoq`… → NameError。模板加别名行
   `solve = {solver_name}` 解决。
3. **模块级 import 丢失**：solve_eoq 用了顶层的 `import math`，
   而 `inspect.getsource` 只抽函数体 → 独立脚本里 `NameError: math`。
   import 移入函数体，让被抽取的函数自包含。

三条共同教训：**「代码在 A 环境能跑」≠「在 B 环境能跑」。跨环境搬运代码时，
执行入口、名字解析、依赖导入三个点必须逐一确认。**

### ⚙️ D0-21 沙箱墙钟(20s)误杀合法慢解

dummy 评估 95% 命中率，唯一失败是 vrp_hard_003 —— 实测其 SCIP 求解需 ~30s，
超过沙箱默认 timeout=20s 被击杀。修复：沙箱墙钟提到 60s 并与求解器时限对齐，
注释里写明训练吞吐权衡（GRPO 单采样最长拖 60s，若成为瓶颈优先调小此值）。

### 💡 D0-22 SFT 课程退化 → 拒绝采样 + 双骨干重构

数据抽查发现 nd_hard_004 的三轮轨迹全是「gap=0% 已最优」—— R1 错误解
竟然直接最优，教学叙事失效。量化：4/20 存在此退化（EOQ 的等比压缩启发式
也太接近最优）。两步治理：

1) **拒绝采样**：实例造好后算 R1/R2 gap，不满足阈值(R1≥5%/R2≥1%)就换子种子重造。
   nd_medium_002 连续 12 次不达标 → 说明不是运气，是结构性缺陷；
2) **双骨干构造**：ND 改为两条各承载 ~0.6Q 的 s→t 骨干路 —— 总容量可行、
   单路径必然不够 ⇒ R1(全走最便宜路)必然违反容量。修复后所有题目 ≤4 次尝试收敛。

方法论：**拒绝采样救得了个别样本，救不了系统性缺陷；连续拒绝就是在告诉你
生成器有结构性问题。**

### ✅ 本地验证最终状态

```
$ pytest tests/ -q
33 passed in 5.91s

$ python data/generate_self_built.py     # 20 题，双重质量闸门全过
$ python data/prepare_sft_data.py        # 20 条三轮迭代轨迹
$ python data/build_dpo_pairs.py         # 60 对偏好(3型×20)
$ python training/prepare_grpo_parquet.py# train 16 / test 4
$ python evaluation/evaluate.py --tag dummy_smoke --backend dummy \
      --test data/processed/self_built_all.jsonl    # 六指标全通
$ python evaluation/visualize.py         # figures/*.png + docs/case_study.md
```

---

## 2026-08-26 · Day 1：第三方全面 review —— 消融对照、verl 入口与 hf 后端三处修复

> 独立 review 轮（逐文件精读全部模块，pytest 33/33 + 27/27 双仓复跑确认基线）。
> 本轮抓的都是「服务器实跑当天才会现形」或「图表数字失效」类型的问题。

### 🔴 R12-1 消融实验的 baseline 行是假数据（图表失效级）

`run_ablation.sh` 的 baseline 行硬编码 `--backend dummy`（参考解包装轨迹，
命中率恒 ≈100%），不受 `BACKEND=vllm` 控制。后果：服务器上 SFT/DPO/GRPO
用真模型评估，对照组却是「理想作弊者」—— ablation_metrics.png 会显示
**未训练基座全面最优**，而这张图是要进简历的。
修复：`BACKEND=dummy` 时保留旧行为（本地连通性验证）；正式后端下 baseline
改用真实基座权重（`BASE_MODEL` 可覆盖，默认取 configs 的服务器路径）。
方法论：**消融对照的唯一变量必须是训练阶段——对照组掺假比没有对照更误导。**

### 🔴 R12-2 train_grpo_verl.sh 默认值与自己的头注矛盾

头注写「缺省=outputs/merged_dpo_model（必须合并后权重）」，代码却是
`${1:-outputs/dpo_model/final}` —— 正是注释警告 verl 不认的裸 adapter 目录，
且没有存在性检查。run_pipeline.sh 显式传参掩盖了这个雷，按 usage 裸跑
必在服务器上炸。修复：默认值改 merged_dpo_model + 补 `[ -d ... ]` 前置检查
（错误信息指向 merge_lora 下一步动作，P2 同款）。

### 🟡 R12-3 evaluate.py hf 后端与 --model 帮助文本自相矛盾

帮助文本说「必须传合并后完整模型目录」，实现却无条件
`PeftModel.from_pretrained(base, model_path)` —— 传 merged 目录会因缺
adapter_config.json 直接崩，传 adapter 目录反而能跑（与文本完全相反）。
修复：对齐 P2 的 HFEngine 方案——检测到 adapter_config.json 才读其中的
base_model_name_or_path 回退挂载，否则按完整权重加载；两种目录都能吃。

### 🟡 R12-4 verl checkpoint 直接喂 vLLM 评估的前置检查

run_pipeline.sh eval 阶段把 `outputs/grpo_model` 交给 vLLM，但 verl 的
default_local_dir 是 `global_step_*/actor/` 布局（可能 FSDP 分片），顶层
未必有 config.json。修复：评估前先验布局，缺失即报错并给出两条处置路径，
不在深夜抛裸 traceback。

### 🟡 R12-5 setup_server.sh 违背自家 D0-17 教训

step[2/5] 的 pip 直连官方源（torch 的 cu124 索引无国内镜像只能直连，
其余包没理由不走清华源）。已改为 P2 同款镜像写法。

### 📝 低优先级清理

- format_rate 口径描述漂移：docstring 写「提取出代码且解析出 objective」，
  实现只查「提取到代码块」（执行成败另计入 status）—— 实现语义更合理
  （写了代码=格式合规，跑崩=能力问题），改文档就实现；
- grpo_train_trl.py 两处 import 从 for 循环体提到模块顶部；
- build_dpo_pairs.build_rejections 的 sft_sample 参数从未使用，删除；
- run_ablation.sh 一行死代码（`for spec in ...; do :; done`）删除。

### ✅ 修复后状态

```
pytest 33/33 · bash -n 四脚本通过 · py_compile 通过
```

---

## 2026-08-26 · Day 1（续）：第二轮 diff 复查 —— 修出来的 bug 被功能测试逮住

> 按「改完必看 diff」惯例对 R12 系列修复做复查，并把重写的加载函数
> 用微型随机模型做了**真实功能验证**（此前只 py_compile 过）。又抓到两个问题：

### 🐛 R13-1 make_hf_generator 无条件 bf16 + device_map="auto" 在本机原生崩溃

第一轮修复时照抄了旧代码的 `torch_dtype=bfloat16, device_map="auto"`。
实测：CPU-only torch 上 accelerate 的 auto 分发直接 SIGABRT（无 Python 栈，
`faulthandler` 都来不及——进程级 abort）。plain 加载与 `device_map="cpu"`
均正常。修复：对齐 P2 HFEngine 的环境感知写法
（cuda → bf16+auto，否则 fp32+cpu）。服务器行为不变，本地 hf 后端复活。

方法论沉淀：**「编译通过」和「py_compile 通过」只证明语法，被重写的代码路径
必须有最小功能测试**——这次是构造微型模型目录 + adapter 目录逐分支跑通才发现的。

### 🔧 R13-2 adapter 记录的基座不存在时抛难懂的 HFValidationError

adapter_config.json 里的 base_model_name_or_path 若指向不存在的本地路径，
transformers 会把它误当 HF repo id，报出与问题无关的校验错误。补守卫：
路径型基座（/ 或 ./ 开头）不存在时给出可执行指引（确认 download_models /
或 merge 后传合并目录）；HF hub id 形态不受影响。

### ✅ 功能验证矩阵（微型 Qwen3 随机模型，两仓共用一套构造）

```
P1 make_hf_generator: 完整模型目录 ✅ / adapter 目录(回退基座) ✅
P2 HFEngine:          完整模型目录 ✅ / adapter 目录 ✅
pytest 33/33 + 27/27 · dummy 评估链路复跑通过
```

附注：跨仓库功能脚本不能同进程跑——P1/P2 有同名顶层包(evaluation/configs)，
sys.path 会串。分进程、各自 cwd 才干净。

---
