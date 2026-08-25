# 面试证据库 —— 项目一：OR Optimization 后训练（SFT + DPO + GRPO）

> 配套《项目拷打问题库与过程记录清单.md》使用：本文件按其 8 大维度组织，
> 用五张卡片模板（踩坑 B / 实验 C / 消融 D / 数据统计 E）装填**全部真实过程材料**。
> 所有数字来自 `docs/DEVLOG.md`、`logs/*.log` 与本地实测，标注 ⏳ 的待服务器实跑回填。
> 使用方式：面试前通读本文件 = 回顾，不需要编。

---

## 维度 1 · 项目定位（介绍项目的逐字稿底稿）

### 四段论讲稿（波哥结构：问题 → 现有不足 → 方案 → 代价）

1. **问题**：LLM 解运筹优化题（LP/VRP/库存/网络流）存在"迭代求解幻觉"——
   一次生成代码就交卷，算错了自己不知道，目标值碰巧接近也发现不了建模错误。
2. **现有不足**：prompt 工程没有学习能力；一次性生成没有自我修正；
   评估靠人肉对答案，无法作为训练信号规模化。
3. **方案**：让模型学会「建模→求解→验证→诊断→修正」的三轮迭代输出格式，
   用三层后训练固化它——SFT 学格式与流程（ReSocratic 推理链 + 自研带执行结果的轨迹，
   执行结果 token 做 RTM masking），DPO 对齐"要验证、要逼近最优、目标不能错"三个行为
   （三型系统性构造的 rejected），GRPO 用 **OR-Tools 作为外部可验证奖励**
   （subprocess 沙箱执行模型代码 + validator 独立重算交叉核对）驱动强化。
4. **代价/边界**（主动说）：当前 GRPO 是单轮 rollout（一次生成完整轨迹再执行最终代码），
   不是执行反馈实时进上下文的 agent-loop；反思质量分是词面启发式，有权重压制 + 人工抽检兜底。

### 高频追问备答

| 问 | 答（含真实细节） |
|:--|:--|
| 输入输出是什么 | 输入=自然语言题面（含变量/约束描述）；输出=三轮 markdown 轨迹：每轮含分析、```python``` 代码块、`<execution_result>` 执行反馈 |
| 你负责哪部分 | 单人项目：全部代码（数据生成器/沙箱/奖励/SFT/DPO/GRPO/评估/可视化 33 个 pytest）+ 全部决策记录在 DEVLOG |
| 最难的点 | 见踩坑卡 B1（genexp 死循环）——「进程高 CPU ≠ 计算密集」的完整 debug 方法论；以及防作弊体系的设计（validator 只信原始决策变量独立重算） |

---

## 维度 2 · 数据链路（数据统计卡 E × 5 + 构造方法）

### 【E1】自研运筹题库（SFT/DPO/GRPO 共用的底料）

```
总条数：80 题（4 领域 × 20 题；初版 20 题，D0-27 论证后扩容）
领域分布：VRP 车辆路径 / EOQ 多品种经济订货 / FL 设施选址 / ND 网络设计 各 20
难度分布：easy(4客户,1车):medium(8,2):hard(10,3) ≈ 1:2:2 循环（难度=规模，不改建模套路）
划分：train 64 / test 16（按 domain 分层，seed=42；每题独立子种子 seed-domain-idx，
      增删题不影响已有题目内容——可复现性设计）
GT 构造：不是手填！三段式「参数化实例生成 → SCIP 精确求解 → validator 自检通过才入库」
  - VRP: SCIP 三下标 MTZ 公式（不用 RoutingModel——它是启发式，给不了 certified optimum）
  - EOQ: 带容量约束拉格朗日闭式解，对乘子 λ 二分到机器精度（比离散化 MIP 准）
  - 实测耗时: n=4:0.1s / n=6:0.1s / n=8:2.9s / n=10,K=3:8.6s（SCIP 从来不慢，
    最初"求解器太慢"是误诊，见 B1）
质量闸门：① validator 自检（参考解过不了自家校验当场炸，如"[自检失败] 源点净流出 -45 ≠ 需求 45"）
        ② 拒绝采样（R1 错误解 gap≥5%、R2 次优解 gap≥1% 不达标换子种子重造；
           80 题规模触发 69 次——自动机制在大规模下的回报）
训练硬件：⏳ 待服务器回填（A800 80G×1，预计生成阶段 CPU 即可）
```

### 【E2】SFT 训练集

```
总条数：2064 = ReSocratic 抽样 2000 + 自研 64（train split）
来源：ReSocratic-29k（GitHub yangzhch6/ReSocratic，实测 29164 条 ✓ 文档口径相符；
      Git LFS 文件 ~138MB，走 media.githubusercontent 直链 ~15KB/s + curl -C - 断点续传）
为什么不混 OptiBench：实测只有 Q→最终答案（字符串化字典 "{'最大利润':'3600.0'}"），
  无推理链——混入会教模型跳过「建模→代码→验证」直接吐数字，与三轮格式正面冲突
  （D0-24，对计划文档"训练+测试"的有依据偏离）
质量控制：每条轨迹三轮结构（R1 故意漏约束的真实违规明细 / R2 可行但次优的真实 gap /
  R3 参考精确解）；没有任何数字是编造的；首样本打印 RTM mask 比例入日志
已知限制（主动说）：R1/R2 展示的代码是示意 stub，数值由生成器内部同逻辑真实实现产生
```

### 【E3】DPO 偏好对

```
总对数：192 = 3 型 × 64（train split；test 16 题绝不参与）
chosen：与 SFT 轨迹同源（复用 make_sample，保证两阶段分布一致）
rejected 三型的教学语义：
  A 型=一次性生成（教"要验证"）/ B 型=多轮仍次优（教"要逼近最优"）/ C 型=目标函数错
C 型灵魂：错误目标值不是随手改数字，而是用人类真会犯的系统性错误公式真实重算
  （VRP 用距离平方和 / EOQ 只算订货成本 / FL 只算运输成本 / ND 只算固定成本）
为什么"很差的负样本没用"的我们的版本：rejected 必须是「看起来合理的错」才有梯度意义
```

### 【E4】GRPO 训练/测试集

```
train 64 题（parquet，instance+validator_code+optimal_value 打包进 extra_info 列）
test 16 题（只允许出现在评估器里——split 之后下游脚本只看得见 train，D0-26 泄漏修复的教训）
```

### 【E5】外部评测池（未见题）

```
总量 1408 题：OptiBench held-out 200（按 type 分层留出，永不参与训练）
  + NL4OPT 245 + MAMO EasyLP 652 + MAMO ComplexLP 211 + IndustryOR 100
  （后四者同属 HF CardinalOperations 组织，en_question/en_answer 字段统一）
数据卫生：全部只有题面+最终答案、无推理链 → 只做未见题评测，不进任何训练阶段
官方源核实过程：HF 搜索 optibench/resocratic 零结果 → GitHub 定位 yangzhch6/ReSocratic
  （论文 arXiv:2407.09887）；SearchBench 经用户核实为搜索谜题 benchmark，与 OR 无关
  ——计划文档笔误，教训"名字对得上 ≠ 领域对得上"
```

---

## 维度 3 · 选型决策（每 个超参都有为什么）

### 基座模型

- 计划文档写 "Qwen/Qwen3-4B-Instruct" → **review-R9 实测 HF 上不存在**！
  真实存在的是 Qwen3-4B（混合思考）和 **Qwen3-4B-Instruct-2507**（instruct 版）。选后者：
  非思考模式输出快，匹配我们"快速迭代格式"；4B 是单卡 80G 上 LoRA+GRPO 的甜点尺寸。
- 为什么不上 8B/更大：7 天时间线 + 数据量千级（大数据小模型 vs 小数据的过拟合权衡，
  视源面经原题——数据少时大模型更易过拟合到表面模式，4B+LoRA 更稳）。

### LoRA（小米深挖题准备）

- r=64, alpha=128（alpha=2r 常见配比），dropout=0.05
- target_modules=(q,k,v,o_proj)：只挂 attention 是显存紧张下的保守选择，
  MLP 层效果可能更好但显存 +30% 左右——这是"知道其他选项并主动放弃"
- 初始化：peft 默认 **A 高斯初始化、B 全零**（B=0 保证训练起点等价于基座，
  这是 LoRA 论文设定；能答出"A 随机 B 零"就是小米那题的满分线）
- 🟡 review-R10 实操坑：peft 的 target_modules 列表=精确后缀匹配，单个字符串才是正则
- 为什么不全参微调：数据千级 + 80G 单卡全参 4B 也要优化器状态爆炸；
  LoRA 可训参数占比 ~1%，天然抗过拟合

### 学习率与调度

- SFT 2e-4（LoRA 可以比全参大一个量级的标准位）+ cosine + warmup 100
- DPO 5e-5 + β=0.1（KL 系数越大越贴 reference）
- GRPO 1e-5 + kl_coef(beta)=0.01 + temperature 0.7 / top_p 0.85 + num_generations 8
  （OOM 应急预案：降到 4 + completion 4096→2048，写在脚本尾部注释）

### 框架：verl 主 + TRL 备（D0-3）

- verl 理由：多轮 rollout（agent loop）能力是真 agentic RL 地基；FSDP+vLLM colocate 单卡显存优
- TRL 保底：依赖轻，切换成本≈一条命令
- 🔴 review-R8：verl HEAD 在重构 v1 结构 → setup 钉住 --branch v0.7.1，
  flag 对照该版 ppo_trainer.yaml 写（后来项目二把这套审计升级成了 whl 实物核对法）
- 为什么不用 PPO/GSPO：PPO 要额外 value model（单卡显存翻倍）；
  GSPO 序列级优势对我们单轮长轨迹有价值但工程收益不确定，列入"如果重做"（维度 7）

---

## 维度 4 · 训练过程与踩坑（踩坑卡 B——本项目最厚的证据层）

### 【B1·王牌】「求解器太慢」误诊：genexp 自由变量死循环

```
【踩坑 #B1】阶段：数据生成器开发
现象：generate_self_built.py 跑 10 分钟无输出，ps 看 98.7% CPU。
第一反应（错误假设）：hard 实例(10客户×3车) 把 SCIP 磨爆了 → 给 solve_vrp 加 60s 时限
排查转折：写的探针 tests/probe_vrp_timing.py 连 n=4 最小实例都 90s 无输出
  → 规模假说崩塌，问题不在求解器
定位手段：faulthandler.dump_traceback_later(45, exit=True) 拿到挂起时的 Python 栈
  → 卡在 solve_vrp 路径反解 <genexpr>，根本没进 SCIP 的 C 代码
对照实验：手抄建模代码内联重跑 + dump 最优弧 → 弧集合是合法回路，建模无误；
  同输入喂"真函数"必挂 ⇒ 差异锁定反解代码本身
根因：
    cur = next(j for (i, jj, kk) in x if i == cur and kk == k and ...)
    #     yield 的 j 从未在 genexp 内绑定！解析到外层残留局部变量 j == n_cust
    #     → 无论最优弧指向哪，cur 永远被赋同一个值 → 死循环
    上一行的 start 查找恰好写成 (i, j, kk) 所以侥幸正确——"一行对一行错"的同型代码最阴险
解决：统一改名 (ii,jj,kk)，逐字核对 yield 名=绑定名；加回归测试
  test_vrp_route_reconstruction_terminates
效果：修完探针实测 n=10,K=3 仅 8.6s；"缩小实例规模"的错误结论撤回
方法论沉淀：① 进程高 CPU ≠ 计算密集，先看栈再优化；
  ② 对照实验是定位利器：同输入分别喂真函数和手抄版，差异即嫌疑范围；
  ③ genexp/comprehension 的 for 子句绑定名是局部的，其余名字向外层作用域查找
```

### 【B2】ND validator 符号反了——被自家自检闸门拦截

```
现象：[自检失败] 源点净流出 -45 ≠ 需求 45
根因：累计约定"流出记负、流入记正"，源点 balance 应为 -Q，判据却写成 == Q
亮点复盘：这正是"参考解过不了自家 validator 就当场炸"机制的设计目的——
  错误 ground truth 永远进不了数据集。若无此闸门，错误可行性判定会流向 GRPO reward
```

### 【B3】随机图不连通 → INFEASIBLE

```
修完 B2 后第二题 status=INFEASIBLE——纯随机撒弧不保证 s→t 可达
解决：先铺一条容量≥需求的 s→t 骨干路径再补随机弧（构造性可行）
```

### 【B4】沙箱三连 bug（同一轮测试暴露）

```
① __name__ 陷阱：命名空间设 "__sandbox__"，带 if __name__=="__main__" 的参考解模板
   exec 下只定义不执行 → 永 no_result。改 "__main__"（语义=当脚本运行）
② 函数名不匹配：模板调通用名 solve()，实际定义 solve_vrp/solve_eoq… → NameError。
   模板加别名行 solve = {solver_name}
③ 模块级 import 丢失：inspect.getsource 只抽函数体，顶层 import math 没跟上 → NameError。
   import 移入函数体使其自包含
共同教训：「代码在 A 环境能跑」≠「在 B 环境能跑」。跨环境搬运必须逐一确认
  执行入口、名字解析、依赖导入三点
```

### 【B5】沙箱墙钟误杀合法慢解

```
dummy 评估 95% 命中，唯一失败 vrp_hard_003——实测 SCIP 求解需 ~30s > 默认 timeout 20s
解决：墙钟提至 60s 并与求解器时限对齐；注释写明吞吐权衡（GRPO 单采样最长拖 60s，
  成为瓶颈优先调小）
```

### 【B6】SFT 课程退化 → 拒绝采样 + 双骨干重构

```
抽查发现 nd_hard_004 三轮轨迹全是"gap=0% 已最优"——R1 错误解竟然直接最优，教学叙事失效
量化：4/20 存在此退化（EOQ 等比压缩启发式也太接近最优）
两步治理：① 拒绝采样阈值(R1≥5%/R2≥1%)不达标换子种子重造
        ② ND 改双骨干：两条各承载 ~0.6Q 的 s→t 路——总容量可行、单路必不够
          ⇒ R1(全走最便宜路)必然违反容量。修复后所有题 ≤4 次尝试收敛
方法论：拒绝采样救得了个别样本，救不了系统性缺陷；连续拒绝就是在告诉你有结构性问题
```

### 【B7】依赖安装直连卡死

```
pip install 直连 PyPI 超 10 分钟无进展 → 杀进程换清华镜像
-i https://pypi.tuna.tsinghua.edu.cn/simple
经验固化：国内服务器 pip 用清华/阿里，HF 用 hf-mirror.com，模型走 modelscope——
  开训前先把镜像配好是省命的习惯（huggingface.co 直连超时、hf-mirror 200/0.9s 实测）
```

### 【B8】跨模块协议不一致：INSTANCE

```
静态走查（不运行纯读代码）抓到：reference_solvers 生成的模板 open(os.environ["INSTANCE_PATH"])，
而沙箱 worker 注入的是全局变量 INSTANCE，从未设 INSTANCE_PATH
→ 评估器 dummy 路径/消融基线会 KeyError 崩
修复：worker 两种约定都支持；教训：跨进程协议必须在单一地方定义
```

### 【B9-B16】上线前全面 review 的 8 连（"不要服务器买了才发现问题"）

```
R1 词表越界：CPU 冒烟微型模型 vocab 缩到 2048，但分词器是真 Qwen 词表(151669)
  → token id 越界 embedding 崩。教训：同一数据管线里分词器词表和模型词表必须一致
R2 LoRA+梯度检查点崩溃：缺 enable_input_require_grads()，正式训练第一步 backward 报
  "element 0 of tensors does not have a grad_fn"。冒烟关了 checkpointing 所以永远测不出
  ——最危险的 bug 藏在冒烟配置和正式配置的差异里
R4 TRL 整除约束：batch×accum 必须被 num_generations 整除，冒烟 1×1 vs 2 启动即崩
R5 completion 形态漂移：对话式可能是消息列表非字符串，reward 里统一归一化
R6 dpo 非冒烟分支重复加载两次 4B 基座（显存翻倍）→ 单次加载
R7 vLLM 不认 PEFT adapter 目录 → 新增 merge_lora.py，pipeline 在每个 vllm 评估前插合并
R8 verl flag 漂移：拉上游 v0.7.1 ppo_trainer.yaml 实物核对，发现 rollout.mode 合法值是
  sync/async（colocate 不存在）、custom_reward_function 移到 reward. 之下 → 钉版本
R9 基座 ID 不存在（见维度 3）
R10 peft target_modules 列表=精确后缀，单字符串才是正则
R11 TRL 1.x API 漂移：DPOConfig/GRPOConfig 都删了 max_prompt_length；构造签名变了。
  教训：requirements 的 >= 下限今天装出来就是最新版，代码必须对着新 API 写
```

### 【B17】外部引用三连失实（引用前先打开实物看一条样本）

```
OptiBench 文档写 816 题，实测 605（linear-notable 342/nonlinear-notable 133/
  linear-table 80/nonlinear-table 50）
SearchBench 实为搜索谜题 benchmark（GPT-4 正确率 1.4%），与 OR 无关——笔误
NL4OPT 表格写 289，实测 245；MAMO/IndustryOR 与文档一致
结论固化成习惯：引用数据集前先打开实物看一条样本
```

---

## 维度 5 · 评测与 bad case

### 评测体系（指标怎么定的）

```
六指标（§5.1）：最优解命中率(gap<1%) / 约束满足率 / 平均迭代轮次(<3) /
  反思质量分(>3.5/5 人工口径) / 格式合规率 / 沙箱执行成功率
评估器解耦设计：dummy 后端用参考解包装成标准轨迹当假输出——
  「评估器对不对」和「模型好不好」两类问题解耦，服务器指标异常先排除评估器自身 bug
本地验证结果：dummy 后端六指标全通，100% 命中率证明的是链路正确而非模型能力（诚实口径）
```

### Bad case 卡（环境/链路级——已有的真实案例）

```
【A1】vrp_hard_003 评估失败 → 根因=B5 墙钟误杀 → 提 timeout → 解决（95%→100%）
【A2】grpo_train_trl 冒烟：模型乱码输出 → 沙箱 reward 如实给 -1（error_penalty 生效），
  frac_reward_zero_std=1 → 零优势 → loss=0。逻辑自洽且证明防线上线
【A3】nd_hard_004 课程退化（B6）——数据级 bad case 的代表
模型级 bad case 分类框架（⏳ 服务器实跑后填充，预注册观察计划）：
  □格式错误(JSON/代码块) □事实错误(谎报 objective——防作弊重算抓)
  □逻辑错误(约束漏类) □迭代不收敛(轮次>3)
```

---

## 维度 6 · 消融实验与原理追问

### 已完成的实验卡

```
【C1】VRP 计时探针（B1 的产物）：n=4:0.1/6:0.1/8:2.9/10,3:8.6s → 难度尺寸维持不变
【C2】三训练脚本 CPU 冒烟（微型随机模型技巧）：
  sft 8步3.2s RTM mask 正常 / dpo 4步7s margins=0.24 accuracies=1 /
  grpo 1步5s 乱码得-1 零优势 loss=0 逻辑自洽
  意义：把「代码接线对不对」与「训练效果好不好」解耦，服务器时间只花在后者
【C3】对照实验法实战：同输入喂真函数 vs 手抄内联版（B1 定位关键步骤）
```

### 消融设计（已设计，⏳ 服务器执行）

```
【D-设计】主线消融：base → +SFT → +DPO → +GRPO 四档，同一 16 题 test + 1408 外部池
  看四指标增量（命中率/约束满足/轮次/格式合规）
【D-设计】组件消融：移除反思分(权重0.1→0)看行为变化；RTM on/off 对 loss 曲线和
  最终命中率的影响；num_generations 8 vs 4 的组内方差与收敛速度
【D-设计】若被问"LoRA vs 全参怎么做"（混元原题，没做过也要会设计）：
  控制变量=同数据同轮次同评估器；扫 lr（全参 1e-5/2e-5，LoRA 1e-4/2e-4）；
  看 train/val loss 差（过拟合指标）+ 测试命中率 + 显存/时长成本表
```

### 论文对标（差异化加分）

```
GRPO: DeepSeek-Math 系列的组相对策略优化（组内均值当 baseline，省 value model）
RTM: 检索增强训练里的 Retrieved Token Masking 思想迁移到执行结果 masking
OptiBench/ReSocratic: arXiv:2407.09887（我们的 SFT 主粮与 held-out 池来源，已实地核验）
```

---

## 维度 7 · 复盘与规划

**如果重做会改的三件事**：

1. **第一天就装 CPU 版 torch 冒烟训练脚本**——这次三个脚本是"纸面代码"直到最后
   全面 review 才真实跑通，R1/R2/R4/R11 四个"训练必崩"全是那时候抓的。
   训练脚本的接线验证不应该排在上线前夜。
2. **所有外部引用（数据集 ID/规模/领域）立项当天逐一验实物**——本次被实锤四处
   （OptiBench 605≠816、SearchBench 领域不符、NL4OPT 289≠245、模型 ID 不存在），
   每一处都可能在服务器上变成半天排错。
3. **多轮 agent-loop 应该做成 v1 而不是遗留增强**——"执行反馈实时进上下文"是
   agentic 叙事的核心差异点，单轮版虽然支撑了全部奖励设计，但故事上限低一档。

**遗留事项**（面试话术："后续规划"素材）：R1/R2 stub 升级为独立脚本 /
verl 多轮 agent-loop / 外部池降级评估接入 / 反思分升 LLM-as-judge / SFT 规模按实跑回填。

---

## 维度 8 · 系统设计与工程落地

- **沙箱**：subprocess 双进程 + rlimit 三限(CPU秒/内存/文件大小) + 墙钟 + **按进程组击杀**
  （start_new_session=True 后 killpg——只 kill 子进程杀不死 ortools 线程池）。
  诚实定位：防训练事故级，非防黑客级；真上强度见 runbook docker/gVisor 建议。
- **防作弊三层**：① validator 只信原始决策变量独立重算（模型可谎报分数，重算骗不过）
  ② 目标值交叉核对自报值 ③ 错误分级惩罚（没代码 -1 / 执行报错 -0.5）。
  这就是"你的 reward hacking 防护"题的答案——本项目的 hacking 防护是**前置设计**
  （不可行清零 gap 分、谎报被抓），服务器实跑后预期会有真实案例补充。
- **RTM 实现**：completion 用 return_offsets_mapping 拿 token 字符区间，与
  `<execution_result>` span 求交集置 -100；prompt 整体 -100；首样本打印 mask 比例可追溯。

---

## 附：数字速查表（面试前背这页）

| 项 | 数 |
|:--|:--|
| pytest | 33 passed（本地全绿）|
| 自研题 | 80（4 领域×20；train 64/test 16）|
| SFT | 2064 条（ReSocratic 2000+自研 64）|
| DPO | 192 对（A/B/C 型 × 64）|
| GRPO | train 64 / test 16 |
| 评测池 | 1408 题未见题 |
| OptiBench 实测 | 605 题（文档写 816 ❌）|
| ReSocratic | 29164 条 ✓ |
| NL4OPT/MAMO-E/MAMO-C/IndustryOR | 245/652/211/100 |
| VRP 求解耗时 | n=10,K=3: 8.6s（曾被误诊为太慢）|
| 沙箱 | 60s 墙钟 / 1GB 内存 / CPU 65s / 进程组击杀 |
| LoRA | r64/α128/qkvo，可训参数 ~1% |
| 冒烟 | SFT 8 步 3.2s / DPO 4 步 7s / GRPO 1 步 5s |
| 训练硬件/时长 | ⏳ A800 80G×1，待回填 |
