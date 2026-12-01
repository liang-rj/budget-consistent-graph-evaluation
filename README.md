# budget-consistent-graph-evaluation
本包只包含两类东西：
1. **原始日志**：每次运行一份 `.log`，含配置、授予数审计、逐种子精度、耗时与峰值内存；
2. **被测代码**：`code/pipeline/`（流水线与重写采样器 `dcmix/`）。
论文中的所有数字都可以由这些日志重新算出。

## 1. 日志位置

```
unzip results_logs.zip        # 解包后生成 results/ab/<实验格>/*.log
results/ab/<实验格>/ab_<数据集>_<实验臂>_s<种子>.log
results/ab/<实验格>/<实验格>_<数据集>_<实验臂>_s<种子>.log
results/ab/lrpilot_P{1,2,3}/*.log       # 学习率试点
results/ab/archive/*.log                   # 早期快照
x.tgz                                      # 外部验证逐格报告（解包后为 x/*.json）
```

| 实验格                          | 数据集      | 说明                           |
| ------------------------------- | ----------- | ------------------------------ |
| `L`                             | Cora        | B=20，拆分 10:10               |
| `H`                             | Cora        | B=40，拆分 30:10               |
| `cora3s_L` / `cora3s_H`         | Cora 3-shot | 3-shot 对照                    |
| `citeseer1s_L` / `citeseer1s_H` | Citeseer    | 另一数据集                     |
| `cora1s_B100a` / `cora1s_B100b` | Cora        | B=100，拆分 50:50 / 75:25      |
| `L_gtbool` / `H_gtbool`         | Cora        | 门控掩码消融（不进主判据）     |
| `lrpilot_P1/P2/P3`              | Cora        | 学习率未透传的归因             |

## 2. 日志内容

```text
Namespace(...)                       # 第一行：本次运行的完整配置
[dcmix] audit  : {'n_pairs':20, ...}   # 构造层 B'：n_pairs、per_domain_intra、n_skipped_pairs
[dcmix] report : {... 'n_subgraphs': 20 ...}  # 消费层 B''：n_subgraphs
Average Micro:46.70±8.60              # 本次运行的精度（微平均，百分数）
Macro:44.99±8.60                     # 宏平均
Elapsed(s):517.8                      # 耗时
PeakMem(MB):142.8                     # 峰值内存
```

* **授予量断言**：`audit.n_pairs`（及 `report.n_subgraphs`）应等于该格的 `total_intra + total_inter`；
* **配对差值**：同格同种子的 `dcmix` 与 `upstream` 两份日志的 `Average Micro` 之差；
* **推断单位**：一次运行只给一个 `Average Micro`。

## 3. 重跑实验

```bash
cd code
bash scripts/run_phaseC.sh        # 主网格
bash scripts/run_G3_gtbool.sh     # 门控消融
bash scripts/run_lr_pilot.sh      # 学习率试点
bash scripts/run_external.sh      # 外部验证
```

每轮运行都会在日志中打印授予量审计；不满足断言即判该次运行无效。

## 4. 上游流水线代码

评测的跨域图混合流水线来自已发表工作（见正文参考文献）。按其论文给出的地址获取后放入 `code/pipeline/` 即可直接运行本仓库的 `dcmix/`。
本仓库只包含本文新增的 `code/pipeline/dcmix/`（重写的采样器）、原始日志 `results/` 与数据集说明。

