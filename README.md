# budget-consistent-graph-evaluation
This is the reproducibility artifact for the manuscript.
It contains only the code and derived results needed to re-derive every number,
table, check and figure. Raw datasets are **not** included (public, ~593 MB);
see `data/README.md` for download instructions.

 ```bash
 python code/tools/final_check.py    # expected: 21 checks passed / 0 issues
 bash reproduce.sh               # re-derive tables, statistics and figures
 ```

本包含复现论文全部数字、表格、检查项与插图所需的**必要**代码与数据。
**不含**数据集（约 593 MB）、模型权重。

---

## 1. 目录结构

```
code/
  pipeline/              被测流水线的训练代码
    dcmix/              重写的采样器实现（M1–M4）
    layers/ models/ utils/
  tools/                分析、审计、检查、绘图脚本
    final_check.py         一致性检查（正文数字/表/图/参考文献）
    paper_tables.py        正文各表的生成
    meta_c4.py           合并量与随机效应
    analysis_unit.py       推断单位对比
    audit_main480.py       480 次授予数审计
    audit_bpp*.py          预算实验组与非劣对照
    recompute_t9*.py       外部验证逐格复算
    probe_rho.py          预算校准盲性探针
    lr_pilot_report.py      学习率未透传的归因
    power_curve.py        功效曲线
    analyze_factorial.py    决策
    analyze_dose_scan.py    剂量扫描
    analyze_graphmix_lam.py  第二条流水线
    make_figs_bw.py        图打印
    paper_fig_bw.py        图打印
  scripts/              启动脚本
results/
  ab/                  主实验：逐格报告（.json）、生成表（.md）、逐次运行日志（.log）
    preregistration.md     预注册
  external_orig/         外部验证：逐格报告（.json）
  factorial/            决策汇总（.csv）
  splits/              少样本划分的指纹（.json）
```

## 2. 环境

* Python 3.9，PyTorch 1.x + PyTorch Geometric（版本见 `code/pipeline/` 头部注释）
* 分析脚本只依赖标准库（`json`、`csv`、`math`、`statistics`）
* 作图需 `matplotlib` 与一款 CJK 衬线字体（Noto Serif CJK SC 或宋体）
* 复现论文数字不需要 GPU；重跑实验需单卡 GPU

## 3. 复现步骤

```bash
cd artifact
pip install matplotlib          # 仅作图需要

# (1) 一致性检查：逐项核对正文、表、图、文献
python code/tools/final_check.py

# (2) 重新生成正文各表
python code/tools/paper_tables.py

# (3) 重新计算关键统计量
python code/tools/meta_c4.py
python code/tools/analysis_unit.py
python code/tools/audit_main480.py
python code/tools/recompute_t9.py

# (4) 重绘插图
python code/tools/make_figs_bw.py  --outdir paper/zh/fig_new
python code/tools/paper_fig_bw.py  --out-dir paper/zh/fig_new
```

> 若脚本以 `results/...` 相对路径读取，请在 **包根目录** 下运行。

## 4. 数据与结果说明

* `results/ab/<cell>_report.json` 是**派生报告**，由逐次运行日志汇总得到，
  含每个实验格的逐种子配对差、种子级区间、授予数审计结果。
* `results/ab/<cell>/*.log` 是**逐次运行日志**，每次运行打印物化授予数与学习率断言。
* 本包收录 **235 个**结果文件与日志；服务器上另有完整的 1400 余次运行日志归档，
  因体积原因未纳入，审稿需要可提供。
* `results/ab/preregistration.md` 含冻结日期，其条款禁止用后续数据改写判定规则。

## 5. 需要 GPU 重跑才能使用的脚本

以下脚本不参与论文数字的直接复算，需先用 `code/scripts/` 中的启动脚本重跑实验：

| 脚本 | 需要的输入 | 生成方式 |
|---|---|---|
| `code/tools/analyze_factorial.py` | `results/factorial/results.csv`（含 `dataset,seed,cell,micro` 列） | `python code/tools/run_factorial.py` |
| `code/tools/analyze_dose_scan.py` | `results/dose_scan/*.json` | `python code/tools/run_dose_scan.py` |
| `code/tools/analyze_graphmix_lam.py` | `results/graphmix/results_lam_*.csv` | 第二条流水线的启动脚本 |
| `code/tools/recompute_t9.py` | `x.tgz`（已附） | 直接运行 |


## 6. 第三方代码与引用

`code/pipeline/` 中的训练代码来自已发表的 MDGMIX（ICML 2026，见正文参考文献），不在本仓库的 MIT 授权范围内；本仓库新增的是 `code/pipeline/dcmix/`（重写的采样器）、`code/tools/`、`code/scripts/` 与 `results/`。

* 来源、许可证与修改清单见 **`NOTICE.md`**
* 若你需要从原始仓库获取该部分代码：`bash code/scripts/fetch_upstream.sh <上游URL> <commit>`
* 复算论文全部数字**不需要**训练代码，只需 `results/` 与 `code/tools/`

若使用本仓库的协议或结果，请引用本文；若重跑训练，请同时引用上游 MDGMIX 论文。
