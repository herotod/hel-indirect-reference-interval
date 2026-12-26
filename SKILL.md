---
name: hel-indirect-reference-interval
display_name: HEL间接法构建参考区间
display_name_en: HEL Indirect Reference Interval Construction
description: |
  使用 HEL（Haar-space Envelope-checked γ-Likelihood，Haar 空间包络校验 γ-似然）算法从真实世界临床检验数据（.xlsx / .csv）建立稳健间接法参考区间并输出零 Bootstrap 解析置信区间与可解释 Grade A/B/C 可靠性评级。
  适用于未知病理污染比例（0%–60%）与未知偏态分布的检验项目，自动完成数据清洗、可选去重、Cohen's d 性别分区检验、可选科室分层（全院原始/去重/体检中心/门诊/病区/ICU与急诊/产科）、条件双翼去卷积与 γ-散度污染剖面估计、同伦路径 Warwick-Jones AMSE 选择、Sandwich 解析方差与总不确定区间（TUI）、四维非对称临床可靠性门控（LRL/URL 独立评级 A/B/C）及诊断图表与 Excel 报表导出。
  当用户提出「HEL间接法构建参考区间」「HEL算法」「间接法参考区间」「未知病理污染参考区间」「零Bootstrap参考区间」「Gamma散度参考区间」「Grade A/B/C可靠性评级」「indirect reference interval」「Haar-space envelope-checked gamma-likelihood」，或提供含结果/性别/年龄/时间/科室列的检验数据并要求稳健参考区间建模时，应使用本技能。
description_zh: >
  基于 HEL 算法从真实世界 LIS 检验数据构建抗未知重度病理污染的间接法参考区间：
  零 Bootstrap 解析 Sandwich 置信区间、条件双翼去卷积、同伦路径选择与 LRL/URL 独立 Grade A/B/C 可解释可靠性评级，输出 Excel 报表与四联诊断图。
description_en: >
  Build robust indirect reference intervals from real-world laboratory data under unknown pathological contamination
  using the zero-bootstrap HEL (Haar-space envelope-checked gamma-likelihood) algorithm, complete with analytical
  sandwich CIs, total uncertainty intervals (TUI), and limit-specific Grade A/B/C clinical reliability certificates.
category: medical-analytics
version: 1.0.0
usage:
  - "python3 scripts/analyze_hel.py --input <数据文件或目录> --output <输出目录>"
  - "python3 scripts/analyze_hel.py --input WBC.xlsx --output ./hel_out --age-min 18 --age-max 60 --ref-lrl 3.5 --ref-url 9.5 --stratify-dept --save-pdf"
---

# HEL间接法构建参考区间

## 用途

使用 **HEL（Haar-space Envelope-checked γ-Likelihood）** 算法，从真实世界检验科 LIS 导出数据（`.xlsx` / `.csv`）稳健估计 **95%（或自定义 `1-α`）间接法参考区间**，并在**完全不知道病理污染比例与形状**、**无需耗时 Bootstrap** 的前提下，同时输出每个参考限（LRL、URL）的解析 95% 置信区间（CI）、总不确定区间（TUI）和可解释的 **Grade A / B / C 临床可靠性评级**。

作者：**Haihong He**（南方医科大学深圳医院检验科，herotod83@smu.edu.cn）

## 何时使用

**适用场景：**
- 从常规 LIS 检验数据（如 `WBC`、`NEUT#`、`MCV`、生化/免疫项目）建立或验证间接法参考区间
- 数据中存在未知比例（最高约 40%–60%）的单侧/双侧/重尾/多峰病理污染
- 需要快速（亚秒至数秒）输出解析置信区间与**上下限独立可靠性分级（Grade A/B/C）**，避免将住院/ICU/小样本高偏倚限值误用于临床
- 需要按体检中心、门诊、病区/住院、ICU/急诊、产科等科室亚组评估参考区间与直接法标准限值的偏倚比（Bias Ratio, BR）

**不适用场景：**
- 仅对已知纯健康人群直接计算样本百分位数（CLSI EP28-A3c 直接法）
- 存在明显中心窄峰病理污染（S6）或极端病理主峰替代（S9）且未先进行临床分层/诊断剔除
- 包含零或负值的检测项目（需先在预处理中平移或改造对数变换）

## 快速开始

```bash
# 0) 安装依赖（Python >= 3.9）
pip install -r requirements.txt

# 1) 运行内置数学与合成抗污染自检（无需外部数据）
python3 scripts/hel_core.py

# 2) 分析单个 Excel/CSV 文件（自动识别中英文列名，按 Cohen's d 检查性别分区）
python3 scripts/analyze_hel.py \
  --input /path/to/WBC.xlsx \
  --output ./hel_results \
  --age-min 18 --age-max 60

# 3) 完整临床亚组分层 + 直接法标准对比（BR 值与异常率）+ 导出可编辑矢量 PDF
python3 scripts/analyze_hel.py \
  --input /path/to/WBC.xlsx \
  --output ./hel_results \
  --age-min 18 --age-max 60 \
  --ref-lrl 3.5 --ref-url 9.5 \
  --stratify-dept \
  --save-pdf

# 4) 批量分析目录下的全部 .xlsx / .csv 文件
python3 scripts/analyze_hel.py \
  --input /path/to/lab_data_dir \
  --output ./hel_batch_results
```

> 无图形界面或 macOS 沙盒环境下建议设置 `MPLCONFIGDIR=/tmp/mpl`（脚本已内置 `Agg` 后端，不会弹窗阻塞）。

## 工作流

1. **数据读取与清洗**：自动识别单个文件或目录中的 `.xlsx`/`.csv`，自动匹配中英文列名（见下表），将结果转为数值并仅保留有限正值（`> 0`）；如指定 `--age-min`/`--age-max`，自动解析年龄（如 `52岁`、`36Y`、`6月`→`0.5`）并筛选。
2. **可选去重与科室分层**：
   - `--dedup earliest`：按病人 ID 与测定时间保留每例患者最早一次检测结果。
   - `--stratify-dept`：存在科室列时自动构建 7 个亚组：`All_Raw`、`All_Dedup`、`HealthCheck`、`Outpatient`、`Inpatient`、`ICU_ED`、`Obstetrics`。
3. **性别差异检验（可选）**：当存在性别列且 `--partition-sex auto`（默认）时，计算男/女中位数与 **Cohen's d**；仅当 `|d| ≥ --cohen-d-threshold`（默认 `0.20`）时自动按男女拆组建模，避免大样本 p 值过度分区。
4. **HEL 零 Bootstrap 建模**：
   - 在 Haar 对数空间 `U = ln(X)` 压缩唯一值支持点；
   - 在 pilot `γ = 0.50` 下于纯净核心模型 `C`（3 参数）与双翼去卷积模型 `C+RL`（9 参数）之间进行简约模型选择；
   - 沿同伦路径 `Γ = [0.25, 0.35, 0.50, 0.65, 0.85, 1.05, 1.25]` 最小化尺度不变 `γ`-散度（解析剖面化未知污染比例 `π̂_tot`），并用 Warwick–Jones AMSE 准则自动选择最优 `γ*`；
   - 计算全参数 Sandwich 协方差与 Delta 方法标准误，得到 95% 解析 CI 与总不确定区间 `TUI`。
5. **四维非对称临床可靠性门控（Grade A / B / C）**：分别对 **LRL** 和 **URL** 执行层次最差原则评级（**Grade A** 直接采纳、**Grade B** 定向复核、**Grade C** 主动拒绝），完整公式与阈值表见 [`references/algorithm_and_grading.md`](./references/algorithm_and_grading.md)。
6. **报表与诊断图导出**：写出着色 Excel 汇总表、CSV、JSON 与四联诊断图（PNG，可选矢量 PDF）。

## 数据格式（自动识别列名）

| 标准字段 | 可自动识别的常见列名 | 手动指定参数 |
| --- | --- | --- |
| 检验结果（必填） | `结果` / `result` / `value` / `检验结果` / `测定值` | `--value-col` |
| 性别（可选） | `性别` / `gender` / `sex` | `--sex-col` |
| 年龄（可选） | `年龄` / `age` | `--age-col` |
| 测定时间（可选） | `测定时间` / `date` / `datetime` / `日期` / `时间` | `--date-col` |
| 病人 ID（可选） | `病人ID` / `patient_id` / `pid` / `id` / `病历号` | `--id-col` |
| 送检科室（可选） | `送检科室` / `科室` / `department` / `dept` | `--dept-col` |

## 关键参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--input` | （必填） | 单个 `.xlsx`/`.csv` 文件或包含多个数据文件的目录 |
| `--output` | `./hel_results` | 输出目录 |
| `--alpha` | `0.05` | 双侧显著性水平（默认估算 2.5th–97.5th 参考区间） |
| `--age-min` / `--age-max` | 不限制 | 成人/儿童等年龄范围筛选（闭区间） |
| `--dedup` | `none` | `none` 或 `earliest`（按病人 ID 取最早记录） |
| `--partition-sex` | `auto` | `auto`（按 Cohen's d 判定）、`always`、`never` |
| `--cohen-d-threshold` | `0.20` | 性别分区效应量阈值 |
| `--stratify-dept` | 关闭 | 启用 7 临床亚组分层分析 |
| `--ref-lrl` / `--ref-url` | 无 | 可选直接法参考限，用于计算有符号 `BR_LRL`/`BR_URL` 与异常占比 |
| `--save-pdf` | 关闭 | 额外保存可编辑 TrueType 矢量 PDF（`fonttype=42`） |

## 输出文件

| 文件 | 说明 |
| --- | --- |
| `HEL_Reference_Intervals_Summary.xlsx` | 含 `HEL_RIs_Summary`（自动按 A 绿 / B 黄 / C 红着色）、`Sex_Partition_Check` 与 `Homotopy_Paths` 三个工作表 |
| `HEL_Reference_Intervals_Summary.csv` | 平面 CSV 结果表，便于下游 R/Python 汇总 |
| `HEL_Results.json` | 完整结构化结果（含上下限评级原因 `reasons_lrl` / `reasons_url`） |
| `HEL_Diagnostic_<项目>_<亚组>.png`（`.pdf`） | 四联诊断图：**(A)** 混合分布与核心/双翼拟合、**(B)** γ 同伦路径与 γ*、**(C)** 后验健康概率曲线与 BCI 区间、**(D)** Grade A/B/C 四维可靠性评分卡 |

## 验证步骤

运行后建议依次检查：
1. 终端退出码为 `0` 且打印各亚组 `LRL–URL`、`pi0`、`G=LRL/URL` 与耗时；
2. 打开 `HEL_Reference_Intervals_Summary.xlsx` 核查 `grade_lrl`/`grade_url` 及对应 `reasons_*` 字段（如小样本 ICU/急诊应出现高 `PBR` 触发的 Grade C）；
3. 抽检至少一张 `HEL_Diagnostic_*.png`，确认拟合核心峰与直方图主峰贴合、后验健康概率曲线平滑且无文字遮挡。

## 延伸阅读

- [`references/algorithm_and_grading.md`](./references/algorithm_and_grading.md)：HEL 完整数学公式推导、Grade A/B/C 精确判据表、模拟/外部/真实世界验证摘要与故障排查。
- [`scripts/hel_core.py`](./scripts/hel_core.py)：可独立 `import` 的纯统计核心（`from hel_core import fit_hel`）。
- [`scripts/analyze_hel.py`](./scripts/analyze_hel.py)：生产级命令行入口脚本。
