# formal1 (C3 v1) 冻结代码归档

本目录保存 **formal1 正式对照实验采集期的冻结代码快照**，对应清单
`results/c3_freeze_manifest.json`（15 代码 + 6 参数，`version=1`）。

## 为什么存在这个目录

C3v3 针对性改进（六阶段）修改了 formal1 冻结清单中的 5 个代码文件，另加清单外的
报告生成器 `report_c3.py`。`heatinfer/` 已升级为 **C3v3 当前形态**（对应
`results/c3_freeze_manifest_v3.json`，18 代码 + 6 参数，`version=3`）。

为使 formal1 的负结果在 Core 内**仍然可复现、可哈希校验**，被取代的 6 个文件在覆盖前
原样归档于此。两套冻结 bundle 各自零失配，互不干扰。

## 归档清单（6 件）

| 文件 | 是否在 v1 冻结清单 | 被 v3 改动的内容 |
|---|---|---|
| `eval_c3.py` | 是 | `paired_bootstrap` 改 ratio-of-grand-means；补 `n_blocks_total` |
| `c3_policy.py` | 是 | `HORIZON_S` 30 → 12 |
| `run_c3.py` | 是 | `fixed_ms` 分支共享 `pause_quiet` → `fixed_thermal_pause` |
| `c3_calibrate_fg.py` | 是 | `running_seconds`/`running_tps`；首交互窗两侧样本差分；probe 就绪等待 |
| `freeze_c3.py` | 是 | `CODE_FILES` +1、`PROTOCOL_BY_VERSION`、`--protocol`、`v3_changes` |
| `report_c3.py` | 否（报告生成器） | 新增 `completeness_generic` + `--protocol` |

`_archive_index.json` 记录归档文件的 sha256 与未归档清单。

## 未归档的 10 件 v1 冻结代码

下列文件在 v1 与 v3 之间**逐字节未变**，仍位于 `heatinfer/`，不重复归档：

`c3_demand_table.py`、`c3_eval_transition.py`、`c3_fg_probe.sh`、`c3_fg_script.sh`、
`c3_state.py`、`c3_transition.py`、`eval_c3_calibration.py`、`gen_c3_protocol.py`、
`sampler.sh`、`test_c3_policy.py`

因此 **v1 清单 15 件 = 本目录 5 件 + `heatinfer/` 10 件**，可完整校验。

## 如何校验 formal1 冻结哈希

对 `c3_freeze_manifest.json` 的 `code_sha256` 逐项比对：清单内文件若存在于本目录则用
本目录版本，否则用 `heatinfer/` 版本。参数（`params_sha256`，6 件）与协议
`experiments/c3_protocol_v2.json`、需求表 `results/c3_demand_table_v1.json` 均未改动，
直接用 `results/` 与 `experiments/` 当前文件校验。

## 如何重跑 formal1 评价

`eval_c3.py` 的 v3 版在**默认口径下仍复现 formal1 的原始判定**吗？——不。v3 修正了
零吞吐整层排除缺陷，这是有意的统计修正（计划 C3v3 §1.1）。因此：

- 复现 **formal1 原始（含缺陷）判定**：须用本目录的 `eval_c3.py` + `c3_policy.py`
  （`HORIZON_S=30`）临时覆盖回 `heatinfer/`，或 `git checkout daf47c4 -- heatinfer/`。
- 复现 **formal1 修正口径判定**：直接用 `heatinfer/` 当前 v3 版，产物为
  `results/c3_formal1_corrected_eval.json`（完整 12 区组 −18.25%）与
  `results/c3_formal1_audit.json`（旧缺陷 +8.01% 仅 6/12 区组的复现）。

`report_c3.py` 的 v3 版**不带 `--protocol` 时沿用 formal1 专用叙事口径**，但统计走 v3
修正后的 `paired_bootstrap`，因此**不能逐字节重生成** `results/c3_report_formal1.md`。
该报告是「旧冻结代码生成的正文 + Phase 1.2 手工增补的修正节」混合体（计划 §1.2 要求
更新完整区组敏感性节，同时不变量要求保留历史报告）。实测差异：

| 重生成所用代码 | 与 `c3_report_formal1.md` 的 diff | 差异性质 |
|---|---|---|
| 本归档版（v1） | **21 行** | 全部集中在 Phase 1.2 手工增补的敏感性节与讨论节；正文其余逐字节一致，并复现旧缺陷值 `+0.0801` |
| `heatinfer/` 当前版（v3） | 25 行 | 上述 21 行增补差异 + 4 行统计口径差异（v3 保留全部层：`层=5`、平均差 `-0.281`；旧版排除零吞吐层：`层=3`、`-0.280`） |

手工增补内容不在任何版本的 `report_c3.py` 代码中，故无法由代码重生成；它是 Phase 1.2
的交付物本身。两个 formal1 CSV（逐轮 / 原始配对值）不含 bootstrap 统计量，**新旧代码
重生成均逐字节一致**（已实测）。

可逐字节复现的产物（Core 内实测 IDENTICAL）：`c3_eval_v3pilot.json`、
`c3_report_v3pilot.md`、`c3v3_pilot_summary.json`、`c3_formal1_audit.json`、
`c3_formal1_pause_analysis.json`、`c3_horizon_study.json`（除 `elapsed_s` 运行耗时字段）、
以及 formal1 / v3pilot 各自的两个 CSV。

## 共享运行时说明

`device.py`、`collector.py`、`freeze_c2.py`、`sampler.sh` 在 v1/v3 间未变。
`power_model.py`、`scheduler.py` 使用 **Core 精简版**，不含主仓的 BatteryPower 影子模式
与 BodyRC 双热容扩展（二者均未上线调度器，属被排除的中间探索）。C3 只依赖精简版已有的
`load_csv` / `load_npu_gears` / `PacedQnn` / `gfx_stats` / `Scheduler` 符号，故两套
bundle 在 Core 内均可运行。

## 数据

formal1 逐轮数据（`c3run_formal1*_round.json` / `_ticks.json`）已同步 eval 引用的
**77 轮 / 154 文件**，另补 **8 个 headroom 采集轮 / 16 文件**（`formal1_38/46/53/57/61/66/74`
与 `formal1r_00`）——这 8 轮未被 eval 采用，但属 Phase 4 分析（`c3_pause_analysis.py` /
`c3_horizon_study.py`，pattern `c3run_formal1*_headroom_ticks.json`）的原始依据，缺之则
两脚本在 Core 内只匹配 13 文件而非 21，无法复现 `925 拍 / 613 次预测触线 / 96.9% 虚报`
与 horizon 对比表。故 headroom ticks 共 **21 文件**齐全。

主仓另有 84 个预试与废弃重试文件（非 headroom 臂），按 Core 精简纪律不入库。
原始采样 CSV 位于 `data/`（.gitignore 忽略），`eval_c3` 只读 `results/` 的 round/ticks
json，故评价链路在 Core 内自足。

## Core 内实测验证结果

| 检查 | 结果 |
|---|---|
| v3 冻结清单 18 代码 + 6 参数 sha256 | 零失配 |
| v3 protocol / demand sha256 | OK |
| v1 冻结清单 15 代码（归档 5 + `heatinfer/` 10） | 零失配 |
| v1 参数 6 件 / protocol / demand | 零失配 / OK / OK |
| 22 模块 import（含 6 个 v3 新脚本） | 全 OK，`__file__` 确认来自 Core |
| `test_c3_policy.py` | 全部 PASS |
| `eval_c3 --stamp v3pilot` 重算 | 逐字节一致（+7.15% CI[+1.78%,+13.26%]、前台 0.2315pp、模型 P95 96.26ms） |
| `report_c3 --stamp v3pilot --protocol` | 报告与两个 CSV 逐字节一致 |
| `c3_report_v3` / `audit_c3_formal1` / `c3_pause_analysis` | 逐字节一致 |
| `c3_horizon_study` | 除 `elapsed_s` 外逐字节一致（49.5/48.5/46.6/25.6%） |
| 共享运行时 `power_model.py` / `scheduler.py` | 保持 Core 精简版，同步前后哈希未变 |

`c3_pause_analysis.py` 为本次同步新增（固化 Phase 4.1，原先由内联分析产出、无脚本，
属可复现性缺口）。其 `wasted` 默认沿用原口径：轮末 12 拍无后续样本、不可验证，按
「未触线」计入，故 594/613=96.9% 是**乐观上界**；`--strict` 给出仅计可验证拍的
582/613=94.9%。两口径均已实测，默认口径逐字节复现既有产物。