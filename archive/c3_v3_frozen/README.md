# C3 版本归档（最终收尾计划 §2）

本目录保存 C3 各冻结版本的**原样快照**，纯快照、不参与 `sys.path`、不被后续开发覆盖。
改动任何冻结代码之前先归档当前形态，保证旧行为可追溯。

## 三套版本

| 版本 | 位置 | 说明 |
| ---- | ---- | ---- |
| v1 (formal1) | `HeatInferCore/archive/c3_formal1_frozen/` | 历史负结果。主仓 `heatinfer/` 已升级为 v3，v1 冻结代码由 Core 归档承载（commit 75bca7b 已验证零失配）。主仓 `results/c3_freeze_manifest.json` 保留 v1 清单。 |
| v3 (C3v3) | `archive/c3_v3_frozen/`（本目录） | 75bca7b 的开发依据。31 文件按 SHA-256 与 `c3_freeze_manifest_v3.json` 零失配（18 代码 + 6 参数 + 需求表 v2 + 协议 v3_pilot + 清单 + 报告 + 3 辅助模块）。 |
| final | 待冻结 → `archive/c3_final_frozen/` | 本次收尾。冻结后用 `archive_c3_version.py` 同法归档。 |

## 归档校验

```bash
python3 -B heatinfer/archive_c3_version.py --version 3   # 重新快照并校验零失配
```

`_archive_index.json` 记录每个文件的 SHA-256、`verified_zero_mismatch`、
以及无清单参考的辅助模块当前哈希（`extra_unverified`）。

## 独立结果目录与命名纪律

- final 阶段全部产物写入 **`results/c3_final/`**，与历史 `results/` 隔离。
- 逐轮标签 `c3final_<phase>_<scene>_<temp>C_r<repeat>_<arm>`（见
  `experiments/c3_final_proposal.json` 的 96 个独立标签），不与 `c3run_*` 历史同名。
- final 清单/需求/报告独立命名：`c3_freeze_manifest_final.json`、
  `c3_demand_table_final.json`、`c3_report_final.md` 等。
- **禁止新产物覆盖历史同名文件**；C2 六参数不重拟合（沿用 v3 清单哈希）。

## 旧报告勘误索引

旧报告（`c3_report_formal1.md`、v3pilot 报告）**正文不改**，只在独立勘误索引
`results/c3_final_errata_index.json` 中追加条目，记录 final 阶段发现的口径修正、
受影响产物与修正后引用。索引随 final 进展增补，不回写历史文件。

## 共享运行时

`power_model.py` / `scheduler.py` / `online_rls.py` 在主仓为完整历史版（含电池影子
与 BodyRC 分支，均未上线调度器）。final 对 `scheduler.PacedQnn` 的改动仅限**新增
uptime 日志字段**（§2.2），不改预测/控制语义；改动前同样先归档当前形态。