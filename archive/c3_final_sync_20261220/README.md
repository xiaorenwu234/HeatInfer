# C3 final 同步归档 (2026-12-20)

本目录保存 C3 最终收尾计划 (P2 筛选, 冻结 stamp=p2f5) 同步进 Core 时的
两类特殊文件, 均**不参与 sys.path**, 纯快照:

## 1. PROTECT 共享运行时冻结形态 (scheduler.py / power_model.py)

p2f5 冻结清单 (results/c3_final/p2_freeze_manifest.json) 的 17 个代码文件
中包含主仓版 scheduler.py 与 power_model.py。按既有 PROTECT 纪律
(C3v3 入 Core 决策, commit 75bca7b): 共享运行时 power_model.py /
scheduler.py / online_rls.py 保持 Core 精简版, 严禁用主仓版反向覆盖
(主仓版含未上线的电池影子 BatteryPower / 双热容 BodyRC 分支, 且主仓
scheduler 顶层 import calibrate_body_rc, 反向覆盖会把未交付实验链带入
Core 并破坏既有管线)。

因此本次同步:
- Core heatinfer/scheduler.py、power_model.py **保持精简版不动**;
- 主仓 p2f5 冻结形态原样快照到本目录 (scheduler.py / power_model.py),
  哈希与 p2f5 清单一致, 冻结 bundle 在 Core 内完整可恢复;
- Core 内 `c3_final_freeze.py --verify` 对活体运行时恰有这 2 件已知
  PROTECT 偏差, 其余 21 件 (15 代码 + 6 证据) 零失配。

功能等价证据 (final 链实际依赖面):
- final 链只用 `PacedQnn(fast_loop=False)` 与 `power_model.load_csv`;
  PacedQnn 类体 Core 精简版与主仓版**逐字节一致** (2628 字符);
- power_model 差异仅为电池列解析 (bts/bstatus/bplug/bci) 与
  BatteryPower 类; final 链 `col.start(interval=1, battery=False)`
  不产生电池列, 该分支不被触达;
- final 链对 body_rc/BodyRC/BatteryPower/charge_model 零引用
  (grep 全链验证)。

## 2. fg 脚本版本共存 (c3_fg_script.sh.pre_final_core)

heatinfer/c3_fg_script.sh 活体已升级为主仓 final 版 (f5a 修复: 超出请求
时长 DUR 的事件不执行, 防 read/burst 末块 overshoot 致主机 wait 超时
与动作完成率虚高)。注意: formal1/v3 冻结清单**均哈希 fg_script**,
主仓在 f5a 修复时活体已偏离 v3 冻结形态 (既有勘误, 非本次同步引入);
本次同步使 Core 与主仓活体一致, 并同步补齐两套历史归档:
- archive/c3_v1_frozen/heatinfer/c3_fg_script.sh (formal1 冻结形态)
- archive/c3_v3_frozen/heatinfer/c3_fg_script.sh (v3 冻结形态)

四套 bundle 在 Core 内按「活体 + 归档补全」口径均零失配:
formal1 15件 / v3 18件 / p2f5 23件 / c2 19件。本目录的
.pre_final_core 快照与 v3 冻结形态哈希一致 (同步前 Core 活体即 v3 版),
仅作同步来源追溯。

## 复现口径

Core 内重跑 P2 批量: `python3 -B heatinfer/run_c3_p2_batch.py --stamp <new>`
(活体精简运行时, 功能等价); 若需 p2f5 哈希零失配的严格复现, 将本目录
scheduler.py / power_model.py 临时置入 heatinfer/ (并补 calibrate_body_rc
依赖) 后 `c3_final_freeze.py --verify`, 用毕还原 —— 不建议在交付仓常驻。
原始采样 CSV 在主仓 data/ (Core .gitignore 忽略 data/), 逐轮报告内
sampler_csv 字段指向主仓路径。