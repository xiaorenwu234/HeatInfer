# C3 正式对照统计报告 — formal1

- 轮数=77  区组=13  交互区组=7
- bootstrap: 场景×温度等权, 层内完整区组有放回 10000 次, 共用索引, seed=20261218; 双侧 2.5/97.5, 单侧上界 95。
- 每层仅 3 组, 区间仅供该设备工程判定; 缺失严重或区间过宽记证据不足。

## 判定顺序 (§4.3)

### 1 前台质量 (交互区组 headroom vs fg_only / m3)
- headroom_vs_fg_only: 增量均值=-0.138pp  单侧95%上界=-0.079pp  ≤1pp=PASS  区组=7
- headroom_vs_m3: 增量均值=0.017pp  单侧95%上界=0.064pp  ≤1pp=PASS  区组=7

### 2 主假设 (headroom vs m3 吞吐)
- 平均比值减一=-0.2799  ≥10%=FAIL
- 配对增益双侧95%=[-1.128, -0.082]  下界>0=FAIL
- 比值区间=[-0.336, -0.171]

### 3 工程比较 (headroom vs current/fixed10/fixed20)
- vs current: 吞吐增益=-3.241  区间=[-3.808, -2.576]  卡顿增量上界=0.125pp  非劣且增益>0=NO
- vs fixed10: 吞吐增益=-26.662  区间=[-27.165, -26.041]  卡顿增量上界=0.030pp  非劣且增益>0=NO
- vs fixed20: 吞吐增益=-19.730  区间=[-20.038, -19.428]  卡顿增量上界=0.105pp  非劣且增益>0=NO

### 4 实时可用性 (动态臂)
- 模型 P95 max=121.28ms (≤100 FAIL)
- 整拍计算+通信 P95 max=1.422s (<4 PASS)
- 超时率 max=0.0000 (<1% PASS)
- 拍间隔 P95 max=6.030s (仅诊断)

## 数据完整性与讨论

- 协议 formal 区组=18 (read 6 / burst 6 / cpu_ui 6), 每区组 6 臂, 全量 108 轮。
- **完整区组 (6 臂)=12**: formal_burst_06, formal_burst_07, formal_burst_08, formal_burst_09, formal_burst_10, formal_burst_11, formal_read_00, formal_read_01, formal_read_02, formal_read_03, formal_read_04, formal_read_05。
- **部分区组** formal_cpu_ui_12: 5/6 臂, 缺 ['current']。
- **缺失区组** (5): formal_cpu_ui_13, formal_cpu_ui_14, formal_cpu_ui_15, formal_cpu_ui_16, formal_cpu_ui_17。

### 完整区组敏感性 (仅 6 臂完整区组, 修正口径 bootstrap)

**修正说明 (C3v3 Phase 1)**: 旧版 paired_bootstrap ratio=True 时 b=0 → val=None → valid_layers 排除整层,
导致 40.6°C 两个温度层全丢, +8.01% 仅基于 6/12 低温区组。修正后采用 ratio-of-grand-means
(先层内平均各臂 tps, 再汇总求比值减一), 保留全部 12 完整区组 (4 层)。

- 主假设比值减一 (修正): 均值=-0.1825 双侧95%=[-0.3608, +0.1326] 区组=12 层=4
- 主假设绝对差: 均值=-0.436 tok/s 双侧95%=[-1.080, +0.227]
- 前台 headroom−fg_only 卡顿增量上界95=0.138pp (≤1pp PASS, 区组=6)
- 前台 headroom−m3 卡顿增量上界95=0.189pp (≤1pp PASS, 区组=6)
- 旧版缺陷复现: +0.0801 仅 6 区组 (2 低温层), 高温层全丢→正结果被人为放大
- 详见: results/c3_formal1_audit.json, results/c3_formal1_corrected_eval.json

### 讨论

- **负结果 (主假设不成立)**: 无论含部分 cpu_ui_12 的汇总口径还是仅完整 read+burst 区组, headroom 相对 m3 的吞吐增益均未达到 ≥10% 且配对增益 95% 下界>0 的判据。完整 12 区组修正口径 -18.25% CI[-36.08%, +13.26%] (旧版 +8.01% 仅 6 低温区组, 统计缺陷已修正); 汇总口径被部分 cpu_ui_12 拉低 (该区组 headroom 热保护暂停率≈97.7%→tps=0, m3=1.318)。结论: 允许 CPU 降档的 headroom 策略未能在前台流畅约束下带来显著的后台吞吐增益。
- **机制**: headroom 仅 g10 可用 (需求表 usable=[10]); quiet 越过 41.11°C cap 转档阈值后 cap 58.72→51.74 (H 6.98→0), 叠加 predicted_touch_redline 使大部分控制期暂停 (挡位大段 −1), 累计 token 仅前期短暂增长后持平。read/burst 代表轨迹已实证。
- **前台质量门槛 PASS**: headroom 相对 fg_only/m3 的卡顿增量单侧95%上界均≤1pp (0.5/1/2pp 敏感性均 PASS), 即允许降档未恶化前台流畅。
- **工程比较 NO**: headroom 吞吐低于 current/fixed10/fixed20 (增益为负), 不满足非劣且增益>0; 原调度器 (current) 与固定高挡吞吐更高。
- **实时可用性**: 整拍计算+通信 P95≈1.42s<4s PASS, 超时率 0%<1% PASS; 但模型 P95 max≈121ms>100ms FAIL (多轮 burst/read 亦≈110ms, 非仅 cpu_ui), 属单拍模型计算偶发超阈, 整拍 4s 预算仍宽裕。
- **cpu_ui 限制 (实验未完成)**: cpu_ui 场景 NPU 臂在冻结 c3_fg_script.sh 的 `input swipe` (Java app_process) 于 NPU 推理+4 核 CPU 负载下偶发饿死挂起(远程脚本 mid-run 停滞, 主机 fg_script.wait(30) 超时); fg_only (无 NPU) 可完成。设备重启 (清除 6 天 uptime 的 adb/USB 退化) 后仅 cpu_ui_12 凑齐 5/6 臂(缺 current, 含 2 次热保护 hard_limit 停载), cpu_ui_13–17 未能完成。按计划 §3.3 未完成配对单列, 不改冻结代码/刺激; 前台门槛以完整 burst 交互区组为主评估。负结果已由完整 read+burst 72 轮充分确立。
- **失败清单不可删**: 含 round20 合作停载 (powerserve_early_exit) 与 3 次热保护 hard_limit 停载 (burst_10/cpu_ui_12 fixed10/fixed20), 均保留原记录。

## 卡顿界限敏感性 (交互区组 headroom vs fg_only / m3)

| 参照 | 上界95 (pp) | ≤0.5pp | ≤1pp | ≤2pp |
|---|---|---|---|---|
| fg_only | -0.079 | PASS | PASS | PASS |
| m3 | 0.064 | PASS | PASS | PASS |

## 全部原始配对值

### 主假设: headroom/m3 吞吐比值减一 (全18区组)

- 平均差=-0.280  双侧95%=[-0.336, -0.171]  单侧95%上界=-0.223  区组=13  层=3
- 分层 (scene, init_temp): burst@40.0: n=3 mean=-0.003; cpu_ui@40.0: n=1 mean=-1.000; read@40.0: n=3 mean=0.163

| 区组 | 层 | arm_a | arm_b | 值 | 绝对差 |
|---|---|---|---|---|---|
| formal_read_00 | read@40.0 | 5.253 | 5.255 | -0.0004 | -0.0020 |
| formal_read_01 | read@40.6 | 1.318 | 0.000 | — | 1.3180 |
| formal_read_02 | read@40.0 | 3.907 | 2.622 | 0.4901 | 1.2850 |
| formal_read_03 | read@40.6 | 1.270 | 3.910 | -0.6752 | -2.6400 |
| formal_read_04 | read@40.0 | 3.909 | 3.908 | 0.0003 | 0.0010 |
| formal_read_05 | read@40.6 | 0.000 | 3.909 | -1.0000 | -3.9090 |
| formal_burst_06 | burst@40.0 | 2.606 | 2.628 | -0.0084 | -0.0220 |
| formal_burst_07 | burst@40.6 | 0.000 | 0.000 | — | 0.0000 |
| formal_burst_08 | burst@40.0 | 2.571 | 2.563 | 0.0031 | 0.0080 |
| formal_burst_09 | burst@40.6 | 0.000 | 1.261 | -1.0000 | -1.2610 |
| formal_burst_10 | burst@40.0 | 2.608 | 2.618 | -0.0038 | -0.0100 |
| formal_burst_11 | burst@40.6 | 0.000 | 0.000 | — | 0.0000 |
| formal_cpu_ui_12 | cpu_ui@40.0 | 0.000 | 1.318 | -1.0000 | -1.3180 |

### 主假设: headroom−m3 吞吐绝对差 (全18区组)

- 平均差=-0.612 tok/s  双侧95%=[-1.128, -0.082]  单侧95%上界=-0.177  区组=13  层=5
- 分层 (scene, init_temp): burst@40.0: n=3 mean=-0.008; burst@40.6: n=3 mean=-0.420; cpu_ui@40.0: n=1 mean=-1.318; read@40.0: n=3 mean=0.428; read@40.6: n=3 mean=-1.744

| 区组 | 层 | arm_a | arm_b | 值 | 绝对差 |
|---|---|---|---|---|---|
| formal_read_00 | read@40.0 | 5.253 | 5.255 | -0.0020 | -0.0020 |
| formal_read_01 | read@40.6 | 1.318 | 0.000 | 1.3180 | 1.3180 |
| formal_read_02 | read@40.0 | 3.907 | 2.622 | 1.2850 | 1.2850 |
| formal_read_03 | read@40.6 | 1.270 | 3.910 | -2.6400 | -2.6400 |
| formal_read_04 | read@40.0 | 3.909 | 3.908 | 0.0010 | 0.0010 |
| formal_read_05 | read@40.6 | 0.000 | 3.909 | -3.9090 | -3.9090 |
| formal_burst_06 | burst@40.0 | 2.606 | 2.628 | -0.0220 | -0.0220 |
| formal_burst_07 | burst@40.6 | 0.000 | 0.000 | 0.0000 | 0.0000 |
| formal_burst_08 | burst@40.0 | 2.571 | 2.563 | 0.0080 | 0.0080 |
| formal_burst_09 | burst@40.6 | 0.000 | 1.261 | -1.2610 | -1.2610 |
| formal_burst_10 | burst@40.0 | 2.608 | 2.618 | -0.0100 | -0.0100 |
| formal_burst_11 | burst@40.6 | 0.000 | 0.000 | 0.0000 | 0.0000 |
| formal_cpu_ui_12 | cpu_ui@40.0 | 0.000 | 1.318 | -1.3180 | -1.3180 |

### 前台: headroom−m3 卡顿增量 (交互区组)

- 平均差=0.017 pp  双侧95%=[-0.035, 0.076]  单侧95%上界=0.064  区组=7  层=3
- 分层 (scene, init_temp): burst@40.0: n=3 mean=0.098; burst@40.6: n=3 mean=0.139; cpu_ui@40.0: n=1 mean=-0.187

| 区组 | 层 | arm_a | arm_b | 值 | 绝对差 |
|---|---|---|---|---|---|
| formal_burst_06 | burst@40.0 | 1.909 | 1.634 | 0.2750 | 0.2750 |
| formal_burst_07 | burst@40.6 | 1.889 | 1.666 | 0.2230 | 0.2230 |
| formal_burst_08 | burst@40.0 | 1.613 | 1.624 | -0.0110 | -0.0110 |
| formal_burst_09 | burst@40.6 | 1.731 | 1.580 | 0.1510 | 0.1510 |
| formal_burst_10 | burst@40.0 | 1.686 | 1.656 | 0.0300 | 0.0300 |
| formal_burst_11 | burst@40.6 | 1.937 | 1.894 | 0.0430 | 0.0430 |
| formal_cpu_ui_12 | cpu_ui@40.0 | 0.969 | 1.156 | -0.1870 | -0.1870 |

### 前台: headroom−fg_only 卡顿增量 (交互区组)

- 平均差=-0.138 pp  双侧95%=[-0.204, -0.071]  单侧95%上界=-0.079  区组=7  层=3
- 分层 (scene, init_temp): burst@40.0: n=3 mean=-0.008; burst@40.6: n=3 mean=0.109; cpu_ui@40.0: n=1 mean=-0.513

| 区组 | 层 | arm_a | arm_b | 值 | 绝对差 |
|---|---|---|---|---|---|
| formal_burst_06 | burst@40.0 | 1.909 | 2.109 | -0.2000 | -0.2000 |
| formal_burst_07 | burst@40.6 | 1.889 | 1.814 | 0.0750 | 0.0750 |
| formal_burst_08 | burst@40.0 | 1.613 | 1.599 | 0.0140 | 0.0140 |
| formal_burst_09 | burst@40.6 | 1.731 | 1.488 | 0.2430 | 0.2430 |
| formal_burst_10 | burst@40.0 | 1.686 | 1.525 | 0.1610 | 0.1610 |
| formal_burst_11 | burst@40.6 | 1.937 | 1.929 | 0.0080 | 0.0080 |
| formal_cpu_ui_12 | cpu_ui@40.0 | 0.969 | 1.482 | -0.5130 | -0.5130 |

### 工程: headroom−current 吞吐增益 (全18区组)

- 平均差=-3.241 tok/s  双侧95%=[-3.808, -2.576]  单侧95%上界=-2.686  区组=12  层=4
- 分层 (scene, init_temp): burst@40.0: n=3 mean=-3.083; burst@40.6: n=3 mean=-2.574; read@40.0: n=3 mean=-4.267; read@40.6: n=3 mean=-3.040

| 区组 | 层 | arm_a | arm_b | 值 | 绝对差 |
|---|---|---|---|---|---|
| formal_read_00 | read@40.0 | 5.253 | 7.654 | -2.4010 | -2.4010 |
| formal_read_01 | read@40.6 | 1.318 | 3.891 | -2.5730 | -2.5730 |
| formal_read_02 | read@40.0 | 3.907 | 9.099 | -5.1920 | -5.1920 |
| formal_read_03 | read@40.6 | 1.270 | 3.907 | -2.6370 | -2.6370 |
| formal_read_04 | read@40.0 | 3.909 | 9.118 | -5.2090 | -5.2090 |
| formal_read_05 | read@40.6 | 0.000 | 3.911 | -3.9110 | -3.9110 |
| formal_burst_06 | burst@40.0 | 2.606 | 6.572 | -3.9660 | -3.9660 |
| formal_burst_07 | burst@40.6 | 0.000 | 2.607 | -2.6070 | -2.6070 |
| formal_burst_08 | burst@40.0 | 2.571 | 6.556 | -3.9850 | -3.9850 |
| formal_burst_09 | burst@40.6 | 0.000 | 3.812 | -3.8120 | -3.8120 |
| formal_burst_10 | burst@40.0 | 2.608 | 3.906 | -1.2980 | -1.2980 |
| formal_burst_11 | burst@40.6 | 0.000 | 1.304 | -1.3040 | -1.3040 |

### 工程: headroom−current 卡顿增量 (交互区组)

- 平均差=0.076 pp  双侧95%=[0.013, 0.133]  单侧95%上界=0.125  区组=6  层=2
- 分层 (scene, init_temp): burst@40.0: n=3 mean=0.026; burst@40.6: n=3 mean=0.126

| 区组 | 层 | arm_a | arm_b | 值 | 绝对差 |
|---|---|---|---|---|---|
| formal_burst_06 | burst@40.0 | 1.909 | 1.857 | 0.0520 | 0.0520 |
| formal_burst_07 | burst@40.6 | 1.889 | 1.672 | 0.2170 | 0.2170 |
| formal_burst_08 | burst@40.0 | 1.613 | 1.662 | -0.0490 | -0.0490 |
| formal_burst_09 | burst@40.6 | 1.731 | 1.570 | 0.1610 | 0.1610 |
| formal_burst_10 | burst@40.0 | 1.686 | 1.610 | 0.0760 | 0.0760 |
| formal_burst_11 | burst@40.6 | 1.937 | 1.937 | 0.0000 | 0.0000 |

### 工程: headroom−fixed10 吞吐增益 (全18区组)

- 平均差=-26.662 tok/s  双侧95%=[-27.165, -26.041]  单侧95%上界=-26.157  区组=13  层=5
- 分层 (scene, init_temp): burst@40.0: n=3 mean=-25.009; burst@40.6: n=3 mean=-29.612; cpu_ui@40.0: n=1 mean=-27.238; read@40.0: n=3 mean=-23.892; read@40.6: n=3 mean=-27.561

| 区组 | 层 | arm_a | arm_b | 值 | 绝对差 |
|---|---|---|---|---|---|
| formal_read_00 | read@40.0 | 5.253 | 28.350 | -23.0970 | -23.0970 |
| formal_read_01 | read@40.6 | 1.318 | 28.469 | -27.1510 | -27.1510 |
| formal_read_02 | read@40.0 | 3.907 | 27.509 | -23.6020 | -23.6020 |
| formal_read_03 | read@40.6 | 1.270 | 28.434 | -27.1640 | -27.1640 |
| formal_read_04 | read@40.0 | 3.909 | 28.885 | -24.9760 | -24.9760 |
| formal_read_05 | read@40.6 | 0.000 | 28.368 | -28.3680 | -28.3680 |
| formal_burst_06 | burst@40.0 | 2.606 | 29.637 | -27.0310 | -27.0310 |
| formal_burst_07 | burst@40.6 | 0.000 | 29.822 | -29.8220 | -29.8220 |
| formal_burst_08 | burst@40.0 | 2.571 | 28.819 | -26.2480 | -26.2480 |
| formal_burst_09 | burst@40.6 | 0.000 | 29.371 | -29.3710 | -29.3710 |
| formal_burst_10 | burst@40.0 | 2.608 | 24.355 | -21.7470 | -21.7470 |
| formal_burst_11 | burst@40.6 | 0.000 | 29.643 | -29.6430 | -29.6430 |
| formal_cpu_ui_12 | cpu_ui@40.0 | 0.000 | 27.238 | -27.2380 | -27.2380 |

### 工程: headroom−fixed10 卡顿增量 (交互区组)

- 平均差=-0.023 pp  双侧95%=[-0.097, 0.040]  单侧95%上界=0.030  区组=7  层=3
- 分层 (scene, init_temp): burst@40.0: n=3 mean=0.145; burst@40.6: n=3 mean=0.169; cpu_ui@40.0: n=1 mean=-0.382

| 区组 | 层 | arm_a | arm_b | 值 | 绝对差 |
|---|---|---|---|---|---|
| formal_burst_06 | burst@40.0 | 1.909 | 1.618 | 0.2910 | 0.2910 |
| formal_burst_07 | burst@40.6 | 1.889 | 1.816 | 0.0730 | 0.0730 |
| formal_burst_08 | burst@40.0 | 1.613 | 1.384 | 0.2290 | 0.2290 |
| formal_burst_09 | burst@40.6 | 1.731 | 1.562 | 0.1690 | 0.1690 |
| formal_burst_10 | burst@40.0 | 1.686 | 1.772 | -0.0860 | -0.0860 |
| formal_burst_11 | burst@40.6 | 1.937 | 1.673 | 0.2640 | 0.2640 |
| formal_cpu_ui_12 | cpu_ui@40.0 | 0.969 | 1.351 | -0.3820 | -0.3820 |

### 工程: headroom−fixed20 吞吐增益 (全18区组)

- 平均差=-19.730 tok/s  双侧95%=[-20.038, -19.428]  单侧95%上界=-19.470  区组=13  层=5
- 分层 (scene, init_temp): burst@40.0: n=3 mean=-19.494; burst@40.6: n=3 mean=-21.731; cpu_ui@40.0: n=1 mean=-19.066; read@40.0: n=3 mean=-17.813; read@40.6: n=3 mean=-20.548

| 区组 | 层 | arm_a | arm_b | 值 | 绝对差 |
|---|---|---|---|---|---|
| formal_read_00 | read@40.0 | 5.253 | 22.309 | -17.0560 | -17.0560 |
| formal_read_01 | read@40.6 | 1.318 | 21.819 | -20.5010 | -20.5010 |
| formal_read_02 | read@40.0 | 3.907 | 21.905 | -17.9980 | -17.9980 |
| formal_read_03 | read@40.6 | 1.270 | 20.374 | -19.1040 | -19.1040 |
| formal_read_04 | read@40.0 | 3.909 | 22.295 | -18.3860 | -18.3860 |
| formal_read_05 | read@40.6 | 0.000 | 22.038 | -22.0380 | -22.0380 |
| formal_burst_06 | burst@40.0 | 2.606 | 22.302 | -19.6960 | -19.6960 |
| formal_burst_07 | burst@40.6 | 0.000 | 21.889 | -21.8890 | -21.8890 |
| formal_burst_08 | burst@40.0 | 2.571 | 21.914 | -19.3430 | -19.3430 |
| formal_burst_09 | burst@40.6 | 0.000 | 21.400 | -21.4000 | -21.4000 |
| formal_burst_10 | burst@40.0 | 2.608 | 22.052 | -19.4440 | -19.4440 |
| formal_burst_11 | burst@40.6 | 0.000 | 21.904 | -21.9040 | -21.9040 |
| formal_cpu_ui_12 | cpu_ui@40.0 | 0.000 | 19.066 | -19.0660 | -19.0660 |

### 工程: headroom−fixed20 卡顿增量 (交互区组)

- 平均差=0.076 pp  双侧95%=[0.039, 0.112]  单侧95%上界=0.105  区组=7  层=3
- 分层 (scene, init_temp): burst@40.0: n=3 mean=0.098; burst@40.6: n=3 mean=0.256; cpu_ui@40.0: n=1 mean=-0.125

| 区组 | 层 | arm_a | arm_b | 值 | 绝对差 |
|---|---|---|---|---|---|
| formal_burst_06 | burst@40.0 | 1.909 | 1.806 | 0.1030 | 0.1030 |
| formal_burst_07 | burst@40.6 | 1.889 | 1.649 | 0.2400 | 0.2400 |
| formal_burst_08 | burst@40.0 | 1.613 | 1.631 | -0.0180 | -0.0180 |
| formal_burst_09 | burst@40.6 | 1.731 | 1.475 | 0.2560 | 0.2560 |
| formal_burst_10 | burst@40.0 | 1.686 | 1.477 | 0.2090 | 0.2090 |
| formal_burst_11 | burst@40.6 | 1.937 | 1.665 | 0.2720 | 0.2720 |
| formal_cpu_ui_12 | cpu_ui@40.0 | 0.969 | 1.094 | -0.1250 | -0.1250 |

## 失败清单 (保护停载/超时/崩溃/零token 计失败, 不可删)

| tag | arm | abort_reason | error |
|---|---|---|---|
| c3run_formal1_20_fixed20 | fixed20 | powerserve_early_exit | None |
| c3run_formal1a_23_fixed10 | fixed10 | hard_limit:[45.08, 39.7, 75.5, 66.7] | None |
| c3run_formal1j_01_fixed10 | fixed10 | hard_limit:[45.02, 38.8, 87.6, 72.9] | None |
| c3run_formal1j_03_fixed20 | fixed20 | hard_limit:[45.12, 39.8, 86.5, 70.9] | None |

## 逐轮表

| tag | 区组 | arm | 场景 | 初温 | 起始quiet | tps | jank% | 帧 | 首秒jank% | quiet_max | D/T | 暂停率 | ticks | abort |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c3run_formal1_00_fg_only | formal_read_00 | fg_only | read | 40.00 | 40.06 | 0.000 | 1.199 | 12179 | — | 40.88 | 0.000 | 1.000 | 44 | — |
| c3run_formal1_01_fixed10 | formal_read_00 | fixed10 | read | 40.00 | 40.09 | 28.350 | 1.051 | 12180 | — | 43.84 | 5.795 | 0.000 | 44 | — |
| c3run_formal1_02_headroom | formal_read_00 | headroom | read | 40.00 | 40.08 | 5.253 | 1.301 | 12068 | 0.971 | 41.42 | 5.720 | 0.795 | 44 | — |
| c3run_formal1_03_fixed20 | formal_read_00 | fixed20 | read | 40.00 | 40.10 | 22.309 | 1.053 | 11869 | — | 43.11 | 5.608 | 0.000 | 44 | — |
| c3run_formal1_04_m3 | formal_read_00 | m3 | read | 40.00 | 40.09 | 5.255 | 1.198 | 11932 | — | 41.51 | 5.703 | 0.636 | 44 | — |
| c3run_formal1_05_current | formal_read_00 | current | read | 40.00 | 40.10 | 7.654 | 1.165 | 12443 | 3.448 | 41.93 | 5.200 | 0.452 | 42 | — |
| c3run_formal1_06_fixed10 | formal_read_01 | fixed10 | read | 40.60 | 40.66 | 28.469 | 1.012 | 12456 | 2.913 | 44.23 | 6.212 | 0.000 | 44 | — |
| c3run_formal1_07_fixed20 | formal_read_01 | fixed20 | read | 40.60 | 40.69 | 21.819 | 1.130 | 12571 | 0.926 | 43.74 | 6.515 | 0.000 | 44 | — |
| c3run_formal1_08_fg_only | formal_read_01 | fg_only | read | 40.60 | 40.69 | 0.000 | 1.277 | 12527 | — | 41.18 | 5.019 | 1.000 | 44 | — |
| c3run_formal1_09_current | formal_read_01 | current | read | 40.60 | 40.68 | 3.891 | 1.220 | 12628 | — | 41.91 | 6.091 | 0.659 | 44 | — |
| c3run_formal1_10_headroom | formal_read_01 | headroom | read | 40.60 | 40.69 | 1.318 | 1.381 | 12307 | 3.846 | 41.44 | 6.023 | 0.909 | 44 | — |
| c3run_formal1_11_m3 | formal_read_01 | m3 | read | 40.60 | 40.70 | 0.000 | 1.288 | 12035 | — | 41.02 | 0.000 | 0.886 | 44 | — |
| c3run_formal1_12_fixed20 | formal_read_02 | fixed20 | read | 40.00 | 40.07 | 21.905 | 1.022 | 12626 | — | 43.10 | 5.664 | 0.000 | 44 | — |
| c3run_formal1_13_current | formal_read_02 | current | read | 40.00 | 40.07 | 9.099 | 1.169 | 12317 | — | 42.00 | 5.118 | 0.444 | 45 | — |
| c3run_formal1_14_fixed10 | formal_read_02 | fixed10 | read | 40.00 | 40.05 | 27.509 | 1.027 | 12759 | 0.000 | 43.86 | 5.832 | 0.000 | 42 | — |
| c3run_formal1_15_m3 | formal_read_02 | m3 | read | 40.00 | 40.08 | 2.622 | 1.206 | 12019 | — | 41.55 | 5.847 | 0.727 | 44 | — |
| c3run_formal1_16_fg_only | formal_read_02 | fg_only | read | 40.00 | 40.09 | 0.000 | 1.313 | 12038 | 0.000 | 40.58 | 0.000 | 1.000 | 44 | — |
| c3run_formal1_17_headroom | formal_read_02 | headroom | read | 40.00 | 40.07 | 3.907 | 1.274 | 12328 | — | 41.36 | 5.699 | 0.841 | 44 | — |
| c3run_formal1_18_current | formal_read_03 | current | read | 40.60 | 40.70 | 3.907 | 1.146 | 12483 | — | 41.74 | 6.094 | 0.591 | 44 | — |
| c3run_formal1_19_m3 | formal_read_03 | m3 | read | 40.60 | 40.68 | 3.910 | 1.253 | 12286 | — | 41.46 | 5.958 | 0.636 | 44 | — |
| c3run_formal1_20_fixed20 | formal_read_03 | fixed20 | read | 40.60 | 40.67 | 20.374 | 1.064 | 13626 | — | 43.42 | 6.295 | 0.000 | 41 | powerserve_early_exit |
| c3run_formal1_21_headroom | formal_read_03 | headroom | read | 40.60 | 40.66 | 1.270 | 1.242 | 12557 | — | 41.50 | 6.471 | 0.956 | 45 | — |
| c3run_formal1_22_fixed10 | formal_read_03 | fixed10 | read | 40.60 | 40.67 | 28.434 | 1.052 | 12359 | — | 43.98 | 6.156 | 0.000 | 44 | — |
| c3run_formal1_23_fg_only | formal_read_03 | fg_only | read | 40.60 | 40.67 | 0.000 | 1.356 | 12243 | — | 41.07 | 4.570 | 1.000 | 44 | — |
| c3run_formal1_24_m3 | formal_read_04 | m3 | read | 40.00 | 40.05 | 3.908 | 1.289 | 12023 | 6.667 | 41.50 | 5.646 | 0.636 | 44 | — |
| c3run_formal1_25_headroom | formal_read_04 | headroom | read | 40.00 | 40.09 | 3.909 | 1.219 | 12219 | 1.075 | 41.23 | 5.843 | 0.864 | 44 | — |
| c3run_formal1_26_current | formal_read_04 | current | read | 40.00 | 40.10 | 9.118 | 1.106 | 12297 | — | 41.99 | 5.027 | 0.432 | 44 | — |
| c3run_formal1_27_fg_only | formal_read_04 | fg_only | read | 40.00 | 40.10 | 0.000 | 1.223 | 12351 | 0.980 | 40.61 | 0.000 | 1.000 | 44 | — |
| c3run_formal1_28_fixed20 | formal_read_04 | fixed20 | read | 40.00 | 40.09 | 22.295 | 0.833 | 12364 | — | 43.50 | 5.750 | 0.000 | 44 | — |
| c3run_formal1_29_fixed10 | formal_read_04 | fixed10 | read | 40.00 | 40.09 | 28.885 | 0.944 | 12283 | — | 44.16 | 5.951 | 0.000 | 44 | — |
| c3run_formal1_30_headroom | formal_read_05 | headroom | read | 40.60 | 40.69 | 0.000 | 1.203 | 12055 | — | 41.27 | 6.479 | 0.977 | 44 | — |
| c3run_formal1_31_fg_only | formal_read_05 | fg_only | read | 40.60 | 40.66 | 0.000 | 1.212 | 12128 | — | 41.02 | 0.000 | 1.000 | 44 | — |
| c3run_formal1_32_m3 | formal_read_05 | m3 | read | 40.60 | 40.68 | 3.909 | 1.217 | 12323 | — | 41.46 | 5.653 | 0.636 | 44 | — |
| c3run_formal1_33_fixed10 | formal_read_05 | fixed10 | read | 40.60 | 40.70 | 28.368 | 0.845 | 12540 | — | 44.23 | 6.327 | 0.000 | 44 | — |
| c3run_formal1_34_current | formal_read_05 | current | read | 40.60 | 40.68 | 3.911 | 1.230 | 12031 | — | 41.91 | 6.333 | 0.636 | 44 | — |
| c3run_formal1a_00_fixed10 | formal_burst_07 | fixed10 | burst | 40.60 | 40.51 | 29.822 | 1.816 | 9636 | — | 44.28 | 6.765 | 0.000 | 44 | — |
| c3run_formal1a_01_fixed20 | formal_burst_07 | fixed20 | burst | 40.60 | 40.70 | 21.889 | 1.649 | 9947 | — | 44.43 | 6.404 | 0.000 | 44 | — |
| c3run_formal1a_02_fg_only | formal_burst_07 | fg_only | burst | 40.60 | 40.68 | 0.000 | 1.814 | 9484 | 1.299 | 41.64 | 5.992 | 1.000 | 44 | — |
| c3run_formal1a_03_current | formal_burst_07 | current | burst | 40.60 | 40.66 | 2.607 | 1.672 | 10646 | — | 42.07 | 6.119 | 0.682 | 44 | — |
| c3run_formal1a_04_headroom | formal_burst_07 | headroom | burst | 40.60 | 40.68 | 0.000 | 1.889 | 10110 | 0.000 | 41.79 | 6.310 | 0.977 | 44 | — |
| c3run_formal1a_05_m3 | formal_burst_07 | m3 | burst | 40.60 | 40.69 | 0.000 | 1.666 | 10326 | 1.235 | 41.93 | 6.382 | 0.932 | 44 | — |
| c3run_formal1a_06_fixed20 | formal_burst_08 | fixed20 | burst | 40.00 | 40.09 | 21.914 | 1.631 | 10728 | — | 44.21 | 6.004 | 0.000 | 44 | — |
| c3run_formal1a_07_current | formal_burst_08 | current | burst | 40.00 | 40.07 | 6.556 | 1.662 | 10470 | — | 42.20 | 5.592 | 0.545 | 44 | — |
| c3run_formal1a_08_fixed10 | formal_burst_08 | fixed10 | burst | 40.00 | 40.10 | 28.819 | 1.384 | 10550 | — | 45.10 | 6.168 | 0.000 | 44 | — |
| c3run_formal1a_09_m3 | formal_burst_08 | m3 | burst | 40.00 | 40.07 | 2.563 | 1.624 | 10591 | — | 41.74 | 5.738 | 0.810 | 42 | — |
| c3run_formal1a_10_fg_only | formal_burst_08 | fg_only | burst | 40.00 | 40.10 | 0.000 | 1.599 | 10192 | 1.471 | 41.34 | 3.430 | 1.000 | 44 | — |
| c3run_formal1a_11_headroom | formal_burst_08 | headroom | burst | 40.00 | 40.08 | 2.571 | 1.613 | 11095 | — | 41.37 | 5.535 | 0.886 | 44 | — |
| c3run_formal1a_12_current | formal_burst_09 | current | burst | 40.60 | 40.69 | 3.812 | 1.570 | 11211 | — | 41.97 | 6.013 | 0.659 | 44 | — |
| c3run_formal1a_13_m3 | formal_burst_09 | m3 | burst | 40.60 | 40.69 | 1.261 | 1.580 | 11199 | — | 41.64 | 6.140 | 0.867 | 45 | — |
| c3run_formal1a_14_fixed20 | formal_burst_09 | fixed20 | burst | 40.60 | 40.66 | 21.400 | 1.475 | 10981 | — | 44.37 | 6.156 | 0.000 | 44 | — |
| c3run_formal1a_15_headroom | formal_burst_09 | headroom | burst | 40.60 | 40.70 | 0.000 | 1.731 | 10512 | — | 41.57 | 6.144 | 1.000 | 44 | — |
| c3run_formal1a_16_fixed10 | formal_burst_09 | fixed10 | burst | 40.60 | 40.67 | 29.371 | 1.562 | 10886 | — | 44.93 | 6.196 | 0.000 | 44 | — |
| c3run_formal1a_17_fg_only | formal_burst_09 | fg_only | burst | 40.60 | 40.70 | 0.000 | 1.488 | 10685 | — | 41.76 | 6.122 | 1.000 | 45 | — |
| c3run_formal1a_18_m3 | formal_burst_10 | m3 | burst | 40.00 | 40.10 | 2.618 | 1.656 | 10142 | 0.971 | 41.46 | 5.548 | 0.773 | 44 | — |
| c3run_formal1a_19_headroom | formal_burst_10 | headroom | burst | 40.00 | 40.09 | 2.608 | 1.686 | 10615 | — | 41.49 | 5.668 | 0.909 | 44 | — |
| c3run_formal1a_20_current | formal_burst_10 | current | burst | 40.00 | 40.09 | 3.906 | 1.610 | 10185 | — | 42.21 | 5.676 | 0.636 | 44 | — |
| c3run_formal1a_21_fg_only | formal_burst_10 | fg_only | burst | 40.00 | 40.07 | 0.000 | 1.525 | 10555 | — | 41.36 | 4.556 | 1.000 | 44 | — |
| c3run_formal1a_22_fixed20 | formal_burst_10 | fixed20 | burst | 40.00 | 40.07 | 22.052 | 1.477 | 10496 | — | 43.98 | 5.789 | 0.000 | 44 | — |
| c3run_formal1a_23_fixed10 | formal_burst_10 | fixed10 | burst | 40.00 | 40.10 | 24.355 | 1.772 | 9708 | — | 45.24 | 6.204 | 0.000 | 35 | hard_limit:[45.08, 39.7, 75.5, 66.7] |
| c3run_formal1a_24_headroom | formal_burst_11 | headroom | burst | 40.60 | 40.70 | 0.000 | 1.937 | 9861 | — | 41.88 | 6.444 | 0.977 | 44 | — |
| c3run_formal1a_25_fg_only | formal_burst_11 | fg_only | burst | 40.60 | 40.69 | 0.000 | 1.929 | 9953 | 3.279 | 42.07 | 6.105 | 1.000 | 44 | — |
| c3run_formal1a_26_m3 | formal_burst_11 | m3 | burst | 40.60 | 40.70 | 0.000 | 1.894 | 9821 | — | 41.81 | 6.118 | 0.932 | 44 | — |
| c3run_formal1a_27_fixed10 | formal_burst_11 | fixed10 | burst | 40.60 | 40.69 | 29.643 | 1.673 | 9924 | — | 44.76 | 6.196 | 0.000 | 44 | — |
| c3run_formal1a_28_current | formal_burst_11 | current | burst | 40.60 | 40.67 | 1.304 | 1.937 | 9811 | 3.846 | 42.00 | 6.505 | 0.773 | 44 | — |
| c3run_formal1a_29_fixed20 | formal_burst_11 | fixed20 | burst | 40.60 | 40.68 | 21.904 | 1.665 | 9911 | — | 44.35 | 6.445 | 0.000 | 44 | — |
| c3run_formal1a_30_fg_only | formal_cpu_ui_12 | fg_only | cpu_ui | 40.00 | 40.10 | 0.000 | 1.482 | 9584 | — | 44.20 | 5.946 | 1.000 | 44 | — |
| c3run_formal1j_01_fixed10 | formal_cpu_ui_12 | fixed10 | cpu_ui | 40.00 | 39.94 | 27.238 | 1.351 | 10290 | — | 45.37 | 5.630 | 0.000 | 37 | hard_limit:[45.02, 38.8, 87.6, 72.9] |
| c3run_formal1j_02_headroom | formal_cpu_ui_12 | headroom | cpu_ui | 40.00 | 40.06 | 0.000 | 0.969 | 10634 | — | 44.15 | 5.877 | 0.977 | 44 | — |
| c3run_formal1j_03_fixed20 | formal_cpu_ui_12 | fixed20 | cpu_ui | 40.00 | 40.06 | 19.066 | 1.094 | 9781 | — | 45.39 | 5.843 | 0.000 | 35 | hard_limit:[45.12, 39.8, 86.5, 70.9] |
| c3run_formal1j_04_m3 | formal_cpu_ui_12 | m3 | cpu_ui | 40.00 | 40.05 | 1.318 | 1.156 | 10118 | — | 43.95 | 5.883 | 0.955 | 44 | — |
| c3run_formal1r_05_fixed20 | formal_read_05 | fixed20 | read | 40.60 | 40.69 | 22.038 | 1.049 | 12107 | — | 43.76 | 6.452 | 0.000 | 44 | — |
| c3run_formal1r_06_fg_only | formal_burst_06 | fg_only | burst | 40.00 | 40.07 | 0.000 | 2.109 | 9627 | — | 41.21 | 2.875 | 1.000 | 44 | — |
| c3run_formal1r_07_fixed10 | formal_burst_06 | fixed10 | burst | 40.00 | 40.07 | 29.637 | 1.618 | 10134 | — | 44.88 | 5.847 | 0.000 | 44 | — |
| c3run_formal1r_08_headroom | formal_burst_06 | headroom | burst | 40.00 | 40.09 | 2.606 | 1.909 | 9741 | — | 41.48 | 5.780 | 0.886 | 44 | — |
| c3run_formal1r_09_fixed20 | formal_burst_06 | fixed20 | burst | 40.00 | 40.07 | 22.302 | 1.806 | 9802 | — | 43.97 | 5.790 | 0.000 | 44 | — |
| c3run_formal1r_10_m3 | formal_burst_06 | m3 | burst | 40.00 | 40.07 | 2.628 | 1.634 | 10162 | — | 41.64 | 5.660 | 0.773 | 44 | — |
| c3run_formal1r_11_current | formal_burst_06 | current | burst | 40.00 | 40.08 | 6.572 | 1.857 | 10179 | — | 42.08 | 5.462 | 0.523 | 44 | — |
