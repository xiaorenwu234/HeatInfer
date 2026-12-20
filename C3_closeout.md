# HeatInfer C3 研究与真机实验 — 进度与结项文档

版本 v2 · 2026-12-18 · 父版本 C2 `2a81358`（Core 收尾 `025ee04`，精简 `51d5c11`）
手机 10ADB3295N000B3（vivo V2329A / 骁龙 8 Gen3 / 无 root）· PowerServe/QNN · 模型与挡位表沿用 C2。

> 本文件为活文档：随执行推进更新，第四步完成后作为正式结项依据。
> 当前阶段：**formal1 正式对照已结项（主假设 FAIL，负结果）；C3v3 针对性改进已完成
> 六阶段并跑完 24 轮小规模配对验证（主假设仍 FAIL，但增益由负转正）**。详见文末
> 「C3v3 针对性改进」节。所有门槛为试验预设，非已得结论。

## 主问题

前台应用保持流畅的条件下，允许 CPU 降档能给后台 NPU 推理多带来多少真实吞吐？
C3 只设一个每 4 s 运行的单周期调度器；所有策略关闭快环，不根据触摸或全局 CPU
利用率异步改挡；独立保留设备热保护、失联暂停和合作终止。

主假设：前台质量达标条件下，性能余量策略（headroom）较严格不降档的 M3 提高真实
推理吞吐。与原调度器（current）比较回答工程替换是否值得。负结果同样有效。

## 阶段进度

| 阶段 | 状态 | 交付 |
|---|---|---|
| 已有原型（§5） | **完成** | `heatinfer/c3_policy.py`、`heatinfer/test_c3_policy.py`（全 PASS）、`heatinfer/gen_c3_protocol.py`、`experiments/c3_protocol_v2.json` |
| 第一步 打通采集 | **完成** | sampler.sh 补 CPU7 cap/hw（批量读）+ `c3_fg_probe.sh`（焦点/刷新率/gfxinfo）+ `c3_step1_verify.py`；60s 核对 PASS |
| 第二步 前台标定 | **完成** | 前台已定 **闲鱼 MainActivity 信息流 + 120Hz**；单轮引擎 smoke 验证通过；§2.2 首批 18 轮 + 候选 + 独立转场验证；需求表 R/B（`c3_demand_table_v1.json`，usable=[10]） |
| 第三步 接线预试 | **完成** | `c3_state.py`/`run_c3.py`/`eval_c3.py`；关旧自动滑动；12 轮预试 + 冻结哈希（`c3_freeze_manifest.json`，15 代码零失配） |
| 第四步 正式对照 | **完成（负结果）** | formal1 实采 77 轮 / 13 区组（12 完整 read+burst 72 轮 + cpu_ui_12 部分 5/6 臂）；§4.3 判定主假设 FAIL、前台质量 PASS、模型 P95 121ms FAIL；`c3_report_formal1.md` |
| C3v3 针对性改进 | **完成** | 六阶段全做完（统计修正 / 慢挡转场 / 热保护统一 + 重冻结 / 预测窗研究 / 测量精度 / 24 轮配对验证）；`c3_freeze_manifest_v3.json`、`c3v3_pilot_summary.json` |

## 已构建离线资产

- **`c3_policy.py`** — 单周期策略原型（纯函数，不触设备）：
  - `predict(env, state, history, foreground, init_cap, horizon=30)`：调 C2 冻结
    `evaluate_actions`，`risk_model=None`+`tps_map=None` → `action=None`，仅返回
    M3 校正逐挡 `cap_path`（关闭内部选挡与 P2）；可附加 15/60 s 离线诊断。
  - `gear_metrics`：逐挡 `H = min_cap − F`；m3 臂 `F=当前实测档`，headroom 臂
    `F=R+B`；排除 H<0/路径不完整/uncertain/ood/预测触线/quiet 红线/未标定。
  - `decide`：守卫暂停 + 转移规则（当前挡失效退最快可行更慢挡、无解暂停、恢复从
    最慢可行挡、稳定每拍最多加速一级、不跨越不可行挡）；两动态臂共用。
- **`gen_c3_protocol.py`** — 排程生成器（种子 20261218，确定性）：Williams 平衡
  拉丁方，20 区组（2 预试 + 18 正式），108 正式轮；每场景 6×6 拉丁方 + 30 有向
  相邻对各一次（一阶携带平衡）。
- **`test_c3_policy.py`** — 5 组验收（T1 冻结 M3 接口 / T2 余量边界 §2.1 示例表 /
  T3 换挡转移 / T4 保护守卫 / T5 六臂顺序），仓库根 `python3 -B heatinfer/test_c3_policy.py` 全 PASS。

## 冻结参数（沿用 C2，逐字节不变）

- cap 档位（quiet 域）：100 / 98.26 / 69.77 / 63.95 / **58.72**（entry 38.14）/
  **51.74**（entry 41.11）/ 44.77（entry 46.07）%。
- 挡位 sleep_ms：0/5/10/20/40/80（**0 不上线**）；等效入热 W 见
  `results/pace_v3_gears_npu_gears.json`。
- 吞吐先验 tok/s（仅离线诊断）：5/10/20/40/80 = 35.85/31.87/23.90/15.93/7.97。
- 主预测窗 30 s；短期 15 s、长期 60 s 仅离线诊断（M3 在 5 s 短窗 RMSE 反升，不用）。
- 温度红线 quiet ≥ **41.5°C** 暂停；**41.11°C** cap 转档阈值与红线分开处理。
- 起始 CPU7 = 58.72%；初温 40.00±0.10 / 40.60±0.10°C；组内起始 quiet 极差 ≤0.15°C。
- 控制拍间隔 4 s；租约 12 s；−1 暂停 / −2 合作终止；设备独立保护不参与选挡。

## 六臂 / 三场景

- 六臂：`fg_only`（前台独占）/ `fixed10` / `fixed20` / `current`（原 15 s
  select_npu_gear）/ `m3`（30 s 最低 cap ≥ 当前档）/ `headroom`（30 s 最低 cap ≥ R+B）。
- 三场景（每 60 s）：`read`（8/28/48 s 各一次 300 ms 交替滑动）/ `burst`
  （[5,15)/[25,35)/[45,55) 每秒一次）/ `cpu_ui`（burst + [10,25)/[40,55) 4–7 核 CPU 负载）。
- 前台脚本起始相位按区组平移 0/1/2/3 s，组内各臂相同；前台动作由独立进程按设备时钟
  发出，禁用现有每控制周期末尾自动滑动。

## 判定门槛（§4.3，试验预设）

1. **前台质量**：headroom 绝对达标；交互区组相对 fg_only 和 m3 卡顿增量单侧 95%
   上界 ≤1 pp；动作完成率 ≥99%；无新增保护停载；单列突然交互首秒质量。
2. **主假设**：18 区组 headroom 对 m3 平均吞吐比 −1 ≥10%；配对增益双侧 95% 下界 >0。
3. **工程比较**：对 current/fixed10/fixed20 前台非劣且吞吐区间下界 >0 才声称优。
4. **实时可用性**：主机模型 P95 ≤100 ms；整拍计算通信 P95 <4 s；周期超时率 <1%。

bootstrap：场景×温度等权，层内完整区组有放回重采样 10000 次，种子 20261218，
双侧 2.5/97.5、单侧 95。D/T、降档次数、P2 概率不作门槛。

## 第二步标定发现（真机 smoke）

- **前台锁定**：`com.taobao.idlefish/.maincontainer.activity.MainActivity`（原生信息流）。
  InitActivity 会路由到 `WebHybridActivity`（启动促销 webview），其连续动画显著重于
  原生主页（smoke 对比：webview 60s read 帧 7269/quiet 升至 42.09°C/cap 降至 51.74%；
  原生主页帧 4270/quiet 仅 40.61°C/cap 恒 58.72%）。runner 用 force-stop + 直启
  MainActivity + BACK dismiss 叠加层确定性落地，并严格校验主页焦点。
- **息屏 cap 独立策略**：息屏散热态设备另有激进 cap（quiet 41.5°C 时 cpu7 cap≈14.53%，
  远低于 C2 档位表 51.74%）；亮屏控制态才遵循 C2 quiet→cap 表。故 conditioning 的
  cap 恢复校验只在亮屏态做；C3 predict 仅适用于亮屏控制态。
- **conditioning**：前台 force-stop 下，低于窗口亮屏 + 4–7 核负载加热、高于窗口停载
  息屏散热（stayon false）；入窗（±0.10°C）且亮屏 cap 恢复 58.72% 才返回。冷却约
  1.2°C/min（与历史冷却硬约束一致）。修复了过冲早退 bug 与首行空数据 IndexError。
- **帧/动作采集**：fg_probe 1Hz 焦点/刷新率/gfxinfo 累计帧；前台脚本按 /proc/uptime
  调度，3 次 read 滑动计划 8/28/48s、实际时序误差中位 0.10s/P95 0.14s。gfxinfo 总计
  只能报卡顿帧占比，不声称端到端延迟。

## 首批标定结果（batch3，18 轮零失败）

fg_only/fixed20/fixed10 × 40.0/40.6°C × 3 区组 read_cpu_ui 120s。按相汇总
（`eval_c3_calibration.py --stamp batch3` → `results/c3_demand_batch3.json`）：

- **fg_only 基线**：read 相 jank 0.521%(40.0)/0.527%(40.6)；cpu_ui 相 1.198%/1.19%。
- **候选筛选全 PASS**（n=3、完成率 1.0、额外卡顿 ≤1pp）：fixed10/fixed20 在 read 与
  cpu_ui 相、两个初温下额外卡顿 −0.409~+0.15pp（多为负，不劣于基线）。
- **实测吞吐**：fixed10 ≈28.1 tok/s（先验 31.87）、fixed20 ≈21.2 tok/s（先验 23.90）；
  cpu_ui 相热节流使有效吞吐低于先验。续租修复后 exited_early=False、rc=75。
- **热行为**：read 相 quiet 升 ~0.5°C、cap 恒 58.72%；cpu_ui 相（4–7 核负载+NPU）
  quiet 可达 43.9°C、cap 降至 51.74%。**51.74% 存在前台达标场景**（§2.2.5 前提满足）。
- **关键结论**：前台质量对 NPU 背景鲁棒（jank 钝感，与历史记忆一致）；主假设收益
  来自吞吐，约束瓶颈是热保护（quiet 41.5°C 暂停）而非前台卡顿。

## 候选挡标定结果（cand1，18 轮零失败）

fixed80/fixed40/fixed5 × 40.0/40.6°C × 3 区组 read_cpu_ui 120s（§2.2.2 追加候选，
优先恢复挡）。合并 batch3 fg_only 基线（`eval_c3_calibration.py --stamp batch3 cand1`
→ `results/c3_demand_merged.json`）：

- **全 20 个候选组 PASS**（5 挡 × 2 相 × 2 初温，n=3、完成率 1.0）：额外卡顿
  −0.409~+0.611pp，均 ≤1pp。最热的 fixed5 cpu_ui@40.6 额外卡顿 0.472pp 仍达标。
- **实测吞吐**：fixed5 ≈34.3、fixed10 ≈28.1、fixed20 ≈21.2、fixed40 ≈13.4、
  fixed80 ≈7.6 tok/s（与先验 35.85/31.87/23.90/15.93/7.97 同序，cpu_ui 热节流偏低）。
- **cap 分层证据**：fixed10 read 相 42% 时间已在 51.74% 且 jank 0.312% < fg_only
  58.72% 的 0.521%——**降档到 51.74% 前台仍流畅**（§2.2.5 “允许降档”的直接证据）。

## 独立转场验证与需求表（§2.2.4–§2.2.5，进行中）

- **工具**：`c3_fg_script.sh` 增 trans 场景（第6参 swipe_t 指定首滑相对时刻）；
  `c3_transition.py`（复用 run_round，变化相位）+ `c3_eval_transition.py`（首秒卡顿/
  滑动时刻 cap 汇总）+ `c3_demand_table.py`（合并 steady-state+转场冻结 R/B）。
- **trans1**：5 臂 × 早相位 {1,2,4}s（刚选完挡就滑动）× 2 初温 × 3 重复 = 90 轮，
  duration 30s。另备 fixed10 降档后相位 {30,50}s（cap 51.74 转场）。
- **R 判定**：从较高 cap 向下找连续达标最低实测档。steady-state 示 51.74% 在 read/
  cpu_ui 两相均达标 → R=51.74%（fixed10/20 等）。
- **B 判定**：B=max(转场额外档差, 预测乐观误差)。预测乐观误差用 **C2 冻结迟滞状态机**
  回放 quiet 轨迹（首点实测 cap re-sync）取 max(预测−实测,0)；不用静态进入表（会把
  6.98pp 迟滞滞后全计入、循环论证抹杀余量）。实测最大乐观误差 ≈6.98pp，发生在
  quiet≈41.1°C 冷却恢复转场（噪声 1Hz quiet 偶漏降档）。统一 B 偏保守：已处 51.74%
  且 quiet<41.5 时无进一步降档风险，**状态条件 B 由第三步 M3 条件重放细化**。
- **§2.2.5 门槛**：须至少一个“允许降档（R<58.72）且转场达标”组合才进入主假设验证。

## 待用户决策 / 风险

- **前台应用选择**（第二步，**已决策**）：用户选定知乎/闲鱼信息流 + 120Hz；实现选
  闲鱼 MainActivity 原生信息流（淘宝系图片重负载）。网络信息流内容随时间变化构成混淆，
  用每区组 fg_only 基线匹配控制；锁定包名/页面/刷新率/脚本/坐标，记录数据哈希供溯源。
  read/burst 的绝对流畅度上限需在独占数据上约定。
- **输入注入路径**（第一/三步）：Android `input swipe` 经 framework 注入，设备端
  `getevent` 不可见；C3 已关闭快环触摸监听，前台脚本由独立进程按设备时钟发出，
  需确认注入方式与帧统计对齐（gfxinfo 总计只能报卡顿帧占比，不能声称端到端延迟）。
- **采集列序契约**：sampler.sh 新增字段须同步 collector.py 与按位置切列脚本，
  避免新旧轨迹混读错位；禁重复读清零型 GPU 计数器。

## 变更日志

- 2026-12-18：从零构建离线原型（计划声称的资产在工作区不存在，据实新建）。
  c3_policy.py + gen_c3_protocol.py + test_c3_policy.py 全 PASS；
  experiments/c3_protocol_v2.json 生成（20 区组平衡校验全过）。
- 2026-12-18：第一步采集打通。sampler.sh 末尾追加 cpu0/4/5/7 cap+hw（前 14 列位置
  不变，按名解析兼容）；新建 c3_fg_probe.sh（独立 1Hz 焦点/刷新率/gfxinfo 累计帧）。
  60s 真机核对 PASS：cap_pct 有限（冷机 69.77%@quiet34.7°C）、焦点校验 1.0、
  刷新率 120、6 次滑动后帧增量 765/卡顿 6、uptime 对齐。修复焦点 grep 首行
  mCurrentFocus=null 误取 bug。原始采样约 1.65s/行（历史基线），1Hz 为离线重采样网格。
  生效挡/token 计数由 PacedQnn 设备日志按 uptime 对齐（第三步接线）。
- 2026-12-18：第二步前台标定 runner `c3_calibrate_fg.py`（单轮引擎 run_round +
  condition_to 预热回落 + round_metrics）+ 设备端前台驱动器 `c3_fg_script.sh`
  （read/burst/cpu_ui/read_cpu_ui）。前台经 AskUserQuestion 定为闲鱼 + 120Hz。
  smoke 验证：修复 read_quiet 空首行 IndexError、condition_to 过冲早退 bug、息屏 cap
  误校验；锁定 MainActivity（force-stop + 直启 + BACK dismiss）。smoke4 PASS：
  start_quiet 40.073 入窗、cap 恒 58.72%、quiet_max 40.61、3 滑动完成、jank 0.492%、
  fg_only tps 0。首批 18 轮（fg_only/fixed20/fixed10 × 40.0/40.6°C × 3 区组 read_cpu_ui
  120s）启动。
- 2026-12-18：首批调试修复两个关键 bug。① **控制租约续租**：PacedQnn.start 只发布
  一次 12s 租约，固定臂等待期间不续租→租约到期 binary 合作停载 rc=75，吞吐被截断
  （fixed20 实测仅 1.946 tok/s/239 tokens）。修复：run_round 控制段每 4s 重发 fixed_ms
  续租（§2.3 单周期语义）。renew2 验证 fixed20 tps=21.826（近先验 23.90）、
  exited_early=False、8 pace 事件横跨全程。② **conditioning 重设计**：原息屏/亮屏切换
  逻辑中 screen_on 变量与实际屏幕状态失联，设备陷入息屏 suspend（cap 14.53% 节流使
  负载产热极小、温度卡死不升）。改为全程亮屏（stayon true）：q<target-0.20 负载加热
  （留余热过冲 margin）、否则怠速冷却/等 cap 恢复，入窗且亮屏 cap=58.72% 返回。
  renew2 conditioning 63.7s 收敛。另：nohup 重定向 stdin 会破坏 WSL adb.exe interop
  （Bad file descriptor），改用 Bash 后台机制（无 nohup）。首批 batch3 重跑。
- 2026-12-18：batch3 首批 18 轮零失败完成，全 fixed10/fixed20 候选 PASS。追加候选挡
  cand1（fixed80/fixed40/fixed5 × 2 初温 × 3 区组）18 轮零失败；合并评估全 20 候选组
  PASS（额外卡顿 ≤0.611pp）。eval_c3_calibration.py 扩展多 stamp 合并共用 fg_only 基线。
- 2026-12-18：构建独立转场验证（§2.2.4）与需求表冻结（§2.2.5）工具链：
  c3_fg_script.sh trans 场景 + c3_transition.py + c3_eval_transition.py +
  c3_demand_table.py。B_prediction 改用 C2 迟滞状态机回放（避免静态表 6.98pp 循环论证）。
  trans1（90 轮早相位转场）启动。
- 2026-12-18：转场首秒卡顿测量修复。1Hz 探针首秒窗样本不足→trans 用 0.2s 快探针；
  NPU 负载下 dumpsys 慢致采样间隙（实测 1.57s gap）使固定窗差分失效→改**括弧法**
  （t0=滑前最后样本、t1=滑后≥1s 首样本，jank 率按帧计 dj/df 抗间隙）。仅改离线
  c3_eval_transition.py（运行中 runner 不导入，遵循管线运行中禁改共享模块）。早期
  n=2 信号：p1（刚选完挡就滑，cap 仍 58.72%）fixed10 额外首秒卡顿 1.909pp、fixed20
  1.14pp（>1pp），但 cap@sw 全 58.72%——**非降档转场效应，而是 NPU 启动/prefill 与
  首次交互竞争**；n=1→n=2 衰减（fixed10 2.736→1.909pp），需 n=3 确认。
- 2026-12-18：第三步接线三模块建成并离线验证（不触设备）：
  ① **c3_state.py** 在线特征装配。关键适配：C3 sampler 输出原始 c0..c3/g0..g3，无旧
  perf_sweep 的 cpuss_max/gpuss 列→合成 cpuss_max=max(c0..c3)、gpuss=max(g0..g3)，
  走 resample_traj→thermal_state_at→history_arrays 与 C2 冻结评价管线同口径；前台功率
  PowerEstimator（compute_power+EMA tau6+下界，scheduler 在线同口径）；frame_guards
  焦点/帧采集守卫。真实 batch3 CSV 端到端验证：低温点 headroom 选 10ms（加速）、m3 返回
  -1（no_feasible_gear，F=当前档 58.72 预测降档 H<0）——**复现计划核心对比机制**；
  高温点（quiet44.16>红线）正确 quiet_redline 暂停。
  ② **run_c3.py** 六臂单周期 runner。复用 c3_calibrate_fg conditioning/launch/probe/script
  （只读导入不改运行中模块），4s 单周期控制环；fg_only/fixed10/20/current(原15s
  select_npu_gear)/m3/headroom(predict+decide)；RLS theta2 自适应+换挡15s暂停更新；
  独立热保护(quiet41.5暂停+机身/batt/CPU/GPU硬限中止)；逐拍 ticks.json 记录请求/生效/
  F/H/可行集/原因/退让/OOD/计算通信时延。**驱动预注册协议**(--kind pilot/formal)：
  pilot 2区组12轮、formal 18区组108轮，携带 block_id 供配对。
  ③ **eval_c3.py** §4 评价判定。round_eval(真实吞吐/卡顿/cap D=∫max(C0-C,0)dt/暂停率/
  挡位分布/切挡/超时)；paired_bootstrap(场景×温度等权、层内完整区组有放回10000次、
  共用索引、seed20261218、双侧2.5/97.5+单侧95)；judgment(§4.3 四顺序门槛)；pilot_check
  (只查测量/控制/保护/耗时)。合成区组验证：headroom/m3 吞吐比减一26.1% CI[25.7,26.6]、
  18区组6层、jank增量upper95=0.1pp，机制正确。
  待 trans1 完成冻结需求表后跑 12 轮预试 + 冻结版本/参数哈希。
- 2026-12-18：freeze_c3.py 冻结工具建成（代码/设备脚本/C2参数/需求表/协议 sha256 +
  Core HEAD + 回归 + 延迟基准 + 快环静态守卫 + §2.2.5 前提检查）。首跑发现
  predict+decide P95=204.65ms 超 §4.3 顺序4 目标（≤100ms）。cProfile 定位：
  R(a) 恢复模拟（_recovery_after→120s 暂停路径×每候选 2 次）占约一半延迟，
  而 recovery_time 是纯诊断项（decide 不消费）。修复：c3_policy.predict 新增
  recovery_horizon 参数默认 0（在线跳过恢复模拟，离线诊断显式传 120）；已验证
  rh=0 与 120 的选挡相关字段（cap/温度路径/min_cap/hard_throttle/uncertain/ood/
  debt）全一致，并加入 test_c3_policy t1 回归不变量。修复后 P95=76.72ms PASS
  （含预热，与 freeze_c2 同口径）。仅改 c3_policy/test/freeze_c3（trans1 不导入）。
- 2026-12-18：trans1 部分评估（34/90 轮）：fg_only 三相 n=3 基线完成
  （p1/p2/p4 首秒卡顿 1.119/0.495/1.298%）；fixed10|p1 n=3 额外首秒卡顿收敛至
  1.273pp（仍>1pp，n=1→3：2.736→1.909→1.273）；p2/p4 各挡额外卡顿均 ≤0.73pp。
  cap@sw 全 58.72% 维持——p1 退化是 NPU 启动/prefill 与首次交互竞争而非降档效应，
  待全量 n=3 确认；若成立，需求表转场预留须覆盖启动相位（B_transition 向上取档）。
- 2026-12-18：需求表工具链真实转场数据验证修三个缺陷：① screen() 返回的 verdict
  只含 transition_ok/reasons，transition_extra 与前提判定误引 v["arm"]→KeyError，
  改从 trans_agg 同 key 取 arm/temp；② 转场预留 None（未达标且覆盖不足）或无独立
  转场覆盖的挡仍标 verified→新增 transition_disabled，缺样禁用（§2.2.4）；③ 发现
  trans1 未覆盖 fixed5（最快恢复挡，在线候选）。部分表（36轮）：fixed10|p2 与
  fixed20|p1 转场达标，usable=[10,20]，premise_met=True；g5 无转场覆盖待补。
- 2026-12-18：trans2/trans3 排队（trans1 进程退出后自动接力，<85 轮则中止待查）。
  相位依据 batch3 fixed10 实测自然降档时刻：40.0°C 约 35s、40.6°C 约 20s（quiet_max
  44.4–44.8°C，降档至 51.74%）。trans2=fg_only+fixed10 相位 40/55s duration60
  （降档后转场，24 轮）；trans3=fixed5 相位 1/2/4s duration30（早相位补覆盖，18 轮，
  fg_only 基线复用 trans1 同相位同温）。完成后冻结需求表：--cal batch3 cand1
  --trans trans1 trans2 trans3。
- 2026-12-18：run_c3 接线审查修关键 bug：fg_local 探针 CSV 原只在轮末拉取，
  控制环内 frame_guards 读空文件→foreground_known/frame_ok 恒 False→动态臂
  每拍必暂停（headroom/m3 永不运行）。修复：每拍 device.read_file(fg_remote,
  fg_local) 后再读行（与热采样 _snapshot 同节奏）。另离线冒烟 eval_c3.judgment/
  pilot_check 全路径（合成 108 轮 18 区组：交互区组 12、四顺序判定/分层 bootstrap/
  失败清单机制正确）。
- 2026-12-18：run_c3 设备兑底时限余量修复（h2 跨时钟教训）：PacedQnn.start 设备
  timeout=seconds+10，主机/设备走时差约 4%，180s 正式轮控制段+停载遥测可能
  撞兑底 rc=124。改 npu.start(duration+20)（总余量 +30s），不放宽热保护/租约。
- 2026-12-18：trans1 全量 90/90 零失败完成（n=3）。关键结果：cap@sw 全 58.72%
  （早相位无自然降档）；fixed80 全 6 组 PASS；fixed40 5/6；fixed20 5/6；
  fixed10 3/6（p1@40.0 额外 1.273pp、p2@40.6 1.734pp、p4@40.0 1.046pp 超标）。
  失败组无降档参与——是 NPU 启动/prefill 竞争+小样本噪声（fg_only 基线自身
  0.495–2.35% 波动），非降档转场效应。trans2（降档后相位 40/55s）已自动接力。
- 2026-12-18：状态条件 B 实现（§2.2.4 细化，兑现 B_refinement_note）：
  cap_optimistic_error 增 r_low 参数统计实测 cap≤51.74 行的最大乐观误差→
  B_prediction_low=0.0pp（低档保持状态迟滞回放无乐观误差）；需求表增 B_low
  列（=max(转场额外档差, 低档预测误差)）；c3_policy._demand_F 在 current_cap≤R
  时消费 B_low，cap>R 仍用全轨迹保守 B；run_c3.load_demand 透传；test_c3_policy
  t2 增 5 项回归全 PASS。注意：g10/20 B_low 仍被早相位转场额外档差 6.98 主导，
  待 trans2 低档晚相位转场数据细化；g40/80 R=58.72（无低档覆盖）低档状态
  属超出已验证范围逐挡排除（§2.2.4）。另 eval_c3 补 QNN 采用延迟诊断
  （_adoption_diag：请求→HEATINFER_PACE 事件对齐，12s 租约窗，合成验证 PASS）。
- 2026-12-18：trans2 部分评估（17/24 有效轮）关键信号：fixed10|p55@40.0 n=3
  cap@sw=51.74（满降档覆盖）额外首秒卡顿仅 0.429pp PASS；p40@40.0 n=3
  cap@sw 均值 56.39（部分轮滑前已降档）额外 0.927pp PASS；40.6 组 n=1/2 待补。
  **降档后转场本身达标**——早相位失败确系启动竞争而非降档效应。
- 2026-12-18：焦点事故：trans2 第 16–21 轮连续 6 轮失败，com.vivo.abe 系统浮窗
  （type=2038 APPLICATION_OVERLAY，疑似功耗/发热警告）抢占焦点，launch_fg
  校验拒绝启动。input keyevent BACK 清除后恢复。处置：① 设焦点守护（30s 巡检，
  检出 abe 浮窗即 BACK，日志 results/focus_guard.log）；② trans2b 排队补跑
  （同参数全 24 轮，保留原 trans2 记录，合并后成功组 n=6/失败组补齐 n=3，
  §3.3 补跑规则）。trans3（fixed5 早相位 18 轮）运行中。
- 2026-12-18：trans3 完成 18/18 零失败（fixed5 早相位，fg_only 基线复用 trans1）：
  p1/p2 全 4 组 PASS（额外 −0.134–0.858pp）；p4 两初温均 FAIL（额外 3.499/
  2.967pp，最快挡 7.78W 启动竞争最强）。g5 转场预留取跨相位最大 6.98。
  浮窗守护期内未再触发。B_low 转场预留已改 cap 条件化（transition_extra
  cap_max 参数：仅计滑动时 cap≤51.74 的组；高 cap 早相位失败属启动竞争
  不计入低档预留；无低档样本回退保守 B）。待 trans2b 补齐 40.6 组 n=3。
- 2026-12-18：run_c3.load_demand 补 §2.3 未标定逐挡排除：verified=False 或
  R/B 缺失的挡位不加载（修复前 g5 verified=False 但 R/B 有值会被 headroom
  误用）；另加 §2.2.5 前提硬门（premise_met=False 直接 RuntimeError，
  不直接跑正式轮）。合成验证：partial_t2 表加载后 g5 排除、[10,20,40,80]
  带 B_low。焦点守护重建为 heatinfer/focus_guard.sh（30s×200 巡检，只处置
  com.vivo.abe 已知事故模式），trans2b 补跑运行中（PID 1107385，首轮
  fg_only p40 r0 start_quiet=39.92 入窗）。test_c3_policy 全 PASS。
- 2026-12-18：trans2b 24/24 零失败完成（焦点守护期内未再触发）。合并评估
  trans2+trans2b（41 有效轮，c3_transition_trans2_full.json）：fixed10 低 cap
  转场全 PASS——p55@40.0 n=6 额外 −0.143pp、p55@40.6 n=5 −1.062pp、
  p40@40.6 n=4 −0.597pp（cap@sw 均 51.74）；p40@40.0 n=6 cap@sw 均值 56.39
  （部分轮滑前未降档，启动竞争）额外 1.263pp FAIL，不计入低档预留。
  **需求表冻结 c3_demand_table_v1.json**（hash cc2f1c92e4e5，185 输入文件）：
  B_prediction=6.976pp / B_low(pred)=0.0pp；premise_met=True，
  usable_downclock_gears=[5,10,20]；g10 R=51.74 B=6.98 B_low=0.0（低档
  转场达标→已降档状态可保持运行）；g5/g20 无低档转场覆盖 B_low 回退
  保守 6.98（缺样不放宽）；g40/80 R=58.72。注意：保守 B≈6.98 使
  cap>R 时 F≈58.72，headroom 与 m3 动作可能高度相似；若正式结果两臂
  几乎相同，按结束规则报告阈值覆盖与温度保护限制。
- 2026-12-18：pilot1 12/12 完成零失败：测量 12/12（帧/tps/cap_D）、控制
  4/4 动态轮 ticks、保护无硬停（quiet_max 43.554）。**结构性发现**：
  burst@40.6 区组 m3 与 headroom 均 tps=0.0（全暂停）——机械 B=6.976 使
  F≈58.72≥包络可达 cap，headroom 结构性≤m3，主假设不可检验。
  离线拆因：① 6.976pp 乐观误差全部集中在 quiet∈[41.0,41.11] 进入边界
  （设备实际进入阈≈41.0x 低于名义 41.11，模型滞后 1–4s，含 fg_only）；
  ② 在线等价回放（4s re-sync+30s min_cap，1434 窗）最大误差仍 6.976，
  但最差观测恰落 actual_min=51.744=R（trans2 已验证流畅）；③ 两处容差
  缺陷：实测 51.744>名义 51.74+1e-9 致 _demand_F B_low 分支永不触发、
  r_low 过滤漏低档行。**用户批准 B=0 细化+重冻结**。
- 2026-12-18：实施 v2-refined：① c3_policy CAP_TOL=0.01，_demand_F 低档
  分支容差修复 + 显式 B_low=None 低档未验证排除；② c3_demand_table 新增
  cap_optimistic_error_decision（在线等价回放）+ harmful_error（仅预留落在
  R 以下的观测误差；R=51.74 挡 0、R=58.72 挡 6.976/1117 窗）；转场预留仅计
  低档 PASS 覆盖（早相位高 cap 失败属启动竞争不可升 cap 预留，正式首滑
  ≥启动后 5s）；无低档转场覆盖挡缺样禁用；③ 时延口径修正：run_c3 等待环
  改 host 单调映射睡眠（pilot1 tick p95≈5s 根因：0.5s adb 轮询粒度+1Hz CSV
  量化），间隔用触发时刻新鲜 uptime；eval_c3 §4.3 顺序4 改整拍计算+通信
  P95<4s（pilot1 实测≈0.9s 达标），超时率=工作 overrun 占比（非间隔抖动）。
  t2 增 9 项回归全 PASS。**需求表 v2-refined 重冻结**（同 hash cc2f1c92e4e5）：
  g10 R=51.74 B=0 B_low=0 F=51.74 verified；g5/g20/g40/g80 缺样禁用；
  usable=[10] premise_met=True。pilot2 待跑验证两臂分岐。
- 2026-12-18：**m3 公平性缺陷修复**。pilot2 检查发现 headroom 在 cap=51.744
  低档正常运行（g10 F=51.74 H=0 可行），但 m3 臂 F=当前实测档 51.744 vs
  模型名义 min_cap 51.74 → H=−0.004，原 `H < -1e-9` 判不可行 → m3 降档后
  永久暂停（pilot2_04_m3 tps=0.0 实证），偏袒 headroom。修 c3_policy.gear_metrics
  可行性容差为 `H < -CAP_TOL`（CAP_TOL=0.01，实测频率比 vs 名义档舍入伪差）；
  t2 增 2 项回归（m3 低档 H=−0.004 容差内可行；m3 预测再降档 51.74→44.77
  仍排除，测试数据修正为真降档路径）。test_c3_policy 全部 PASS。
  pilot2 启动于修复前（模块缓存），m3 轮带旧伪差，须 pilot3（最终代码）验证。
  pilot2 部分：headroom tps=13.745（pilot1 9.651）、tick iv p95≈4.05s（时延
  修复生效）、g10 cap=51.744 低档 H=0 运行、暂停主因 predicted_touch_redline（§2.3 正常）。
- 2026-12-18：pilot2 12/12 完成零失败：测量 12/12、控制 4/4 动态轮 ticks、
  保护无硬停（quiet_max 43.493）、超时率 0。整拍 compute+comm P95 多数<0.2s
  （round04 m3 host 瞬时拥塞 spike 1.632s/compute 122ms，后续 m3 round11=5.75ms、
  headroom≈6ms 正常，transient）。**关键诊断**：burst@40.6 区组 headroom
  （round10）与 m3（round11）均 tps=0.0——headroom g10 H=0（B=0 生效允许降档）
  但 predicted_touch_redline 排除（quiet 40.87→41.586 触红线，quiet_redline 16拍+
  no_feasible_gear 11拍）；两动态臂同等热保护暂停，非 B 缺陷。主假设增益须来自
  低初温/低负载区组（read@40.0 headroom tps=13.745）。pilot2 m3 轮带旧公平性
  伪差（round04 tps=0 部分归因于此），须 pilot3（最终代码）净对比。
- 2026-12-18：pilot3 启动（最终代码含 m3 公平性修复）。首次误用 nohup 后台
  致 adb.exe interop fd 损坏（Bad file descriptor 秒失败，记忆 05bd8049）；核查
  设备零残留进程（失败于 read_quiet 早期，NPU 未启）清理空 CSV 后改用工具
  后台机制（is_background=true）重启，PID 1152812 正常 conditioning。
- 2026-12-18：pilot3 关键验证（最终代码）：**m3 公平性修复生效**——
  m3 read@40.0（round04）tps=7.856（pilot2 为 0.0），cap=51.744 低档 g10
  F=51.744 H=−0.0042 容差内 feasible=True 正常运行（低档 21 拍中 10 拍运行）。
  headroom read@40.0（round02）tps=7.75，B=0 生效（高 cap g10 F=51.74 H=6.98
  可行，预测降档 H=0 仍可行）。**结构不对称**：headroom 仅可用 g10
  （usable=[10]，未标定挡逐挡排除）热暂停多（21/29 拍）；m3 无需求限制可退
  慢挡 40/80（动作 40×6/80×6/20×3/10×1）。两臂 tps 接近——主假设可能负结果，
  符合计划“负结果有效+报告阈值覆盖限制”。pilot3 职责为测量/控制/保护/耗时
  验证（代码正确性已确认），策略胜负判定留正式 108 轮。
- 2026-12-18：**pilot3 12/12 完成零失败 + 正式冻结**。预试评估：测量 12/12、
  控制 4/4 动态轮、保护无硬停（quiet_max 44.186）、零失败。动态臂 compute
  P95≤14.7ms（≤100ms）、整拍 compute+comm P95≤0.564s（<4s）、超时率 0（<1%）——
  §4.3 顺序4 实时可用性全过。m3 read@40.0 tps=7.856（公平性修复生效）vs
  headroom 7.75；burst@40.6 headroom 1.964/m3 0.0（热保护）。**freeze_c3 全 PASS**
  （exit 0）：快环守卫 fast_loop=False、predict+decide P95=8.61ms、test_c3_policy PASS、
  需求表 usable=[10] premise_met=True。清单 c3_freeze_manifest.json：core 51d5c11、
  父 C2 2a81358、周期 4s/窗 30s、12 预试+108 正式/20 区组、15 代码+6 参数哈希、
  seed 20261218。第三步完成，进入第四步正式对照。focus_guard.sh 迭代数改可配
  （$1 默认 200）支持长时正式运行（不在冻结代码清单内）。
- 2026-12-18：**第四步启动 formal1**（冻结版本 core 51d5c11）。设备电量 100%
  满充、焦点 MainActivity；长时焦点守护 PID 1170735（1500×30s≈12.5h）。
  run_c3 --kind formal --demand c3_demand_table_v1.json --stamp formal1（后台机制
  非 nohup）PID 1170932，18 区组 108 轮×180s。首区组 formal_read_00 read@40.0
  offset0 顺序 fg_only/fixed10/headroom/fixed20/m3/current。主试仅检查数据完整性
  与安全，不看策略胜负决定提前结束；可按完整区组分夜执行（--block-filter）。
- 2026-12-18：formal1 首区组 formal_read_00（read@40.0 offset0）数据完整性
  确认：控制段 180.2s、ticks=44、有效帧≈12179、动作时序字段齐全、abort=None。
  首轮 tps：fg_only 0 / fixed10 28.35 / headroom 5.253 / fixed20 22.309 /
  m3 5.255。**headroom≈m3≈5.25**（与 pilot3 一致），远低于 fixed10/20——两动态臂
  因 predicted_touch_redline 热保护大量暂停，固定挡持续运行至硬热限。主假设
  headroom≥m3+10% 在此区组呈负结果（计划明确接受）；工程比较 headroom 亦低于
  fixed 基线。正式运行继续收集全 108 轮做 §4.3 统计判定，不因策略胜负提前结束。
- 2026-12-18：formal1 round20 fixed20（read@40.6）首个 abort=powerserve_early_exit。
  诊断：设备日志末行 "HEATINFER stop: pacing lease ended"，rc=75 合作停载（非崩溃）；
  18 次 HTP 运行、rpc_errors=[]、completed_tokens=4063、quiet_max 43.418。ticks=41
  无>12s 发布间隙（max 7.13s），末拍 rel_t=176.9 发布 gear20，控制环 180s 退出后
  teardown 期间设备 12s 租约到期——控制末端租约时序边界效应（跨时钟速率差，
  记忆 ba34cb15）。tps=20.374 略低于其他 fixed20 轮（末端~2s 零产出）。按 §3.3
  合作停载计失败但数据可用不删除；运行中不改冻结代码，监控是否复发。
- 2026-12-18：formal1 推进至 28/108 轮（read_00–03 完整 + read_04 进行中），
  RUN/GUARD 存活，early_exit 仍仅 round20 一次无复发，无新增失败。read 区组
  headroom vs m3 逐区组：read_00 5.253≈5.255、read_01 1.318>0.0、read_02
  3.907>2.622、read_03 1.27<3.91——互有高低、整体极低，主假设负结果趋势稳定；
  fixed10≈28 / fixed20≈22 远高于动态臂；各臂 jank 均值≈1.0–1.4% 前台质量稳定。
  所有轮 frames≈12k、ticks≈44、duration 180s，采集无损坏。
- 2026-12-18：**代表轨迹绘图交付物就绪**（§5 第四步）。新增离线分析脚本
  heatinfer/plot_c3_trajectory.py（不在 freeze_c3 CODE_FILES 冻结清单内，不影响
  正式运行冻结版本）：6 面板=实际 cap/需求线 F/预测最低 cap、余量 H、温度+保护
  阈值、挡位(生效/请求)、逐段卡顿+滑动标记、累计 token。数据源 ticks.json
  (per_gear F/H/min_cap)+fg_csv(gfx 差分)+actions_csv+设备 decode 日志(按 PACE
  事件时间归因累计 token，保守口径)。已拉取 read_00 区组 headroom/m3 设备日志并
  生成 c3_traj_c3run_formal1_02_headroom.png / _04_m3.png。read_00 headroom 轨迹
  揭示负结果机制：quiet 越过 41.11°C cap 转档阈值后 cap 58.72→51.74（H 6.98→0），
  随后 predicted_touch_redline 使大部分控制期暂停（挡位大段 −1），累计 token 仅
  前~57s 增至 956 后持平；滑动首秒卡顿有单窗尖峰（1s 窗帧数少所致），全程均值
  1.301%。标签用英文（系统无 CJK 字体），报告正文中文。
- 2026-12-18：**formal1 在 35/108 轮崩溃（外部连接故障）**。round35 fixed20
  （read_05）控制段末尾 `fg_script.wait(timeout=30)` 抛 subprocess.TimeoutExpired
  （adb shell 启动/返回瞬时挂起，前 34 轮均正常）；run_c3.main 仅捕获 RuntimeError
  致未处理异常退出整 run。round35 未写 round.json（35 个=rounds0–34），NPU 已
  合作 stop。清理：设备残留 sampler.sh(32290)/c3_fg_probe.sh(10946) kill、
  runflag 移除；本地孤儿 adb(1228045/1228459) kill。按 §3.3 外部连接故障补跑一次、
  保留原记录，**不改冻结代码**：续跑 formal1r（--block-filter read_05+burst_06–11+
  cpu_ui_12–17，13 区组 78 轮，PID 1230786）。新增 merge_c3.py（非冻结）按协议
  canonical 索引 (block_id,arm) 将续跑轮 symlink 补齐 formal1 缺失槽位（已有轮保留），
  使冻结 eval_c3 按单一 stamp 读完整 108 轮。另新增 report_c3.py（非冻结）生成
  §4.3 markdown 报告+逐轮/配对 CSV（含全部原始配对值、分层、0.5/1/2pp 敏感性），
  已在 pilot3 数据验证格式。若续跑再崩同法再续+合并。
- 2026-12-18：**formal1r 在 12/78 轮二次崩溃（另一类外部瞬时故障）**。burst_07
  调理期 read_state→load_csv→parse_tis 读到截断 CSV 行（`pair.split(":")` 仅 1 值）
  抛 ValueError；与首次 adb 挂起 TimeoutExpired 不同，属采样瞬时损坏。burst_06
  已完整 6 臂、read_05 fixed20 补跑完成（tps22.038/jank1.049）。两类故障均非策略/
  冻结代码缺陷，但 run_c3 无容忍致整 run 退出。改用**外部监督器** supervise_c3.py
  （非冻结）自动接力：统计 base+各 attempt 已完成臂→--block-filter 仅跑未完成
  区组（整块重试）→子进程退出后清理设备/本地残留采样→自动重启（max 10 次）。
  子进程 Popen 继承工具后台 stdin 保 adb interop。监督器接力#0 stamp=formal1a
  跑 burst_07–11+cpu_ui_12–17（11 区组 66 轮，run_c3 PID 1249990），正确跳过
  已完成 read_05/burst_06。完成后 merge_c3 --resume formal1r formal1a … 补齐 108 槽。
- 2026-12-19：**cpu_ui 阶段系统性崩溃 → 设备重启修复**。formal1a 完成 burst_07–11
  （30 轮）+cpu_ui_12 fg_only（共 31 轮）后，cpu_ui 区组反复在控制段末
  `fg_script.wait(timeout=30)` 抛 TimeoutExpired；监督器接力 formal1b/c/d/e 各仅
  0/1/0/0 轮，整块重试不收敛。诊断：远程 c3_fg_script.sh 实际已跑完（actions CSV
  actual_rel_t 与 planned 偏差<0.2s），但 4 核 CPU 负载下长连接 adb.exe shell 在
  teardown 挂死致主机 wait 超时——根因为设备 6+ 天 uptime（533000s）后 adb/USB
  interop 退化，非策略/冻结代码缺陷。处置（不改冻结代码）：①停监督器+run_c3、
  清理设备/本地残留；②`adb reboot` 重启设备（uptime 归零，boot_completed=1，
  adb 响应 0.13s）；③修 supervise_c3.py（非冻结）三处：设备 pkill 用括号 trick
  （sampler[.]sh）避免 sh -c 包装自杀致 rm/echo 不执行、接力间 adb kill-server/
  start-server 清除挂死长连接、stamp 字母从已占用最大字母后续接（修复重启监督器
  误复用 formal1a 覆盖原 31 轮 burst 数据的碰撞 bug，改用 used_letters 跳过已占用）。
  重启监督器（PID 1308358，--prior formal1r formal1a–e，max-launches 16）接力#0
  stamp=formal1f 跑 cpu_ui 6 区组 36 轮（run_c3 PID 1308453）。**重启修复验证**：
  formal1f 首轮 cpu_ui_12 fg_only 干净完成（condition 708s 冷机预热→control@878.9→
  recovery@1059.3，fg_script.wait 无超时，quiet0=40.09 jank1.36 ticks44 abort=None）。
  冷机首轮调理较慢（~12min，900s 限内），后续轮设备已暖调理加快。注：旧 finalize
  接力链（等 PID 1249966）因监督器被 kill 提前触发，已产出 73 轮部分报告（无害），
  cpu_ui 完成后手动重跑 finalize_c3。焦点守护重启 PID 1307785（2400×30s≈20h）。
- 2026-12-19：**第四步结项（用户决定接受 cpu_ui 不完整，收尾报告）**。重启后
  cpu_ui NPU 臂仍偶发 input swipe 挂死（formal1f/g/h 各仅 fg_only；formal1j 凑齐
  cpu_ui_12 的 fixed10/headroom/fixed20/m3 4 臂后 m3 后崩溃，含 2 次热保护
  hard_limit 停载）——确认挂死为概率性（非完全确定），但整块重试收敛太慢。
  用户选择按计划 §3.3 接受 cpu_ui 不完整、不改冻结代码/刺激，收尾报告。停监督器
  及孤儿 run_c3（formal1j PID 1319247，父被 kill 后存活续跑，已清理）。**最终数据**：
  merge 补齐 77/108 轮、13 区组：**12 完整区组（read_00–05 + burst_06–11，72 轮）**
  + cpu_ui_12 部分（5/6 臂，缺 current）；cpu_ui_13–17 缺失。冻结完整性核查：15 代码
  哈希全部一致（core 51d5c11，usable=[10]），本会话仅改非冻结 supervise_c3/report_c3。
  **§4.3 判定**（eval_c3 冻结口径，场景×温度等权 bootstrap seed20261218）：
  ① 前台质量 PASS（headroom vs fg_only 上界95=−0.079pp、vs m3=0.064pp，均≤1pp，
  0.5/1/2pp 敏感性均 PASS）；② **主假设 FAIL（负结果）**：汇总口径比值减一=−0.280
  CI[−0.336,−0.171]（被部分 cpu_ui_12 拉低，该区组 headroom 暂停率97.7%→tps=0）；
  **完整 read+burst 区组敏感性**比值减一=+0.0801 CI[−0.0035,+0.2435]、绝对差=−0.436
  tok/s CI[−1.080,+0.227]——点估计小且 CI 含 0，未达 ≥10% 且下界>0；③ 工程比较 NO
  （headroom 吞吐低于 current/fixed10/fixed20，增益为负）；④ 实时：整拍 P95=1.422s<4s
  PASS、超时率 0%<1% PASS，但模型 P95 max=121.28ms>100ms FAIL（多轮 burst/read 亦
  ≈110ms，非仅 cpu_ui，属单拍模型计算偶发超阈，整拍预算宽裕）。失败 4：round20
  合作停载 + burst_10/cpu_ui_12 fixed10/fixed20 热保护 hard_limit，均保留原记录。
  **交付物**：results/c3_report_formal1.md（含数据完整性/完整区组敏感性/负结果讨论）、
  c3_per_round_formal1.csv（77 轮）、c3_paired_formal1.csv（98 行原始配对）、
  c3_eval_formal1.json；代表轨迹 6 幅（read_00/burst_06/cpu_ui_12 × headroom/m3）：
  c3_traj_c3run_formal1_02_headroom/_04_m3、c3_traj_c3run_formal1r_08_headroom/_10_m3、
  c3_traj_c3run_formal1j_02_headroom/_04_m3。**结论**：允许 CPU 降档的 headroom 策略
  在前台流畅约束下未带来显著后台吞吐增益（负结果，主假设不成立）；前台质量门槛
  通过（未恶化流畅）；机制为 cap 转档阈值+predicted_touch_redline 致大部分控制期
  暂停。cpu_ui 场景因冻结脚本 input swipe 在 NPU+负载下挂死未能完整，单列限制。
- 2026-12-20：**C3v3 针对性改进六阶段全完成**。Phase 1 修正 paired_bootstrap 零吞吐
  分层排除（ratio-of-grand-means），formal1 完整 12 区组由 +8.01%（6 区组）修正为
  **−18.25% CI[−36.08%,+13.26%]**；Phase 4 量化 30s 窗虚报（613 次 no_feasible_gear
  中 594 次实际未触线 = 96.9%），短窗回放运行率 25.6%→46.6%，**HORIZON_S 30→12**；
  Phase 2 慢挡转场 9/9 PASS（max_jank ≤0.348pp），demand v2 usable=[10,20,40,80]
  （B_low 因 exit=41.0°C 高于窗口仍未验证）；Phase 3 固定臂统一 41.5°C 暂停
  （fixed_thermal_pause）+ 重冻结 **c3_freeze_manifest_v3.json ALL PASS**；Phase 5
  新增 running_tps/running_seconds，首交互窗真因为探针实际间隔≈1.2s，改为两侧
  样本差分后离线重算使有效率 **3/24→24/24**（其余指标逐位一致）；Phase 6 跑完
  **24/24 轮零失败**（read×4 + burst×4 @40.0°C，headroom/m3/fixed10）。**v3 判定**：
  前台质量 PASS（上界95=0.232pp）、实时全 PASS（模型 P95 96.26ms，formal1 的 121ms
  FAIL 已修复）、**主假设仍 FAIL**（汇总 +7.15% CI[+1.78%,+13.26%]，read +4.13%、
  burst +13.63%）、工程比较 vs fixed10 NO（−3.011 tok/s）。机制：headroom 暂停率
  91.95%→57.25%、tps 1.803→11.813；fixed10 加热保护后 tps 28.377→14.824、峰值
  45.371→42.039°C；三臂暂停率趋同（54–57%）说明 1.5°C 热预算是共同物理约束，
  剩余差距来自 headroom 32.4% 运行拍落在慢挡。**结论：负结果保留，但证明 formal1
  的大幅负增益主要是统计缺陷+过保守窗+挡位退化+基准热约束不对等造成的假象**。
  详见下节「C3v3 针对性改进」与 results/c3v3_pilot_summary.json。formal1 原始数据/
  eval/CSV 与 C2 冻结参数全程未动。
  
---

## C3v3 针对性改进（v3 迭代，六阶段全完成）

动机：formal1 负结果保留，但复核发现三个设计/统计缺陷使该负结果不足以否定
「性能余量」方向：① 零吞吐分层排除使 +8.01% 仅基于 6/12 完整区组；② headroom
退化为 {10ms, pause} 二动作控制器（118/121 次运行用了不可用挡位）；③ 固定臂无
41.5°C 暂停（峰值 44.46°C），不是同等热约束基准。C2 冻结参数/接口全程未动。

### Phase 1 离线统计修正（P0）

- `eval_c3.py paired_bootstrap` 主统计改为 **ratio-of-grand-means**：先层内平均各臂
  tps，再汇总各臂层均值的总均值求比值减一；绝对差（mean of per-block diffs）保留
  为辅助统计且全部层参与。层内某臂均值=0 时该层只报绝对差，**不再排除整层**。
- 重分析 formal1（不重采数据）：完整 12 区组比值减一 **−18.25% CI[−36.08%, +13.26%]**
  （4 层），绝对差 −0.436 tok/s CI[−1.080, +0.227]（不变）。旧版 +8.01% 仅 6 低温
  区组、高温层全丢，正结果被人为放大。汇总 13 区组口径 −28.15% CI[−43.01%, −4.65%]。
- 产物：`c3_formal1_corrected_eval.json`、`c3_formal1_audit.json`（`audit_c3_formal1.py`
  可复现逐层均值表/全 12 区组 bootstrap/决策分布）；`c3_report_formal1.md` 完整区组
  敏感性节与讨论节已同步修正口径。**formal1 原始数据/eval json/CSV 未修改**。

### Phase 2 慢挡转场验证（P0，设备）

- 新建 `c3_transition_v3.py`，trans 场景（静读 settling 后首滑，swipe_t=2s），
  gears 20/40/80 各 3 次独立转场，**9/9 轮零失败**：gear20 max_jank=0.348pp、
  gear40=0.232pp、gear80=0.294pp，均 ≤1pp 且 completion 达标。
- **迟滞限制（按计划 §2.3 预案处理）**：`perf_headroom_params.json` 中 quiet 传感器
  cap=51.74% 的 entry=41.11°C、**exit=41.0°C**，高于实验窗口 40.0–40.6°C，故无法在
  该窗口维持 cap=51.74%。接受 **cap=58.72% 态**验证，结果填入 B（高 cap 转场预留），
  **B_low 仍为 None**（低 cap 态未验证）并在需求表 note 中明确记录。
- 产物：`c3trans_v3trans_*_round.json`（9 轮）、`c3trans_v3trans_summary.json`、
  **`c3_demand_table_v2.json`**：usable_gears=[10,20,40,80]，g20 R=51.74/B=0.0、
  g40/g80 R=58.72/B=0.0，verified=True；g5 仍 verified=False（入热最大，未验证）。
  headroom 由二动作恢复为 **4 挡 + 暂停**。

### Phase 3 统一热保护 + 重冻结（P0）

- `run_c3.py` 固定臂分支：`pause_quiet`（quiet ≥ 41.5°C）时 `action=-1,
  reason="fixed_thermal_pause"`，与动态臂共享同一热约束；固定臂成为「同等热保护
  下的恒定挡基准」。current 臂经核查已用 `REDLINE_C=41.5`（Scheduler 初始化），无需改。
- `freeze_c3.py` 增 `--version`/`--protocol`，CODE_FILES 纳入 `audit_c3_formal1.py`、
  `c3_horizon_study.py`、`c3_transition_v3.py`（18 件），DEMAND_FILE→v2，
  v3 默认协议→`experiments/c3_protocol_v3_pilot.json`。
- **`c3_freeze_manifest_v3.json` / `c3_freeze_report_v3.json`：ALL PASS**
  （快环守卫 PASS、test_c3_policy PASS、predict+decide P95=76.71ms ≤100ms、
  需求表 premise_met=True）。manifest 记录 `v3_changes` 与 horizon_s=[30,12]。
- 注：freeze 的 `usable_gears` 按「允许降档」严判（R < INIT_CAP 58.72）得 [10,20]；
  需求表 `usable_gears=[10,20,40,80]` 指「转场已验证可调度」，两者口径不同不矛盾。

### Phase 4 预测窗保守性研究（P1，离线）

- 逐拍回放 formal1 headroom（925 ticks，856 暂停 = 92.5%）：**613 次 no_feasible_gear
  暂停 100% 由 gear 10 的 predicted_touch_redline 导致**，其中 **594/613（96.9%）
  后续 8s 实际未触线**（future_quiet_max 均值 41.329°C、p95 41.482°C < 41.5°C）
  → 30s 窗把「未来可能触线」当成「现在必须暂停」，大量机会被浪费。
  产物 `c3_formal1_pause_analysis.json`。
- 新建 `c3_horizon_study.py`：对 formal1 每轮 ticks 重放 `cp.predict + cp.decide`，
  horizon=4/8/12/30s 反事实对比（纯离线，不改实际执行）。运行率
  **4s 49.5% / 8s 48.5% / 12s 46.6% / 30s 25.6%**——短窗几乎翻倍。产物
  `c3_horizon_study.json`（含「乐观上界」声明：回放用原始轨迹，短窗多运行会改变实际温度）。
- **决策落地：`c3_policy.HORIZON_S` 30 → 12**（保留 4s 控制周期，每拍重决策）。

### Phase 5 测量精度改进（P1）

- **5.1 真实 token 计数**：核查 `PacedQnn.stop()` 的 `completed_decode_tokens` 为设备
  实际完成 decode 数，不含暂停期产出；`effective_tps = tokens / 控制期墙钟秒`（含
  暂停，是公平配对比较口径）。新增 **`running_seconds`**（`gear_segments` 中 gear≠−1
  的段与控制期交集合计）与 **`running_tps`**（tokens / 运行期秒，排除暂停稀释，
  仅作辅助诊断，不替换主指标）。
- **5.2 首交互帧**：先加 `start_fg_script` 的 probe 就绪等待（≤5s）。实测仍只有
  1/12 burst 轮有效 → 进一步定位真因：**1Hz 探针实际间隔≈1.2s（dumpsys 开销）**，
  旧判据「[first, first+1.0/1.5] 内 ≥2 样本」几乎总只有 1 样本。改为**括住首滑的
  两侧样本差分**（base=首滑前最后样本，end=首滑后 ≥1.0s 首样本），并如实记录
  `first_window_s` / `first_window_n`，不假装 1s 窗。
- 新建 `c3_recompute_metrics.py`：用修正后的冻结代码对已采 24 轮**离线重算派生
  metrics**（原始 sampler/fg/actions CSV 与 phases 完全不动），逐字段比对证明
  **除首交互窗 3 个字段外其余指标逐位一致（非预期变化 0）**，首交互有效
  **3/24 → 24/24（burst 12/12）**。产物 `c3v3_v3pilot_metrics_recompute.json` +
  `c3v3_v3pilot_metrics_original.json`（原 metrics 备份）。
- 限制：各臂窗长 1.8–2.5s 不等，首交互卡顿只作诊断参考，**不入 §6.2 门槛判定**
  （门槛用全控制期 jank_pct 增量）。burst 首交互窗均值：headroom 1.929% <
  m3 2.255% < fixed10 2.568%。

### Phase 6 小规模配对验证（P2，设备，24/24 轮零失败）

协议 `experiments/c3_protocol_v3_pilot.json`：read×4 + burst×4 区组 @40.0°C，
3 臂拉丁方（headroom / m3 / fixed10 含热保护），duration=180s、recovery=30s、
phase_offset=rep%4，共 24 轮，全部用 C3v3 冻结 bundle + demand v2 + horizon 12。

**§4.3 判定（`c3_eval_v3pilot.json`，8 区组 / 4 交互区组，零失败）**

| 门槛 | 结果 | 判定 |
|---|---|---|
| 前台质量 headroom−m3 卡顿增量上界95 | **0.232pp** ≤1pp（0.5/1/2pp 敏感性均 PASS） | **PASS** |
| 前台质量 headroom−fg_only | 本协议无 fg_only 臂 | 证据不足 |
| 主假设 比值减一 ≥10% | **+7.15%** CI[+1.78%, +13.26%] | **FAIL** |
| 主假设 配对增益下界 >0 | +0.204 tok/s CI[+0.204, +1.396] | PASS |
| 工程比较 vs fixed10 | −3.011 tok/s CI[−3.840, −2.179] | **NO** |
| 实时 模型 P95 ≤100ms | **96.26ms**（formal1 121.28ms FAIL → 修复） | **PASS** |
| 实时 整拍 P95 <4s / 超时率 <1% | 1.588s / 0% | **PASS** |

**分场景（headroom vs m3，同口径 bootstrap）**

| 场景 | 区组 | 比值减一 | 比值双侧95% | 绝对差 tok/s | §6.2 双条件 |
|---|---|---|---|---|---|
| read@40.0 | 4 | **+4.13%** | [+0.40%, +8.38%] | +0.622 [+0.064, +1.179] | **FAIL**（<10%） |
| burst@40.0 | 4 | **+13.63%** | [+0.43%, +29.37%] | +0.956 [+0.033, +1.935] | PASS（点估计达门槛且下界>0） |

**臂级均值（8 轮/臂）与 formal1 机制对照**

| 臂 | v3 effective_tps | v3 暂停率 | v3 running_tps | v3 quiet_max | formal1 tps | formal1 暂停率 | formal1 quiet_max |
|---|---|---|---|---|---|---|---|
| headroom | **11.813** | 57.25% | 27.507 | 41.663°C | 1.803 | 91.95% | 44.15°C |
| m3 | 11.024 | 55.35% | 24.099 | 41.605°C | 2.307 | 78.45% | 43.951°C |
| fixed10 | **14.824** | 54.16% | 32.825 | **42.039°C** | 28.377 | **0%** | **45.371°C** |

（formal1 为六臂三场景含 40.6°C 层与部分 cpu_ui，协议不同，仅作机制对照，
不可把差异归因于单一改动。详见 `c3v3_pilot_summary.json` 的 `formal1_baseline.caveat`。）

**机制归因（逐拍 339 headroom ticks / 347 m3 / 347 fixed10）**

1. **短窗 + 多挡确实解除了压制**：headroom 暂停率 91.95% → 57.25%，tps 1.803 →
   11.813（6.5×）；可行挡集合出现 `10,20,40,80`（61 拍）与 `10,20`（64 拍），
   不再是 formal1 的二动作退化。运行挡分布 10:98 / 20:39 / 40:8。
2. **统一热保护把固定臂拉回同一约束**：fixed10 出现 **188 次 fixed_thermal_pause**，
   暂停率 0% → 54.16%，tps 28.377 → 14.824，quiet_max 45.371 → 42.039°C。
   headroom 与 fixed10 的差距由 formal1 的 −26.66 tok/s 收窄到 **−3.01 tok/s**。
3. **剩余差距来自挡位选择而非暂停**：三臂暂停率已相近（54–57%），说明 41.5°C
   红线相对 40.0°C 工作点只有 1.5°C 热预算，是共同的物理约束。headroom 有
   **32.4% 运行拍落在 ≥20ms 慢挡**（cap 降到 51.74% 后 gear10 受 min_cap_below_F
   限制），而 fixed10 始终用最快可用挡 10 → running_tps 32.825 vs 27.507。
   m3 慢挡占比更高（57.4%）故 running_tps 最低（24.099），这正是 headroom 相对
   m3 +7.15% 的来源。
4. **12s 窗下 predicted_touch_redline 多为真实触线**：194 次暂停中 167 次
   no_feasible_gear，gear10/20 全部因 predicted_touch_redline 被否；与 formal1
   的 96.9% 虚报不同，短窗把「虚报」挤掉后剩下的主要是热预算确实不足。
   gear5 仍 uncalibrated（194/194），未纳入调度。

**结论（§6.2）**：主假设 **仍 FAIL**——read 主判据 +4.13% 未达 ≥10%；汇总 +7.15%
亦未达门槛，尽管配对增益下界已 >0。按计划「负结果同样有效」保留结论：**在该设备
（V2329A / 8Gen3）+ 闲鱼 MainActivity 120Hz 前台 + 41.5°C 暂停红线组合下，允许
CPU 降档的 headroom 策略未能取得 ≥10% 的显著后台吞吐增益，且仍显著劣于同等热
保护下的恒定 fastest 挡 fixed10**。但 v3 同时证明：formal1 的 −18.25% 中有相当部分
是**统计缺陷 + 30s 过保守窗 + 挡位退化 + 基准热约束不对等**造成的假象，修正后
增益由负转正（+7.15%，下界>0），burst 场景甚至达 +13.63%。方向不是「完全无余量」，
而是「余量小于工程门槛，且被热预算与 cap 转档迟滞吃掉」。

**限制**：① 每场景仅 4 区组，CI 宽，仅供该设备工程判定；② 仅 40.0°C 单层，
未覆盖 40.6°C 高温层；③ B_low 未验证，低 cap 态慢挡仍不可用；④ 无 fg_only /
current / fixed20 臂，前台绝对达标与工程替换比较证据不足；⑤ gear5 未标定。

**v3 交付物清单**

- 代码：`audit_c3_formal1.py`、`c3_horizon_study.py`、`c3_transition_v3.py`、
  `c3_report_v3.py`、`c3_recompute_metrics.py`；改动 `eval_c3.py`（统计口径）、
  `run_c3.py`（固定臂热保护 + demand 默认 v2）、`c3_policy.py`（HORIZON_S=12）、
  `c3_calibrate_fg.py`（running_tps + probe 就绪 + 首交互窗）、`freeze_c3.py`
  （版本化 + 协议选择）、`report_c3.py`（`--protocol` 协议驱动完整性/数据驱动讨 论，
  不给该参数时沿用 formal1 专用**叙事**口径；注意统计仍走 v3 修正后的
  `paired_bootstrap`，故 formal1 报告**不能**由 v3 代码逐字节重生成，详见下文
  「Core 同步」节）、`c3_pause_analysis.py`（固化 Phase 4.1，原为内联分析无脚本）。
- 数据/报告：`c3_formal1_corrected_eval.json`、`c3_formal1_audit.json`、
  `c3_formal1_pause_analysis.json`、`c3_horizon_study.json`、
  `c3trans_v3trans_*_round.json`（9）、`c3trans_v3trans_summary.json`、
  `c3_demand_table_v2.json`、`c3_freeze_manifest_v3.json`、`c3_freeze_report_v3.json`、
  `experiments/c3_protocol_v3_pilot.json`、`c3run_v3pilot_*_round.json` + `_ticks.json`
  （各 24）、`c3run_v3pilot_summary.json`、`c3_eval_v3pilot.json`、
  `c3_report_v3pilot.md`、`c3_per_round_v3pilot.csv`、`c3_paired_v3pilot.csv`（32 行）、
  **`c3v3_pilot_summary.json`**、`c3v3_v3pilot_metrics_recompute.json`、
  `c3v3_v3pilot_metrics_original.json`。
- 不变量核查：formal1 的 `c3_eval_formal1.json` / `c3_per_round_formal1.csv` /
  `c3_paired_formal1.csv` 与已入库 Core 副本**逐字节一致**；`c3_report_formal1.md`
  仅含 Phase 1.2 有意修正的敏感性/讨论节；C2 冻结参数 6 件哈希未动；v3 重冻结后
  除 `freeze_c3.py` 自身与新增 `c3_transition_v3.py` 外，**采集期运行时文件哈希
  全部未变**（`c3_calibrate_fg.py` 的首交互窗修正属派生指标，已用离线重算证明
  其余指标逐位一致）。

### Core 同步（2026-12-20，升级 v3 + 归档 formal1）

经用户选定「升级 v3 + 归档 formal1 冻结版」路线同步进 `HeatInferCore`，共 **257 文件**。

- **冲突与处理**：v3 改动了 formal1 冻结清单 15 件中的 5 件（`eval_c3` / `c3_policy` /
  `run_c3` / `c3_calibrate_fg` / `freeze_c3`）另加清单外 `report_c3`。直接覆盖会破坏
  Core 已入库的 formal1 哈希零失配验收，故**覆盖前**将这 6 件原样归档到
  `archive/c3_formal1_frozen/`（附 `_archive_index.json` 与 README）。其余 10 件 v1
  冻结代码 v1/v3 逐字节未变，仍在 `heatinfer/`，不重复归档。因此
  **v1 清单 15 件 = 归档 5 + `heatinfer/` 10**，两套 bundle 在 Core 内各自零失配。
- **严禁反向覆盖**：`power_model.py` / `scheduler.py` 保持 **Core 精简版**（主仓的
  BatteryPower 影子模式与 BodyRC 双热容扩展均未上线调度器，属被排除的中间探索）；
  `device.py` / `collector.py` / `freeze_c2.py` / `sampler.sh` 本就一致。同步脚本对
  这 6 件做了覆盖前后哈希断言，**全部未变**。C3 只依赖精简版已有的 `load_csv` /
  `load_npu_gears` / `PacedQnn` / `gfx_stats` / `Scheduler` 符号。
- **代码**：6 件改动 + 6 件新增（`audit_c3_formal1` / `c3_horizon_study` /
  `c3_transition_v3` / `c3_report_v3` / `c3_recompute_metrics` / **`c3_pause_analysis`**）。
  后者为本次新增，固化 Phase 4.1（原先内联产出、无脚本，属可复现性缺口）。
- **数据**：protocol v3_pilot、demand v2、v3 冻结 manifest/report、16 件分析/评价产物、
  逐轮 **227 文件**（formal1 eval 引用 77 轮 ×2 = 154，v3pilot 24×2 = 48，v3trans 9，
  另补 **8 个 headroom 采集轮 ×2 = 16**）。补这 8 轮的原因：`c3_pause_analysis` 与
  `c3_horizon_study` 的 pattern 匹配**全部 21 个 headroom ticks**（含未被 eval 采用的
  预试/重试），只同步 eval 引用轮会使 Core 内只匹配 13 个，无法复现 925 拍 / 613 次
  预测触线 / 96.9% 虚报与 horizon 对比表。主仓其余 84 个非 headroom 预试/废弃文件
  按 Core 精简纪律不入库；`*.log` 由 .gitignore 排除。
- **Core 内实测验证**：v3 清单 18 代码 + 6 参数、v1 清单 15 代码 + 6 参数**均零失配**，
  两套 protocol/demand sha OK；22 模块 import 全 OK（`__file__` 确认来自 Core）；
  `test_c3_policy` 全 PASS；`eval_c3 --stamp v3pilot`、`report_c3 --stamp v3pilot
  --protocol`、`c3_report_v3`、`audit_c3_formal1`、`c3_pause_analysis` 重算产物
  **逐字节一致**；`c3_horizon_study` 除 `elapsed_s` 运行耗时字段外逐字节一致。
- **formal1 报告可复现性（准确口径）**：`c3_report_formal1.md` 是「旧冻结代码正文 +
  Phase 1.2 手工增补修正节」混合体，增补内容不在任何版本代码中。实测：用**归档 v1
  代码**重生成 diff **21 行**（全部为增补节，正文其余逐字节一致，并复现旧缺陷值
  `+0.0801`）；用 **v3 代码**重生成 diff **25 行**（21 行增补 + 4 行统计口径：v3
  保留全部层 `层=5`/`-0.281`，旧版排除零吞吐层 `层=3`/`-0.280`）。两个 formal1 CSV
  不含 bootstrap 统计量，新旧代码重生成均逐字节一致。隔离验证环境跑完后已核对
  Core 内 9 件关键产物与主仓权威原件全部 SAME，并清理临时环境。
- **pause_analysis 口径透明化**：`wasted` 默认沿用原口径——轮末 **12 拍**无后续样本、
  不可验证，按「未触线」计入，故 **594/613=96.9% 是乐观上界**；新增 `--strict` 给出
  仅计可验证拍的 **582/613=94.9%**。默认口径逐字节复现既有产物，两口径均已实测。
  该乐观性不影响 §4.3 决策方向（严格口径下仍有 94.9% 虚报）。
