#!/usr/bin/env python3
"""C3 final 候选 B 决策离线测试 (§3B, 不触设备)。

覆盖: A 优先 / B 触发 / 守卫暂停不触发 / 触线不触发 / 旧挡快于候选排除 /
strict_twin F_strict 共用资格 / preds_b=None 退化纯 A / 低档 20ms 开放授权。
用法: python3 -B heatinfer/test_c3_final_b.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import c3_policy as cp  # noqa: E402
import c3_profile as pf  # noqa: E402
import c3_final_policy as fp  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
FINAL_DIR = os.path.join(RESULTS, "c3_final")
N = int(fp.HORIZON_S) + 1
NB = int(fp.B_HORIZON_S) + 1
GUARDS = {"quiet": 40.0, "foreground_known": True, "switch_confirmed": True,
          "frame_ok": True, "quality_ok": True}


def entry(min_cap, tmax, n=N):
    return {"cap_path": [min_cap] * n, "temperature_path": [tmax] * n,
            "min_cap": min_cap, "uncertain": False, "ood": False,
            "hard_throttle": False}


def preds(gears_cap, tmax=40.0, n=N):
    per = {g: entry(c, tmax, n) for g, c in gears_cap.items()}
    per[-1] = entry(pf.HIGH_CAP_TIER, tmax, n)
    return {"per_candidate": per, "action": None}


def main():
    profile = pf.load_profile(os.path.join(FINAL_DIR, "c3_demand_table_final.json"))
    assert profile is not None, "须先跑 c3_low20_open.py 生成 final 需求表"
    hi, lo = pf.HIGH_CAP_TIER, pf.LOW_CAP_TIER
    n_pass = 0

    def check(name, cond):
        nonlocal n_pass
        assert cond, f"FAIL: {name}"
        n_pass += 1
        print(f"  ok {name}")

    # 1. A 有可行挡 → A 优先, B 不触发。
    pa = preds({5: hi, 10: hi, 20: hi, 40: hi, 80: hi})
    pb = preds({10: hi, 20: hi}, n=NB)
    d = fp.decide_a_b("headroom_final", pa, -1, hi, profile, GUARDS, preds_b=pb)
    check("A_priority", d["action"] == 10 and not d["b_used"])

    # 2. A 全挡预测触线 (no_feasible) + B 短动作可行 → (10, 8.0)。
    pa_touch = preds({5: hi, 10: hi, 20: hi, 40: hi, 80: hi}, tmax=41.6)
    d = fp.decide_a_b("headroom_final", pa_touch, -1, hi, profile, GUARDS,
                      preds_b=pb)
    check("B_trigger", d["action"] == (10, fp.SHORT_RUN_S)
          and d["reason"] == "b_short_run" and d["b_used"])
    check("B_diag", d["b"]["triggered"] and d["b"]["feasible"] == [10, 20])

    # 3. 守卫暂停 (质量失败) → B 不触发。
    g_bad = {**GUARDS, "quality_ok": False}
    d = fp.decide_a_b("headroom_final", pa_touch, -1, hi, profile, g_bad,
                      preds_b=pb)
    check("guard_pause_no_B", d["action"] == -1 and not d["b_used"]
          and d["b"]["reason"].startswith("guard_pause"))

    # 4. 已触线 → B 不触发 (守卫 quiet_redline)。
    g_hot = {**GUARDS, "quiet": 41.6}
    d = fp.decide_a_b("headroom_final", pa_touch, -1, hi, profile, g_hot,
                      preds_b=pb)
    check("redline_no_B", d["action"] == -1 and not d["b_used"])

    # 5. 旧挡 10 快于候选 20 → 20 排除; 10 同挡延续允许。
    d = fp.decide_a_b("headroom_final", pa_touch, 10, hi, profile, GUARDS,
                      preds_b=pb)
    check("old_gear_faster_excluded",
          d["b"]["per_gear"][20]["reason"] == "old_gear_faster_than_candidate"
          and d["action"] == (10, fp.SHORT_RUN_S))

    # 6. B 预测也触线 → 无可行短挡, 维持 A 暂停。
    pb_touch = preds({10: hi, 20: hi}, tmax=41.6, n=NB)
    d = fp.decide_a_b("headroom_final", pa_touch, -1, hi, profile, GUARDS,
                      preds_b=pb_touch)
    check("B_no_feasible", d["action"] == -1
          and d["b"]["reason"] == "b_no_feasible_short_gear")

    # 7. strict_twin 共用 B 资格, F_strict=max(F,cap): cap=hi 时 F=51.74→58.72,
    #    min_cap=58.72 → H=0 仍可行; min_cap 跌破 cap → 不可行。
    d = fp.decide_a_b("strict_twin", pa_touch, -1, hi, profile, GUARDS,
                      preds_b=pb)
    check("strict_twin_B_H0", d["action"] == (10, fp.SHORT_RUN_S)
          and abs(d["b"]["per_gear"][10]["F"] - hi) < 1e-9
          and abs(d["b"]["per_gear"][10]["H"]) < 1e-9)
    pb_low = preds({10: lo, 20: lo}, n=NB)
    d = fp.decide_a_b("strict_twin", pa_touch, -1, hi, profile, GUARDS,
                      preds_b=pb_low)
    check("strict_twin_B_below_cap", d["action"] == -1
          and "min_cap_below_F" in d["b"]["per_gear"][10]["reason"])

    # 8. preds_b=None → 退化纯 A。
    d = fp.decide_a_b("headroom_final", pa_touch, -1, hi, profile, GUARDS)
    check("no_preds_b_pure_A", d["action"] == -1
          and d["b"]["reason"] == "b_disabled_or_no_preds")

    # 9. 低档 20ms 开放授权: cap=lo, 路径全 lo → resolve ok, F=51.74 (B_low=0)。
    F, ok, reason = pf.resolve(profile, 20, lo, cap_path=[lo] * NB)
    check("low20_opened", ok and abs(F - lo) < 1e-9 and reason == "ok")
    #    40/80 低档仍禁用。
    _, ok40, r40 = pf.resolve(profile, 40, lo)
    check("low40_still_disabled", not ok40 and r40 == "migration_disabled")
    #    B 在低档触发 (A 全触线, B 路径低档可行)。
    pa_lo = preds({5: lo, 10: lo, 20: lo, 40: lo, 80: lo}, tmax=41.6)
    d = fp.decide_a_b("headroom_final", pa_lo, -1, lo, profile, GUARDS,
                      preds_b=pb_low)
    check("B_low_cap_trigger", d["action"] == (10, fp.SHORT_RUN_S))

    # 10. 元组候选预测窗完整性: NB 点路径不判 path_incomplete。
    check("B_path_complete",
          "path_incomplete" not in d["b"]["per_gear"][10]["reason"])

    print(f"[test_b] 全部通过 {n_pass}/10 组")


if __name__ == "__main__":
    main()