"""Owner's request (2026-11-27): combine the chart-pattern / divergence signals (patterns.py) with the indicators the
bot uses, one at a time, and keep a combination only if it raises the win rate or the profit.
Start: the live rules (live indicators without RSI + long-wick filter + EMA 9/21/50 stack on 5m and 15m).
Each combination = one indicator changed (another level, or off) x one signal required or used as a block.
Picking uses only the 60 days (it must beat the live rules in BOTH 30-day halves). The last 30 days (already
seen by earlier research) and an older, never-used 90 days (history_cache/*_old90.json) only check the picks.
One position at a time, live exits (chart stop / take-profit 1.5%), 0.14% costs.
Usage: python research_combo.py > out.txt   (UTF-8)"""
import glob, os
from multiprocessing import Pool

import numpy as np

import research_pattern
from research_grid import CACHE, LEVELS, LIVE, coin_events, combo_mask, masks, one_slot, stats

DAY = 86_400_000
EMA = {"5m+15m (지금)": ("5m", "15m"), "5m만": ("5m",), "15m만": ("15m",), "끔": ()}


def old_events():
    """Breakout events of the older 90 days (built once with research_grid's own event code)."""
    path = os.path.join(CACHE, "old_events.npz")
    if not os.path.exists(path):
        names = sorted(os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(CACHE, "*_old90.json")))
        btc = os.path.join(CACHE, "BTCUSDT_old90.json")
        with Pool(max(1, os.cpu_count() - 1)) as pool:
            parts = pool.map(coin_events, [(i, os.path.join(CACHE, f"{n}_old90.json"), btc) for i, n in enumerate(names)])
        ev = np.array([r for part in parts for r in part], dtype=np.float64)
        np.savez_compressed(path, ev=ev, names=np.array(names))
    return research_pattern.load("old90", "old_events.npz", "old_pattern_features.npz")


def variants():
    """(name, indicator combo, EMA timeframes): the live set, then each single change of one indicator."""
    out = [("지금 지표 그대로", LIVE, EMA["5m+15m (지금)"])]
    for k, levels in LEVELS.items():
        for lv in levels:
            if lv != LIVE[k]:
                out.append((f"{k} {LIVE[k]} -> {lv if lv is not None else '끔'}", {**LIVE, k: lv}, EMA["5m+15m (지금)"]))
    for name, tfs in EMA.items():
        if tfs != EMA["5m+15m (지금)"]:
            out.append((f"EMA 정배열 {name}", LIVE, tfs))
    return out


def setup(ev, F, spike):
    m = masks(ev)
    wick = spike * 96 <= 4.5
    return m, wick


def mask_for(ev, F, m, wick, combo, tfs, sig, mode):
    mk = combo_mask(m, combo, len(ev)) & wick
    for tf in tfs:
        mk &= F[f"{tf} ema_stack"]
    if sig:
        mk &= F[sig] if mode == "필수" else ~F[sig]
    return mk


def better(s, b):
    """Raises the win rate (2+ points) without making less money, or makes 3+ points more without a lower win rate."""
    return s["per_day"] >= 1.0 and ((s["win"] - b["win"] >= 0.02 and s["total"] >= b["total"])
                                    or (s["total"] - b["total"] >= 3 and s["win"] >= b["win"]))


def main():
    ev, F, spike = research_pattern.load()
    eo, Fo, so = old_events()
    start, end = ev[:, 0].min(), ev[:, 0].max()
    split, half = end - 30 * DAY, start + 30 * DAY
    periods = {"앞30일": (ev[:, 0] < half), "중간30일": (ev[:, 0] >= half) & (ev[:, 0] < split), "최근30일": ev[:, 0] >= split}
    days = {"앞30일": 30, "중간30일": (split - half) / DAY, "최근30일": (end - split) / DAY,
            "이전90일": (eo[:, 0].max() - eo[:, 0].min()) / DAY}
    m, wick = setup(ev, F, spike)
    mo, wicko = setup(eo, Fo, so)
    sigs = [None] + sorted(k for k in F if k not in ("5m ema_stack", "15m ema_stack"))  # those two are an indicator
    combos = [(v, s, mode) for v in variants() for s in sigs for mode in (("필수", "제외") if s else ("",))]
    print(f"조합 {len(combos)}개 (지표 변경 {len(variants())}가지 x 신호 {len(sigs) - 1}개 필수/제외 + 없음)\n")

    def run(mk, e, per):
        return {p: stats(one_slot(e, mk & sel, 0), days[p]) for p, sel in per.items()}

    base_new = run(mask_for(ev, F, m, wick, LIVE, EMA["5m+15m (지금)"], None, ""), ev, periods)
    base_old = run(mask_for(eo, Fo, mo, wicko, LIVE, EMA["5m+15m (지금)"], None, ""), eo, {"이전90일": np.ones(len(eo), bool)})
    base = {**base_new, **base_old}
    fmt = lambda s: f"{s['per_day']:.1f}/일 승률 {s['win']:.0%} 평균 {s['mean']:+.3f}% 합계 {s['total']:+.1f}% MDD {s['mdd']:.1f}%"
    print("== 지금 실거래 규칙")
    for p, s in base.items():
        print(f"  {p:6} {fmt(s)}")
    picks = []
    for (vname, combo, tfs), sig, mode in combos:
        mk = mask_for(ev, F, m, wick, combo, tfs, sig, mode)
        r = run(mk, ev, {p: periods[p] for p in ("앞30일", "중간30일")})
        if all(better(r[p], base[p]) for p in r):
            gain = min(r[p]["total"] - base[p]["total"] for p in r) + 100 * min(r[p]["win"] - base[p]["win"] for p in r)
            picks.append((gain, vname, combo, tfs, sig, mode))
    picks.sort(key=lambda x: -x[0])
    print(f"\n60일 두 반쪽 모두에서 지금보다 나은 조합: {len(picks)}개. 상위 15개를 최근 30일과 이전 90일로 확인:\n")
    for gain, vname, combo, tfs, sig, mode in picks[:15]:
        r = run(mask_for(ev, F, m, wick, combo, tfs, sig, mode), ev, periods)
        r.update(run(mask_for(eo, Fo, mo, wicko, combo, tfs, sig, mode), eo, {"이전90일": np.ones(len(eo), bool)}))
        ok = better(r["최근30일"], base["최근30일"]) and better(r["이전90일"], base["이전90일"])
        print(f"* {vname} + {(sig + ' ' + mode) if sig else '신호 없음'}{'   <- 확인 통과' if ok else ''}")
        for p, s in r.items():
            print(f"    {p:6} {fmt(s)}  (지금 대비 승률 {s['win'] - base[p]['win']:+.0%}, 합계 {s['total'] - base[p]['total']:+.1f}%)")


if __name__ == "__main__":
    main()
