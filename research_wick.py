"""Do long-wick coins lose? For every breakout event in history_cache/grid_events.npz (research_grid.py) measure the
coin's wickiness at that moment from the 96 closed 15m candles before it (24h, no look-ahead):
  share = sum(upper + lower wick) / sum(high - low)          how much of the movement is wick, 0..1
  spike = share of candles whose longest wick >= 1 x 15m ATR  stop-hunting spikes
then compare outcomes by bucket and replay one position with the wickiest coins left out.
Usage: python research_wick.py"""
import glob, json, os
from multiprocessing import Pool

import numpy as np

from research_grid import CACHE, COLS, LIVE, combo_mask, masks, one_slot, stats
from research_mom import atr_s

OPT2 = {"f4h200": True, "f4h20": True, "f1h": None, "adx": None, "move24": 2, "hl": None, "btc": True, "pull": 1.5,
        "brk": 0.0, "vol": 3.0, "chase": 1.2}
N = 96


def coin_metrics(path):
    rows = json.load(open(path))["15m"][:-1]
    T, o, h, l, c = (np.array([r[i] for r in rows], dtype=float) for i in (6, 1, 2, 3, 4))
    rng = h - l
    wick = rng - np.abs(c - o)
    longest = np.maximum(h - np.maximum(o, c), np.minimum(o, c) - l)
    a = np.array([x if x is not None else np.nan for x in atr_s(list(h), list(l), list(c))])
    big = (longest >= a).astype(float)
    cs = lambda x: np.concatenate([[0], np.cumsum(np.nan_to_num(x))])
    W, R, B = cs(wick), cs(rng), cs(big)
    share, spike = np.full(len(T), np.nan), np.full(len(T), np.nan)
    i = np.arange(N - 1, len(T))
    share[i] = (W[i + 1] - W[i + 1 - N]) / np.maximum(R[i + 1] - R[i + 1 - N], 1e-12)
    spike[i] = (B[i + 1] - B[i + 1 - N]) / N
    return os.path.basename(path).split("_")[0], T, share, spike


def main():
    d = np.load(os.path.join(CACHE, "grid_events.npz"))
    ev, names = d["ev"], list(d["names"])
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        mets = {n: (T, s, p) for n, T, s, p in pool.map(coin_metrics, sorted(glob.glob(os.path.join(CACHE, "*_90d.json"))))}
    share, spike = np.full(len(ev), np.nan), np.full(len(ev), np.nan)
    for ci, name in enumerate(names):
        idx = np.nonzero(ev[:, 1] == ci)[0]
        T, s, p = mets[name]
        j = np.searchsorted(T, ev[idx, 0], "right") - 1  # last 15m candle closed at the event
        ok = j >= 0
        share[idx[ok]], spike[idx[ok]] = s[j[ok]], p[j[ok]]
    start, end = ev[:, 0].min(), ev[:, 0].max()
    split = end - 30 * 86_400_000
    days = {"학습": (split - start) / 86_400_000, "검증": (end - split) / 86_400_000}
    m = masks(ev)
    net0 = ev[:, len(COLS)]
    for label, combo in (("지금 실거래 조건 (RSI 없이)", LIVE), ("옵션 2", OPT2)):
        mk = combo_mask(m, combo, len(ev)) & ~np.isnan(share)
        print(f"\n== {label}: 이벤트 {mk.sum()}개, 꼬리 정도 5등분 (모든 신호, 차트 손절 / 익절 1.5%)")
        for mname, met in (("꼬리 비율", share), ("긴 꼬리 빈도", spike)):
            qs = np.nanpercentile(met[mk], [20, 40, 60, 80])
            b = np.digitize(met, qs)
            print(f"  {mname}: 경계 {', '.join(f'{q:.2f}' for q in qs)}")
            for k in range(5):
                sel = mk & (b == k)
                x = net0[sel]
                print(f"    {k + 1}구간 {sel.sum():5}건 승률 {(x > 0).mean():.0%} 평균 {x.mean():+.3f}% "
                      f"손절 비율 {(x < -0.5).mean():.0%}")
        for mname, met in (("꼬리 비율", share), ("긴 꼬리 빈도", spike)):
            for cut in (None, 90, 80, 70):
                keep = mk if cut is None else mk & (met <= np.nanpercentile(met[mk], cut))
                txt = "필터 없음" if cut is None else f"{mname} 상위 {100 - cut}% 제외"
                out = []
                for period, sel in (("학습", ev[:, 0] < split), ("검증", ev[:, 0] >= split)):
                    s_ = stats(one_slot(ev, keep & sel, 0), days[period])
                    out.append(f"{period} {s_['per_day']:.1f}/일 승률 {s_['win']:.0%} 평균 {s_['mean']:+.3f}% "
                               f"합계 {s_['total']:+.1f}% MDD {s_['mdd']:.1f}%")
                print(f"  [포지션 1개] {txt:22} | " + " | ".join(out))


if __name__ == "__main__":
    main()
