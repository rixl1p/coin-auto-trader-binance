"""Search for entry conditions (no RSI / MFI) that make the most money while still trading often, on the 90 days of
4h / 1h / 15m / 5m candles backtest.py cached for ~200 coins.
1. Events: every 5m candle whose close is the first one through the latest 5m swing high (low for shorts) - the live
   trigger - with the live rules' inputs at that moment, closed candles only: 4h close vs EMA200 / EMA20, 1h EMA50 vs
   EMA200, 1h ADX, 24h move, 1h higher low (lower high), BTC 1h EMA50 vs EMA200, 15m pullback to EMA50 (in 15m ATRs),
   15m close beyond EMA50, breakout volume vs 20 candles, chase from the dip, the chart stop.
2. Each event is settled for 8 exit rules on the following 5m candles (stop first when one candle hits both, 24h
   limit, entry at the breakout close, 0.10% fee + 0.04% slippage).
3. Grid over every condition (each also "off") x exit rule on the first ~60 days only, ranked by the money a
   one-position bot could actually take (expectancy x the trades it has time for).
4. The best ~1000 are replayed with one position at a time (first signal wins, like the live bot) on those 60 days
   and on the last 30 days the search never saw. The pick must make money in both.
Not modelled: 1m spike guard, news / US market hours blocks, coin-list rotation, funding, leverage effects beyond
the stop cap (4% at 15x, 2% for BTC/ETH at 30x).
Usage: python research_grid.py   (events are cached in history_cache/grid_events.npz; delete it to rebuild)"""
import glob, json, os, time
from itertools import product
from multiprocessing import Pool

import numpy as np

from research_mom import adx_s, atr_s, ema_s

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "history_cache")
COST = 0.14
EXITS = ["차트 손절 / 익절 1.5% (지금)", "차트 손절 / 익절 1.0%", "차트 손절 / 익절 2.0%", "차트 손절 / 익절 3.0%",
         "차트 손절 / 익절 1.5R", "차트 손절 / 익절 2R", "손절 1% / 익절 1.5%", "손절 2% / 익절 1.5%"]
COLS = ["t", "coin", "side", "f4h200", "f4h20", "f1h", "adx", "move24", "hl", "btc", "pull", "brk", "vol", "chase",
        "stop"]


def coin_events(job):
    ci, path, btc_path = job
    d = json.load(open(path))
    rows = {tf: d[tf][:-1] for tf in ("4h", "1h", "15m", "5m")}  # the last row may have been forming
    col = lambda tf, i: [r[i] for r in rows[tf]]
    major = os.path.basename(path).split("_")[0] in ("BTCUSDT", "ETHUSDT")
    b = json.load(open(btc_path))["1h"][:-1]
    bT, bc = [r[6] for r in b], [r[4] for r in b]
    b50, b200 = ema_s(bc, 50), ema_s(bc, 200)
    T4, c4 = col("4h", 6), col("4h", 4)
    e200_4, e20_4 = ema_s(c4, 200), ema_s(c4, 20)
    T1, h1, l1, c1 = col("1h", 6), col("1h", 2), col("1h", 3), col("1h", 4)
    e50_1, e200_1, adx1 = ema_s(c1, 50), ema_s(c1, 200), adx_s(h1, l1, c1)
    T15, h15, l15, c15 = col("15m", 6), col("15m", 2), col("15m", 3), col("15m", 4)
    e50_15, a15 = ema_s(c15, 50), atr_s(h15, l15, c15)
    T5, h5, l5, c5, v5 = col("5m", 6), col("5m", 2), col("5m", 3), col("5m", 4), col("5m", 5)
    # 1h structure at each 1h index: last two confirmed swing lows / highs (3 bars each side)
    hl, lh, sl_, sh_ = [False] * len(c1), [False] * len(c1), [], []
    for i in range(len(c1)):
        p = i - 3
        if p >= 3:
            if l1[p] == min(l1[p - 3:p + 4]):
                sl_.append(l1[p])
            if h1[p] == max(h1[p - 3:p + 4]):
                sh_.append(h1[p])
        hl[i] = len(sl_) >= 2 and sl_[-1] > sl_[-2]
        lh[i] = len(sh_) >= 2 and sh_[-1] < sh_[-2]
    out, i4, i1, ib, i15 = [], -1, -1, -1, -1
    last_hi = last_lo = None
    n5 = len(c5)
    for t in range(1, n5):
        p = t - 3  # 5m swing (2 bars each side) confirmed among the candles before t
        if p >= 2:
            if h5[p] == max(h5[p - 2:p + 3]):
                last_hi = h5[p]
            if l5[p] == min(l5[p - 2:p + 3]):
                last_lo = l5[p]
        if t < 120:
            continue
        T = T5[t]
        while i4 + 1 < len(T4) and T4[i4 + 1] <= T:
            i4 += 1
        while i1 + 1 < len(T1) and T1[i1 + 1] <= T:
            i1 += 1
        while ib + 1 < len(bT) and bT[ib + 1] <= T:
            ib += 1
        while i15 + 1 < len(T15) and T15[i15 + 1] <= T:
            i15 += 1
        if min(i4, i1, ib, i15) < 0 or None in (e200_4[i4], e200_1[i1], adx1[i1], b200[ib], e50_15[i15],
                                                a15[i15]) or i1 < 24 or i15 < 12:
            continue
        for s, prior in ((1, last_hi), (-1, last_lo)):
            if prior is None or not s * (c5[t] - prior) > 0 >= s * (c5[t - 1] - prior):
                continue  # not the first close through the 5m swing level
            a = a15[i15]
            if s > 0:
                dip = min(min(l15[i15 - 11:i15 + 1]), min(l5[t - 5:t + 1]))
                pull = (min(l15[i15 - 11:i15 + 1]) - e50_15[i15]) / a
            else:
                dip = max(max(h15[i15 - 11:i15 + 1]), max(h5[t - 5:t + 1]))
                pull = (e50_15[i15] - max(h15[i15 - 11:i15 + 1])) / a
            stop_px = dip - s * max(dip * 0.0015, 0.25 * a)
            stop = min(max(s * (c5[t] / stop_px - 1) * 100, 0.6), 2.0 if major else 4.0)
            res = settle(h5, l5, c5, t, s, stop)
            if res is None:
                continue
            out.append([T, ci, s, s * (c4[i4] - e200_4[i4]) > 0, s * (c4[i4] - e20_4[i4]) > 0,
                        s * (e50_1[i1] - e200_1[i1]) > 0, adx1[i1], abs(c1[i1] / c1[i1 - 24] - 1) * 100,
                        hl[i1] if s > 0 else lh[i1], s * (b50[ib] - b200[ib]) > 0, pull,
                        s * (c15[i15] - e50_15[i15]) / a, v5[t] / (sum(v5[t - 20:t]) / 20 or 1e-12),
                        s * (c5[t] / dip - 1) * 100, stop] + res)
    return out


def settle(h5, l5, c5, t, s, stop):
    """Nets (%) then holds (5m candles) for the 8 exit rules, or None when the data ends first."""
    px = c5[t]
    rules = [(stop, 1.5), (stop, 1.0), (stop, 2.0), (stop, 3.0), (stop, 1.5 * stop), (stop, 2 * stop), (1.0, 1.5),
             (2.0, 1.5)]
    sp = [px * (1 - s * a / 100) for a, _ in rules]
    tp = [px * (1 + s * b / 100) for _, b in rules]
    net, hold, left = [None] * 8, [0] * 8, 8
    for j in range(t + 1, min(t + 289, len(c5))):
        bad, good = (l5[j], h5[j]) if s > 0 else (h5[j], l5[j])
        for v in range(8):
            if net[v] is None:
                if s * (bad - sp[v]) <= 0:
                    net[v] = -rules[v][0] - COST
                elif s * (good - tp[v]) >= 0:
                    net[v] = rules[v][1] - COST
                elif j == t + 288:
                    net[v] = s * (c5[j] / px - 1) * 100 - COST
                if net[v] is not None:
                    hold[v], left = j - t, left - 1
        if not left:
            return net + hold
    return None


def build():
    paths = sorted(glob.glob(os.path.join(CACHE, "*_90d.json")))
    btc = os.path.join(CACHE, "BTCUSDT_90d.json")
    names = [os.path.basename(p).split("_")[0] for p in paths]
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        parts = pool.map(coin_events, [(i, p, btc) for i, p in enumerate(paths)])
    ev = np.array([r for part in parts for r in part], dtype=np.float64)
    np.savez_compressed(os.path.join(CACHE, "grid_events.npz"), ev=ev, names=np.array(names))
    return ev, names


# grid levels: None = condition off
LEVELS = {"f4h200": [True, None], "f4h20": [True, None], "f1h": [True, None], "adx": [None, 15, 20, 25, 30],
          "move24": [None, 1, 2], "hl": [True, None], "btc": [True, None], "pull": [None, 2.0, 1.5, 1.0, 0.5],
          "brk": [None, -1.0, -0.5, 0.0], "vol": [None, 1.0, 1.5, 2.0, 3.0], "chase": [None, 2.0, 1.2, 0.6]}
LIVE = {"f4h200": True, "f4h20": True, "f1h": True, "adx": 20, "move24": 1, "hl": True, "btc": True, "pull": 1.0,
        "brk": -0.5, "vol": 1.5, "chase": 1.2}


def masks(ev):
    c = {k: ev[:, i] for i, k in enumerate(COLS)}
    m = {}
    for k, levels in LEVELS.items():
        for lv in levels:
            if lv is None:
                m[(k, lv)] = None
            elif k in ("f4h200", "f4h20", "f1h", "hl", "btc"):
                m[(k, lv)] = c[k] > 0.5
            elif k in ("adx", "move24", "vol"):
                m[(k, lv)] = c[k] >= lv
            elif k == "pull":
                m[(k, lv)] = c[k] <= lv
            elif k == "brk":
                m[(k, lv)] = c[k] >= lv
            elif k == "chase":
                m[(k, lv)] = c[k] <= lv
    return m


def combo_mask(m, combo, n):
    out = np.ones(n, dtype=bool)
    for k, lv in combo.items():
        if m[(k, lv)] is not None:
            out &= m[(k, lv)]
    return out


_G = {}


def _init(path, split):
    ev = np.load(path)["ev"]
    ev = ev[ev[:, 0] < split]
    _G.update(n=len(ev), m=masks(ev), nets=ev[:, len(COLS):len(COLS) + 8].astype(np.float32),
              holds=ev[:, len(COLS) + 8:].astype(np.float32))  # workers keep only what the grid needs


def grid_part(first):
    """All combos starting with the conditions in `first`: (combo, exit, n, mean, avg hold) with mean > 0."""
    n_ev, m, nets, holds = _G["n"], _G["m"], _G["nets"], _G["holds"]
    keys = list(LEVELS)
    out = []
    for rest in product(*(LEVELS[k] for k in keys[len(first):])):
        combo = dict(zip(keys, first + rest))
        mk = combo_mask(m, combo, n_ev)
        n = int(mk.sum())
        if n < 30:
            continue
        f = mk.astype(np.float32)
        sums, hsum = f @ nets, f @ holds
        for v in range(8):
            if sums[v] > 0:
                out.append((combo, v, n, float(sums[v] / n), float(hsum[v] / n)))
    return out


def one_slot(ev, mk, v):
    """Replay with one position at a time, first signal wins -> list of nets (%)."""
    idx = np.nonzero(mk)[0]
    order = idx[np.lexsort((ev[idx, 1], ev[idx, 0]))]
    free_at, nets = 0.0, []
    for i in order:
        if ev[i, 0] < free_at:
            continue
        nets.append(ev[i, len(COLS) + v])
        free_at = ev[i, 0] + ev[i, len(COLS) + 8 + v] * 300_000
    return nets


def stats(nets, days):
    if not nets:
        return {"n": 0, "per_day": 0, "win": 0, "mean": 0, "total": 0, "pf": 0, "mdd": 0}
    a = np.array(nets)
    cum = np.cumsum(a)
    wins, losses = a[a > 0].sum(), -a[a <= 0].sum()
    return {"n": len(a), "per_day": len(a) / days, "win": float((a > 0).mean()), "mean": float(a.mean()),
            "total": float(a.sum()), "pf": float(wins / losses) if losses else 99.0,
            "mdd": float((np.maximum.accumulate(cum) - cum).max())}


def describe(combo):
    names = {"f4h200": "4h EMA200 방향", "f4h20": "4h EMA20 방향", "f1h": "1h EMA50/200 일치", "hl": "1h 저점 높아짐",
             "btc": "BTC 1h 추세 일치"}
    parts = [names[k] for k in names if combo[k]]
    if combo["adx"]:
        parts.append(f"1h ADX ≥ {combo['adx']}")
    if combo["move24"]:
        parts.append(f"24h 변동 ≥ {combo['move24']}%")
    if combo["pull"] is not None:
        parts.append(f"15m EMA50 눌림 ≤ {combo['pull']} ATR")
    if combo["brk"] is not None:
        parts.append(f"15m 종가 EMA50 {combo['brk']:+} ATR 위")
    if combo["vol"]:
        parts.append(f"거래량 ≥ {combo['vol']}배")
    if combo["chase"] is not None:
        parts.append(f"저점에서 ≤ {combo['chase']}%")
    return ", ".join(parts) or "조건 없음 (5분봉 돌파만)"


def main():
    t0 = time.time()
    path = os.path.join(CACHE, "grid_events.npz")
    if os.path.exists(path):
        d = np.load(path)
        ev, names = d["ev"], list(d["names"])
    else:
        ev, names = build()
    start, end = ev[:, 0].min(), ev[:, 0].max()
    split = end - 30 * 86_400_000
    train_days, test_days = (split - start) / 86_400_000, (end - split) / 86_400_000
    print(f"이벤트 {len(ev):,}개 (코인 {len(names)}개, 5분봉 돌파 순간), 학습 {train_days:.0f}일 / 검증 {test_days:.0f}일, "
          f"준비 {time.time() - t0:.0f}초", flush=True)
    keys = list(LEVELS)
    firsts = list(product(*(LEVELS[k] for k in keys[:4])))  # 40 parts
    with Pool(min(len(firsts), 12), initializer=_init, initargs=(path, split)) as pool:
        found = [r for part in pool.map(grid_part, firsts) for r in part]
    n_combos = np.prod([len(v) for v in LEVELS.values()]) * 8
    print(f"조합 {n_combos:,}개 시험, 학습 기간 흑자 {len(found):,}개 ({time.time() - t0:.0f}초)", flush=True)
    minutes = train_days * 1440
    score = lambda r: r[3] * min(r[2], minutes / (r[4] * 5 + 5))  # expectancy x trades one position has time for
    top = sorted(found, key=score, reverse=True)[:1000]
    m_all = masks(ev)
    train, test = ev[:, 0] < split, ev[:, 0] >= split
    rows = []
    for combo, v, *_ in top:
        mk = combo_mask(m_all, combo, len(ev))
        a, b = stats(one_slot(ev, mk & train, v), train_days), stats(one_slot(ev, mk & test, v), test_days)
        rows.append((combo, v, a, b))
    live_mk = combo_mask(m_all, LIVE, len(ev))
    live = [(LIVE, 0, stats(one_slot(ev, live_mk & train, 0), train_days), stats(one_slot(ev, live_mk & test, 0),
                                                                                    test_days))]
    both = [r for r in rows if r[2]["total"] > 0 and r[3]["total"] > 0]
    robust = sorted(both, key=lambda r: min(r[2]["total"] / train_days, r[3]["total"] / test_days), reverse=True)
    fmt = lambda s: (f"{s['n']:4}건 ({s['per_day']:.1f}/일) 승률 {s['win']:.0%} 평균 {s['mean']:+.3f}% 합계 {s['total']:+.1f}% "
                     f"PF {s['pf']:.2f} MDD {s['mdd']:.1f}%")
    print(f"\n상위 1000개 중 학습·검증 둘 다 흑자: {len(both)}개 ({time.time() - t0:.0f}초)\n")
    print("== 지금 실거래 조건 (RSI 뺀 상태), 포지션 1개")
    for combo, v, a, b in live:
        print(f"  학습 {fmt(a)}\n  검증 {fmt(b)}")
    print("\n== 학습·검증 모두 하루 수익이 큰 순 (포지션 1개, 첫 신호 진입)")
    for combo, v, a, b in robust[:15]:
        print(f"* {describe(combo)} | {EXITS[v]}\n  학습 {fmt(a)}\n  검증 {fmt(b)}")
    json.dump([{"combo": c, "exit": EXITS[v], "train": a, "test": b} for c, v, a, b in robust[:100]],
              open(os.path.join(CACHE, "grid_results.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
