"""Owner's request (2026-12-03): "the trailing stop leaves a lot on the table - use several indicators when trailing".
Paper records (2,592 closed trades, 2,265 by the trailing stop) gave back 1.07% on average from their best point;
trades that were 2%+ up kept only 506 of 1,206 points.
Entries: every 3m Supertrend(10,3) turn (the live supertrend.series), entered at the next 3m open, on 145 coins x
~60 days of 3m candles (fetch_3m.py), plus the live 'bounce' subset (long, coin down 3.36%+ in 24h, BTC up 0.24%+
in the last hour). Exits settled on the 3m candles after entry (stop first when one candle hits both), 24h limit,
0.14% cost. Initial stop 2 ATR for every rule. Discovery = first half of the days, check = second half.
Usage: python research_trail.py > research_trail_out.txt   (UTF-8)"""
import glob, json, os
from multiprocessing import Pool

import numpy as np

import supertrend as stx

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache")
COST, MS, HOLD = 0.14, 180_000, 480

EXITS = ["지금: 추적 2ATR + 3m ST 반전", "추적 3ATR + 3m ST 반전", "추적 2ATR (ST 반전 청산 없음)",
         "추적 3ATR (ST 반전 청산 없음)", "2ATR 추적, 수익 3ATR부터 4ATR로 넓힘", "2ATR 추적, 수익 3ATR부터 1ATR로 좁힘",
         "샹들리에 3ATR (ATR 매 봉 갱신)", "3m EMA20 종가 이탈 청산", "15m Supertrend 반전/라인 추적",
         "RSI 75 찍고 70 아래면 청산 + 추적 2ATR", "절반 +3ATR 익절, 나머지 추적 3ATR", "1+R 이후 본전, 그다음 추적 3ATR",
         "추적 2ATR + 3m ST 반전 + 거래량 3배 역방향 봉 청산", "15m EMA20 종가 이탈 + 추적 4ATR"]


def ema(x, n):
    out, a, v = np.empty(len(x)), 2 / (n + 1), x[0]
    for i, xi in enumerate(x):
        v += a * (xi - v)
        out[i] = v
    return out


def rsi(c, n=14):
    d = np.diff(c, prepend=c[0])
    up, dn = np.zeros(len(c)), np.zeros(len(c))
    a = 1 / n
    u = w = 0.0
    for i in range(len(c)):
        u += a * (max(d[i], 0) - u)
        w += a * (max(-d[i], 0) - w)
        up[i], dn[i] = u, w
    return 100 - 100 / (1 + up / np.maximum(dn, 1e-12))


def htf(cands, k):
    """3m candles -> k-times candles (open_ms, o, h, l, c, v, tb), only complete groups."""
    out = []
    start = 0
    while start < len(cands) and (cands[start][0] // MS) % k:
        start += 1
    for j in range(start, len(cands) - k + 1, k):
        w = cands[j:j + k]
        out.append((w[0][0], w[0][1], max(x[2] for x in w), min(x[3] for x in w), w[-1][4], sum(x[5] for x in w), 0))
    return out


def settle(x, e, s, rule):
    """Net % (cost included) and MFE % for an entry at bar e's open. x: arrays of the coin."""
    o, h, l, c, v, A, d3, e20, r14, d15, line15, e20_15, v20 = (x[k] for k in (
        "o", "h", "l", "c", "v", "atr", "dir", "e20", "rsi", "d15", "line15", "e20_15", "v20"))
    px, a = o[e], A[e - 1]
    stop = px - s * 2 * a
    best = px
    half_done, armed, be = False, False, False
    realized = 0.0
    trail = {0: 2, 1: 3, 2: 2, 3: 3, 4: 2, 5: 2, 9: 2, 10: 3, 11: None, 12: 2, 13: 4}.get(rule)
    for j in range(e, min(e + HOLD, len(c))):
        bad, good = (l[j], h[j]) if s > 0 else (h[j], l[j])
        if s * (bad - stop) <= 0:  # stop / trail first
            out = s * (stop / px - 1) * 100
            return (realized + out / 2 if half_done else out) - COST, s * (best / px - 1) * 100
        if s * (good - best) > 0:
            best = good
        mfe_atr = s * (best - px) / a
        if rule == 10 and not half_done and mfe_atr >= 3:
            half_done, realized = True, 3 * a / px * 100 / 2
        # update the trailing level from this candle's extreme (applies from the next candle)
        if rule == 4 and mfe_atr >= 3:
            trail = 4
        if rule == 5 and mfe_atr >= 3:
            trail = 1
        if rule == 6:
            stop = max(stop * s, (best - s * 3 * A[j]) * s) * s
        elif rule == 11:
            if not be and mfe_atr >= 2:
                be, stop = True, px if s > 0 else px
            if be:
                stop = max(stop * s, (best - s * 3 * a) * s) * s
        elif rule == 8:
            if not np.isnan(line15[j]) and d15[j] == s:
                stop = max(stop * s, line15[j] * s) * s
        elif trail is not None:
            stop = max(stop * s, (best - s * trail * a) * s) * s
        # indicator exits at this candle's close
        ex = False
        if rule in (0, 1, 12) and d3[j] == -s:
            ex = True
        if rule == 7 and s * (c[j] - e20[j]) < 0 and j > e:
            ex = True
        if rule == 8 and d15[j] == -s:
            ex = True
        if rule == 9 and j > e:
            r_now, r_prev = (r14[j], r14[j - 1]) if s > 0 else (100 - r14[j], 100 - r14[j - 1])
            armed = armed or r_prev >= 75
            ex = armed and r_now < 70
        if rule == 12 and v[j] > 3 * v20[j] and s * (c[j] - o[j]) < 0:
            ex = True
        if rule == 13 and s * (c[j] - e20_15[j]) < 0 and j > e + 5:
            ex = True
        if ex:
            out = s * (c[j] / px - 1) * 100
            return (realized + out / 2 if half_done else out) - COST, s * (best / px - 1) * 100
    j = min(e + HOLD, len(c)) - 1
    out = s * (c[j] / px - 1) * 100
    return (realized + out / 2 if half_done else out) - COST, s * (best / px - 1) * 100


def coin(path):
    cands = [tuple(r) for r in json.load(open(path))]
    if len(cands) < 3000:
        return []
    st = stx.series(cands, 10, 3.0)
    c15 = htf(cands, 5)
    st15 = stx.series(c15, 10, 3.0)
    t15 = np.array([q[0] + 5 * MS for q in c15])  # close time of each 15m candle
    o, h, l, c, v = (np.array([q[k] for q in cands], float) for k in range(1, 6))
    t = np.array([q[0] for q in cands])
    k15 = np.searchsorted(t15, t + MS, "right") - 1  # last 15m candle closed by this 3m candle's close
    ok15 = k15 >= 0
    k15c = np.clip(k15, 0, max(len(c15) - 1, 0))
    d15 = np.where(ok15, [st15[k][2] if st15[k][2] is not None else 0 for k in k15c], 0)
    line15 = np.where(ok15, [st15[k][1] if st15[k][1] is not None else np.nan for k in k15c], np.nan)
    e20_15 = np.where(ok15, ema(np.array([q[4] for q in c15]), 20)[k15c], np.nan)
    v20 = np.convolve(v, np.ones(20) / 20, "full")[:len(v)]
    v20 = np.r_[v20[0], v20[:-1]]
    x = {"o": o, "h": h, "l": l, "c": c, "v": v, "atr": np.array([q[0] or np.nan for q in st]),
         "dir": np.array([q[2] or 0 for q in st]), "e20": ema(c, 20), "rsi": rsi(c), "d15": d15, "line15": line15,
         "e20_15": e20_15, "v20": v20}
    btc = BTC
    kb = np.searchsorted(btc[0], t, "right") - 1
    out = []
    for i in range(500, len(c) - 2):
        if x["dir"][i] == 0 or x["dir"][i] == x["dir"][i - 1] or x["dir"][i - 1] == 0:
            continue
        s = int(x["dir"][i])
        mv24 = (c[i] / c[i - 480] - 1) * 100
        b1 = (btc[1][kb[i]] / btc[1][max(kb[i] - 20, 0)] - 1) * 100 if kb[i] >= 20 else 0
        bounce = s == 1 and mv24 <= -3.36 and b1 >= 0.24
        res = [settle(x, i + 1, s, r) for r in range(len(EXITS))]
        out.append((t[i], s, bounce, [r[0] for r in res], res[0][1]))
    return out


def init():
    global BTC
    b = json.load(open(os.path.join(CACHE, "BTCUSDT_3m.json")))
    BTC = (np.array([r[0] for r in b]), np.array([r[4] for r in b], float))


def report(rows, title):
    if not rows:
        return
    t = np.array([r[0] for r in rows])
    mid = np.median(t)
    N = np.array([r[3] for r in rows])
    mfe = np.array([r[4] for r in rows])
    print(f"\n== {title}: {len(rows)}건, 진입 뒤 최고 수익(MFE) 평균 {mfe.mean():+.2f}%")
    print("청산 규칙 | 앞 절반: 거래당 / PF / MFE 대비 회수 | 뒤 절반: 거래당 / PF / 회수")
    for k, name in enumerate(EXITS):
        parts = []
        for sel in (t < mid, t >= mid):
            n = N[sel, k]
            pf = n[n > 0].sum() / max(-n[n < 0].sum(), 1e-9)
            cap = n[mfe[sel] >= 2].sum() / max(mfe[sel][mfe[sel] >= 2].sum(), 1e-9)
            parts.append(f"{n.mean():+.3f}% PF {pf:.2f} 회수 {cap:.0%}")
        print(f"  {name:38} | " + " | ".join(parts))


def main():
    paths = [p for p in sorted(glob.glob(os.path.join(CACHE, "*_3m.json"))) if "BTCUSDT" not in p]
    with Pool(max(1, os.cpu_count() - 2), initializer=init) as pool:
        parts = pool.map(coin, paths)
    rows = [r for p in parts for r in p]
    report([r for r in rows if r[1] == 1], "3m Supertrend 롱 전환 전체")
    report([r for r in rows if r[1] == -1], "3m Supertrend 숏 전환 전체")
    report([r for r in rows if r[2]], "실거래 반등 롱 조건 (24h -3.36%↓ + BTC 1h +0.24%↑)")


if __name__ == "__main__":
    main()
