"""What makes a 3-minute Supertrend entry good? (owner's request 2026-11-28: "study how I pick my spots").
For every 3m Supertrend(10,3) turn (supertrend.flip, the live function) - and every young-trend pullback to the line
(supertrend_engine.evaluate re-confirmation) - on ~110 coins x 60 days of 3m candles (fetch_3m.py), record the
situation at the signal candle's close and what followed from the NEXT candle's open:
- features: distance from the line (ATR), 15m / 1h Supertrend agreeing, 1h / 4h / 24h move the trade's way, place
  in the 24h range, volume vs the last 20 candles, taker-buy share, candle body (ATR), RSI(6), turns in the last 2h
  (chop), age of the trend before, ATR %, coin's 24h turnover, BTC's 3m Supertrend and 1h move, hour (KST)
- outcomes (0.14% cost): 30 minutes later with a 2 ATR stop (the owner holds 5-30 min), and the engine's exit
Discovery = first half of the days, check = second half: a condition counts only if it makes money in both.
Usage: python research_st3m.py > out.txt   (UTF-8)"""
import glob, json, os, time
from itertools import combinations
from multiprocessing import Pool

import numpy as np

import supertrend as stx
import supertrend_engine as ste

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache")
COST, MS, DAY = 0.14, 180_000, 86_400_000
FEATS = ["dist_atr", "agree15", "agree1h", "move1h", "move4h", "move24h", "range_pos", "vol_x", "taker", "body_atr",
         "rsi6", "chop2h", "prev_age", "atr_pct", "turnover_m", "btc_agree", "btc_move1h", "hour"]
OUTS = ["net30", "net_engine"]


def agg(c, k):
    out = []
    for j in range(0, len(c) - k + 1, k):
        w = c[j:j + k]
        if w[-1][0] - w[0][0] == (k - 1) * MS:
            out.append((w[0][0], w[0][1], max(x[2] for x in w), min(x[3] for x in w), w[-1][4], sum(x[5] for x in w), 0.0))
    return out


def rsi(c, i, n=6):
    d = np.diff(c[max(0, i - 60):i + 1])
    up, dn = np.maximum(d, 0), np.maximum(-d, 0)
    a = b = None
    for u, v in zip(up, dn):
        a = u if a is None else (a * (n - 1) + u) / n
        b = v if b is None else (b * (n - 1) + v) / n
    return 100.0 if not b else 100 - 100 / (1 + a / b)


def htf_dir(cands_h, k):
    st = stx.series(cands_h, 10, 3.0)
    ends = np.array([c[0] + k * MS for c in cands_h])
    return ends, np.array([x[2] if x[2] is not None else 0 for x in st])


def outcome(cands, st, e, side, hold_bars=None):
    """Net % from candle e's open: 2 ATR stop, exit after hold_bars (or the engine's exit when None)."""
    s, px, atr = (1 if side == "LONG" else -1), cands[e][1], st[e - 1][0]
    stop = px - s * 2 * atr
    trail, best = 2 * atr, px
    for j in range(e, min(len(cands), e + (hold_bars or 960))):
        o, h, l, c = cands[j][1:5]
        cur = stop if hold_bars else (max(stop, best - trail) if s > 0 else min(stop, best + trail))
        if s * ((l if s > 0 else h) - cur) <= 0:
            return s * ((cur if s * (o - cur) > 0 else o) / px - 1) * 100 - COST
        best = (max(best, h) if s > 0 else min(best, l))
        if hold_bars and j == e + hold_bars - 1:
            return s * (c / px - 1) * 100 - COST
        if not hold_bars and ste.exit_now(cands, st, side, j) and j + 1 < len(cands):
            return s * (cands[j + 1][1] / px - 1) * 100 - COST
        if not hold_bars and j == e + 959:  # 48h limit
            return s * (c / px - 1) * 100 - COST
    return None


def context(cands, btc):
    st = stx.series(cands, 10, 3.0)
    x = {"cands": cands, "st": st, "dirs": [q[2] for q in st], "c": np.array([q[4] for q in cands])}
    x["h"], x["l"], x["v"], x["tb"] = (np.array([q[k] for q in cands]) for k in (2, 3, 5, 6))
    x["e15"], x["d15"] = htf_dir(agg(cands, 5), 5)
    x["e1h"], x["d1h"] = htf_dir(agg(cands, 20), 20)
    x["bt"] = {q[0]: (q[1], q[2]) for q in btc}
    return x


def features(x, i, s):
    """The situation at candle i's close for a trade on side s (+1 long, -1 short)."""
    cands, st, dirs, c, h, l, v, tb = (x[k] for k in ("cands", "st", "dirs", "c", "h", "l", "v", "tb"))
    atr, line = st[i][0], st[i][1]
    t_close = cands[i][0] + MS
    j15, j1 = np.searchsorted(x["e15"], t_close, "right") - 1, np.searchsorted(x["e1h"], t_close, "right") - 1
    k = i
    while k > 0 and dirs[k - 1] == dirs[i]:
        k -= 1
    p = k - 1
    while p > 0 and dirs[p - 1] == dirs[k - 1]:
        p -= 1
    lo24, hi24 = l[max(0, i - 479):i + 1].min(), h[max(0, i - 479):i + 1].max()
    b, b20 = x["bt"].get(cands[i][0]), x["bt"].get(cands[i][0] - 20 * MS)
    f = {"dist_atr": s * (c[i] - line) / atr, "agree15": float(j15 >= 0 and x["d15"][j15] == s),
         "agree1h": float(j1 >= 0 and x["d1h"][j1] == s), "move1h": s * (c[i] / c[i - 20] - 1) * 100,
         "move4h": s * (c[i] / c[i - 80] - 1) * 100, "move24h": s * (c[i] / c[max(0, i - 479)] - 1) * 100,
         "range_pos": (c[i] - lo24) / (hi24 - lo24) if hi24 > lo24 else 0.5,
         "vol_x": v[i] / max(v[i - 20:i].mean(), 1e-12), "taker": tb[i] / v[i] if v[i] else 0.5,
         "body_atr": s * (c[i] - cands[i][1]) / atr, "rsi6": rsi(c, i),
         "chop2h": float(sum(1 for q in range(i - 39, i + 1) if dirs[q] != dirs[q - 1])),
         "prev_age": float(k - p), "atr_pct": atr / c[i] * 100,
         "turnover_m": float((v[max(0, i - 479):i + 1] * c[max(0, i - 479):i + 1]).sum() / 1e6),
         "btc_agree": float(b is not None and b[0] == s), "btc_move1h": s * (b[1] / b20[1] - 1) * 100 if b and b20 else 0.0,
         "hour": float(time.gmtime(t_close / 1000 + 9 * 3600).tm_hour)}
    return [f[q] for q in FEATS]


def coin(job):
    path, btc = job
    sym = os.path.basename(path).split("_")[0]
    cands = [tuple(r) for r in json.load(open(path))]
    if len(cands) < 2000:
        return []
    x = context(cands, btc)
    cfg = {**ste.DEFAULTS, "short": True, "long": True, "entry": "flip+reconfirm", "reconfirm_atr": 1.0,
           "reconfirm_max_bars": 30}
    traded, out = {}, []
    for i in range(500, len(cands) - 12):
        sig = ste.evaluate(cands, x["st"], cfg, traded, i)
        if not sig:
            continue
        traded[sig["trend"]] = True
        s = 1 if sig["side"] == "LONG" else -1
        o30, oe = outcome(cands, x["st"], i + 1, sig["side"], 10), outcome(cands, x["st"], i + 1, sig["side"])
        if o30 is None or oe is None:
            continue
        out.append([cands[i][0], s, float(sig["entry_type"] == "전환")] + features(x, i, s) + [o30, oe, sym])
    return out


def btc_context():
    cands = [tuple(r) for r in json.load(open(os.path.join(CACHE, "BTCUSDT_3m.json")))]
    st = stx.series(cands, 10, 3.0)
    return [(x[0], (st[i][2] or 0), x[4]) for i, x in enumerate(cands)]


def table(name, a, cond, half):
    m = [a[cond & (half == h)] for h in (0, 1)]
    return (f"{name:34} " + " | ".join(f"{'앞' if h == 0 else '뒤'} {len(x):5}건 승률 {(x > 0).mean() if len(x) else 0:4.0%} "
                                       f"평균 {x.mean() if len(x) else 0:+.3f}%" for h, x in enumerate(m)))


def main():
    btc = btc_context()
    files = sorted(glob.glob(os.path.join(CACHE, "*_3m.json")))
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        parts = pool.map(coin, [(f, btc) for f in files])
    rows = [r for p in parts for r in p]
    syms = np.array([r[-1] for r in rows])
    X = np.array([r[:-1] for r in rows], dtype=float)
    t, side, flip = X[:, 0], X[:, 1], X[:, 2]
    F = {name: X[:, 3 + k] for k, name in enumerate(FEATS)}
    O = {name: X[:, 3 + len(FEATS) + k] for k, name in enumerate(OUTS)}
    half = (t >= np.median(t)).astype(int)
    print(f"코인 {len(set(syms))}개, 3분봉 Supertrend 신호 {len(X):,}건 (전환 {int(flip.sum()):,} / 선 되돌림 {int((1 - flip).sum()):,}), "
          f"앞·뒤 각 {(t.max() - t.min()) / DAY / 2:.0f}일\n")
    for out in OUTS:
        a = O[out]
        print(f"=== 결과: {'30분 뒤 (2ATR 손절)' if out == 'net30' else '엔진 청산 (반대 전환·추적 손절)'} ===")
        for sd, sname in ((1, "롱"), (-1, "숏")):
            for fl, fname in ((1, "전환"), (0, "선 되돌림")):
                base = (side == sd) & (flip == fl)
                print(table(f"[{sname} {fname}] 전체", a, base, half))
                rules = []
                for name, x in F.items():
                    qs = np.unique(np.quantile(x[base & (half == 0)], [0.2, 0.4, 0.6, 0.8]))
                    for q in qs:
                        for op in ("<=", ">"):
                            cond = base & ((x <= q) if op == "<=" else (x > q))
                            rules.append((f"{name} {op} {q:.2f}", cond))
                singles = []
                for rname, cond in rules:
                    d0, d1 = a[cond & (half == 0)], a[cond & (half == 1)]
                    if len(d0) >= 200 and len(d1) >= 100:
                        singles.append((d0.mean(), d1.mean(), rname, cond))
                singles.sort(key=lambda r: -r[0])
                top = singles[:12]
                pairs = []
                for (m0a, _, na, ca), (m0b, _, nb, cb) in combinations(top, 2):
                    cond = ca & cb
                    d0, d1 = a[cond & (half == 0)], a[cond & (half == 1)]
                    if len(d0) >= 150 and len(d1) >= 75:
                        pairs.append((d0.mean(), d1.mean(), f"{na} & {nb}", cond))
                good = [r for r in singles + pairs if r[0] > 0 and r[1] > 0]
                good.sort(key=lambda r: -min(r[0], r[1]))
                for _, _, rname, cond in good[:6]:
                    print("   " + table(rname, a, cond, half))
                if not good:
                    print("   앞·뒤 모두 이익인 조건 없음 (가장 나은 것: " + (singles[0][2] + f" 앞 {singles[0][0]:+.3f}% 뒤 {singles[0][1]:+.3f}%" if singles else "-") + ")")
        print()
    print("=== 조건별 평균 (30분 뒤, 롱 전환) - 5등분 ===")
    base = (side == 1) & (flip == 1)
    for name in FEATS:
        x = F[name]
        qs = np.quantile(x[base], [0, 0.2, 0.4, 0.6, 0.8, 1])
        cells = []
        for lo, hi in zip(qs[:-1], qs[1:]):
            m = base & (x >= lo) & (x <= hi)
            cells.append(f"{lo:.2f}~{hi:.2f}: {O['net30'][m].mean():+.3f}%")
        print(f"  {name:11} " + " | ".join(cells))
    np.save(os.path.join(CACHE, "st3m_events.npy"), X)
    json.dump(sorted(set(syms)), open(os.path.join(CACHE, "st3m_syms.json"), "w"))


if __name__ == "__main__":
    main()
