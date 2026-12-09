"""Owner (2026-12-03): "alts pump a lot lately - find what the indicators and signals look like BEFORE a pump, turn it
into an algorithm, backtest it and put it in the bot".
Pump: from a 15m close, the high of the next 4 hours is 8%+ above it (also 15%+ in 24h checked).
For every 15m close of 208 coins (history_cache, older 136 days + recent 90 days) the features use closed candles only:
  vol_x    candle volume / 20-candle average          vol4    last 4 candles' volume / the 20 before
  bbw_pct  Bollinger width percentile over 200 candles (low = squeeze)    rng24  24h high-low range %
  pos24    place in the 24h range (0 low, 1 high)     dist_hi  % below the 24h high
  mv1h / mv4h / mv24h  moves %                        rsi  RSI14 (15m)    rsi1h  RSI14 on 1h
  obv_div  OBV 24h change sign vs price 24h change (OBV up while price flat/down = accumulation)
  hl3      higher lows over the last 3 hours (1h lows rising)             ema  EMA 9 > 21 > 50 on 15m
  btc1h    BTC's last hour move %                     green3  3 green candles in a row
Step 1 (older period only): pump rate per feature bucket vs the base rate (lift).
Step 2 (older period only): best 2- and 3-feature combos by lift with n >= 300.
Step 3: each picked combo as a long entry (first signal per coin per 4h), exits A stop 3% / take 8%, B stop 2 ATR +
2 ATR trailing, 24h limit, 0.14% cost; checked on the recent 90 days and one position at a time in both.
Usage: python research_prepump.py > research_prepump_out.txt   (UTF-8)"""
import glob, json, os
from itertools import combinations
from multiprocessing import Pool

import numpy as np

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache")
COST, M15, H1 = 0.14, 900_000, 3_600_000
FEATS = ["vol_x", "vol4", "bbw_pct", "rng24", "pos24", "dist_hi", "mv1h", "mv4h", "mv24h", "rsi", "rsi1h", "obv_div",
         "hl3", "ema", "btc1h", "green3"]


def roll(x, n, f):
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        w = np.lib.stride_tricks.sliding_window_view(x, n)
        out[n - 1:] = f(w, axis=1)
    return out


def ema(x, n):
    out, a, v = np.empty(len(x)), 2 / (n + 1), x[0]
    for i in range(len(x)):
        v += a * (x[i] - v)
        out[i] = v
    return out


def rsi(c, n=14):
    d = np.diff(c, prepend=c[0])
    up, dn, u, w = np.empty(len(c)), np.empty(len(c)), 0.0, 0.0
    for i in range(len(c)):
        u += (max(d[i], 0) - u) / n
        w += (max(-d[i], 0) - w) / n
        up[i], dn[i] = u, w
    return 100 - 100 / (1 + up / np.maximum(dn, 1e-12))


def atr(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    out, v = np.empty(len(c)), tr[0]
    for i in range(len(c)):
        v += (tr[i] - v) / n
        out[i] = v
    return out


BTC = None


def init():
    global BTC
    rows = {}
    for tag in ("old90", "90d"):
        for r in json.load(open(os.path.join(CACHE, f"BTCUSDT_{tag}.json")))["15m"]:
            rows[r[0]] = r
    q = np.array([rows[k][:5] for k in sorted(rows)], float)
    BTC = (q[:, 0], q[:, 4])


def coin(path):
    sym = os.path.basename(path).split("_")[0]
    oldp = os.path.join(CACHE, f"{sym}_old90.json")
    if sym == "BTCUSDT" or not os.path.exists(oldp):
        return None
    new, old = json.load(open(path)), json.load(open(oldp))
    rows = {r[0]: r for r in old.get("15m", []) + new.get("15m", [])[:-1]}
    if len(rows) < 3000:
        return None
    q = np.array([rows[k][:6] for k in sorted(rows)], float)
    t, o, h, l, c, v = (q[:, i] for i in range(6))
    n = len(c)
    rec = new["15m"][0][0]
    with np.errstate(all="ignore"):
        v20 = np.r_[np.nan, roll(v, 20, np.mean)[:-1]]
        F = {}
        F["vol_x"] = v / v20
        F["vol4"] = roll(v, 4, np.sum) / (4 * np.r_[np.full(4, np.nan), v20[:-4]])
        m20, sd20 = roll(c, 20, np.mean), roll(c, 20, np.std)
        bbw = 4 * sd20 / m20
        F["bbw_pct"] = np.array([np.nan if i < 220 or np.isnan(bbw[i]) else (bbw[i - 199:i + 1] < bbw[i]).mean() for i in range(n)])
        hi96, lo96 = roll(h, 96, np.max), roll(l, 96, np.min)
        F["rng24"] = (hi96 / lo96 - 1) * 100
        F["pos24"] = (c - lo96) / (hi96 - lo96)
        F["dist_hi"] = (1 - c / hi96) * 100
        for k, nb in (("mv1h", 4), ("mv4h", 16), ("mv24h", 96)):
            F[k] = (c / np.r_[np.full(nb, np.nan), c[:-nb]] - 1) * 100
        F["rsi"] = rsi(c)
        # 1h RSI from 4-candle closes, aligned to the last full hour closed by this candle
        c1 = c[3::4]
        r1 = rsi(c1)
        idx = (np.arange(n) - 3) // 4
        F["rsi1h"] = np.where(idx >= 0, r1[np.clip(idx, 0, len(r1) - 1)], np.nan)
        obv = np.cumsum(np.sign(np.diff(c, prepend=c[0])) * v)
        dobv = obv - np.r_[np.full(96, np.nan), obv[:-96]]
        F["obv_div"] = np.where(np.isnan(dobv), np.nan, ((dobv > 0) & (F["mv24h"] <= 1)).astype(float))
        l1 = roll(l, 4, np.min)
        F["hl3"] = ((l1 > np.r_[np.full(4, np.nan), l1[:-4]]) & (np.r_[np.full(4, np.nan), l1[:-4]] > np.r_[np.full(8, np.nan), l1[:-8]])
                    & (np.r_[np.full(8, np.nan), l1[:-8]] > np.r_[np.full(12, np.nan), l1[:-12]])).astype(float)
        e9, e21, e50 = ema(c, 9), ema(c, 21), ema(c, 50)
        F["ema"] = ((e9 > e21) & (e21 > e50)).astype(float)
        kb = np.searchsorted(BTC[0], t, "right") - 1
        bc = BTC[1]
        F["btc1h"] = np.where(kb >= 4, (bc[kb] / bc[np.maximum(kb - 4, 0)] - 1) * 100, np.nan)
        g = (c > o).astype(float)
        F["green3"] = g * np.r_[0, g[:-1]] * np.r_[0, 0, g[:-2]]
        fut4 = np.r_[roll(h, 16, np.max)[16:], np.full(16, np.nan)]  # max high of the next 16 candles
        fut24 = np.r_[roll(h, 96, np.max)[96:], np.full(96, np.nan)]
        pump = (fut4 / c - 1) * 100 >= 8
        pump24 = (fut24 / c - 1) * 100 >= 15
    A = atr(h, l, c)
    ok = (np.arange(n) >= 300) & ~np.isnan(fut24)
    X = np.column_stack([F[k] for k in FEATS])[ok]
    return dict(sym=sym, t=t[ok], X=X.astype(np.float32), pump=pump[ok], pump24=pump24[ok], rec=t[ok] >= rec,
                idx=np.nonzero(ok)[0], q=q, A=A)


def trade(q, A, i, mode):
    t, o, h, l, c = (q[:, k] for k in range(5))
    e = i + 1
    if e >= len(c):
        return None
    px = o[e]
    stop = px * 0.97 if mode == "A" else px - 2 * A[i]
    take = px * 1.08 if mode == "A" else None
    best = px
    for j in range(e, min(e + 96, len(c))):
        if l[j] <= stop:
            return t[e], t[j], (stop / px - 1) * 100 - COST
        if take and h[j] >= take:
            return t[e], t[j], 8 - COST
        if mode == "B":
            best = max(best, h[j])
            stop = max(stop, best - 2 * A[i])
    j = min(e + 96, len(c)) - 1
    return t[e], t[j], (c[j] / px - 1) * 100 - COST


def one_slot(rows):
    free, tot, peak, mdd, n = 0, 0.0, 0.0, 0.0, 0
    for te, tx, net in sorted(rows):
        if te < free:
            continue
        free, n, tot = tx, n + 1, tot + net
        peak, mdd = max(peak, tot), max(mdd, peak - tot)
    return n, tot, mdd


def main():
    paths = sorted(glob.glob(os.path.join(CACHE, "*_90d.json")))
    with Pool(max(1, os.cpu_count() - 2), initializer=init) as pool:
        res = [r for r in pool.map(coin, paths) if r]
    X = np.concatenate([r["X"] for r in res])
    P = np.concatenate([r["pump"] for r in res])
    P24 = np.concatenate([r["pump24"] for r in res])
    REC = np.concatenate([r["rec"] for r in res])
    old = ~REC
    base_o, base_r = P[old].mean(), P[REC].mean()
    print(f"코인 {len(res)}개, 15분봉 {len(P):,}개. 4시간 안에 +8% 급등 비율: 이전 {base_o:.2%}, 최근 {base_r:.2%}"
          f" (24시간 +15%: 이전 {P24[old].mean():.2%}, 최근 {P24[REC].mean():.2%})\n")
    print("== 1. 급등 전 신호 (이전 기간에서 급등 확률이 몇 배인지, 최근 기간 확인)")
    conds = []
    for fi, nm in enumerate(FEATS):
        col = X[old, fi]
        col = col[~np.isnan(col)]
        if nm in ("obv_div", "hl3", "ema", "green3"):
            cands = [(fi, ">=", 1.0, f"{nm}")]
        else:
            qs = np.unique(np.round(np.quantile(col, [0.05, 0.1, 0.2, 0.8, 0.9, 0.95]), 3))
            cands = [(fi, "<=", qv, f"{nm} <= {qv:g}") for qv in qs[:3]] + [(fi, ">=", qv, f"{nm} >= {qv:g}") for qv in qs[3:]]
        for cd in cands:
            with np.errstate(invalid="ignore"):
                m = X[:, cd[0]] >= cd[2] if cd[1] == ">=" else X[:, cd[0]] <= cd[2]
            lo, lr = P[m & old].mean() / base_o, P[m & REC].mean() / base_r
            conds.append((lo, lr, (m & old).sum(), cd, m))
    conds.sort(key=lambda r: -r[0])
    for lo, lr, n, cd, _ in conds[:20]:
        print(f"  {cd[3]:22} 이전 {lo:4.1f}배 (n {n:,}) | 최근 {lr:4.1f}배")
    top = [c for c in conds if c[0] >= 1.5 and c[2] >= 2000][:14]
    print("\n== 2. 2~3개 조합 (이전 기간 급등 확률 배수 순, n >= 300)")
    combos = []
    for k in (2, 3):
        for cb in combinations(range(len(top)), k):
            if len({top[j][3][0] for j in cb}) < k:
                continue
            m = np.logical_and.reduce([top[j][4] for j in cb])
            no = (m & old).sum()
            if no < 300:
                continue
            combos.append((P[m & old].mean() / base_o, P[m & REC].mean() / base_r if (m & REC).sum() else 0, no,
                           (m & REC).sum(), [top[j][3] for j in cb], m))
    combos.sort(key=lambda r: -r[0])
    for lo, lr, no, nr, cds, _ in combos[:15]:
        print(f"  {' + '.join(c[3] for c in cds):60} 이전 {lo:4.1f}배 n {no} | 최근 {lr:4.1f}배 n {nr}")
    print("\n== 3. 조합을 롱 진입으로 (코인당 4시간에 첫 신호만), A 손절 3%/익절 8%, B 손절 2ATR+추적 2ATR, 24시간 한도")
    offs = np.cumsum([0] + [len(r["pump"]) for r in res])
    for lo, lr, no, nr, cds, m in combos[:10]:
        for mode in ("A", "B"):
            out = {"old": [], "new": []}
            for ri, r in enumerate(res):
                mm = m[offs[ri]:offs[ri + 1]]
                last = -10**15
                for k in np.nonzero(mm)[0]:
                    if r["t"][k] < last + 4 * H1:
                        continue
                    last = r["t"][k]
                    tr = trade(r["q"], r["A"], r["idx"][k], mode)
                    if tr:
                        out["new" if r["rec"][k] else "old"].append(tr)
            line = []
            for per in ("old", "new"):
                nets = np.array([x[2] for x in out[per]])
                s1 = one_slot(out[per])
                pf = nets[nets > 0].sum() / max(-nets[nets < 0].sum(), 1e-9) if len(nets) else 0
                line.append(f"{'이전' if per == 'old' else '최근'} {len(nets)}건 승 {np.mean(nets > 0) if len(nets) else 0:.0%} "
                            f"평균 {nets.mean() if len(nets) else 0:+.2f}% PF {pf:.2f} 1포 {s1[0]}건 {s1[1]:+.0f}% MDD {s1[2]:.0f}%")
            print(f"  [{mode}] {' + '.join(c[3] for c in cds):55} | " + " | ".join(line))


if __name__ == "__main__":
    main()
