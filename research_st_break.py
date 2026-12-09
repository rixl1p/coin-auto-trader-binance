"""Owner 2026-12-05, two ideas:
 B  "Supertrend 3m / 5m upper line about to break: catch the pump, short stop; if it fails and drops, flip".
    3m candles (history_cache/*_3m.json, ~60 days, ~170 coins). In a Supertrend(10,3) downtrend on 3m AND on a
    5m-equivalent (Supertrend 17,3 on 3m: 10 x 5/3), the close comes within PROX x ATR of the 3m line from below on a
    rising candle with volume >= VOL x its 20-candle average -> LONG at the next open, stop STOP x ATR below, take
    profit 2 x the stop, 3h limit. Stopped out -> FLIP to SHORT at the stop price, stop 1 ATR, take 1.5 ATR, 3h.
 A  "pre-pump / pre-dump with volume and RSI, often around 07, 15, 21 KST".
    5m candles (old ~136 days + recent 90). A quiet coin (5m ATR% in the lowest 30% of its last 24h) whose 5m
    volume hits >= 3x the previous 12h average while RSI14 crosses 60 up (long) / 40 down (short) and the close
    breaks the 6h high / low -> next open, exits E1 (stop 1.5 / take 3 ATR) and E2 (stop 2 + trail 2), 24h limit.
    Split by hour: all, the KST 06-08 / 14-16 / 20-22 windows, the rest.
Each idea: both halves (B) / all three periods (A) must have mean > 0 after 0.14% per leg, PF >= 1.1, 100+ / 40+
trades, and one position at a time must end positive. Usage: python research_st_break.py > research_st_break_out.txt"""
import glob
import json
import os
from multiprocessing import Pool

import numpy as np

import research_many as rm

CACHE = rm.CACHE
COST = 0.14
HOLD_B = 60  # 3m candles = 3h


def st_line(h, l, c, n, m):
    """Supertrend direction and the active line (upper band in a downtrend)."""
    a = rm.atr(h, l, c, n)
    hl2 = (h + l) / 2
    up, dn = hl2 - m * a, hl2 + m * a
    fu, fd, d = up.copy(), dn.copy(), np.zeros(len(c))
    for i in range(1, len(c)):
        if np.isnan(a[i]):
            continue
        fu[i] = max(up[i], fu[i - 1]) if not np.isnan(fu[i - 1]) and c[i - 1] > fu[i - 1] else up[i]
        fd[i] = min(dn[i], fd[i - 1]) if not np.isnan(fd[i - 1]) and c[i - 1] < fd[i - 1] else dn[i]
        d[i] = 1 if c[i] > fd[i - 1] else -1 if c[i] < fu[i - 1] else d[i - 1] or 1
    return d, np.where(d < 0, fd, fu)


def leg(o, h, l, c, e, s, stop_d, take_d, hold):
    """One trade entered at o[e] (or at a given price when e is (index, price)) -> (net %, exit index, stopped)."""
    if isinstance(e, tuple):
        e, px = e
    else:
        px = o[e]
    stop, take = px - s * stop_d, px + s * take_d
    for k in range(e, min(len(c), e + hold)):
        bad, good = (l[k], h[k]) if s > 0 else (h[k], l[k])
        if s * (bad - stop) <= 0:
            fill = stop if s * (o[k] - stop) > 0 else o[k]
            return s * (fill / px - 1) * 100 - COST, k, True
        if s * (good - take) >= 0:
            return s * (take / px - 1) * 100 - COST, k, False
    k = min(len(c), e + hold) - 1
    return s * (c[k] / px - 1) * 100 - COST, k, False


PROX, VOL, STOPS = (0.25, 0.5), (1.0, 1.5), (0.5, 0.75, 1.0)


def coin_b(path):
    q = np.array(json.load(open(path)), dtype=float)
    if len(q) < 2000:
        return []
    t, o, h, l, c, v = (q[:, j] for j in range(6))
    a = rm.atr(h, l, c)
    d3, line3 = st_line(h, l, c, 10, 3.0)
    d5, _ = st_line(h, l, c, 17, 3.0)
    v20 = rm.prev(rm.roll(v, 20, np.mean))
    out = []
    for pi, px_ in enumerate(PROX):
        for vi, vm in enumerate(VOL):
            sig = (d3 == -1) & (d5 == -1) & (line3 - c <= px_ * a) & (line3 > c) & (c > rm.prev(c)) & (v >= vm * v20)
            idx = np.nonzero(np.nan_to_num(sig, nan=0).astype(bool) & (np.arange(len(c)) > 200))[0]
            for si, sm in enumerate(STOPS):
                free = -1
                for i in idx:
                    if i < free or i + 2 >= len(c) or np.isnan(a[i]):
                        continue
                    net, k, stopped = leg(o, h, l, c, i + 1, 1, sm * a[i], 2 * sm * a[i], HOLD_B)
                    flip = None
                    if stopped and k + 1 < len(c):
                        stop_px = o[i + 1] - sm * a[i]
                        flip = leg(o, h, l, c, (k, stop_px), -1, a[i], 1.5 * a[i], HOLD_B)
                    out.append((pi, vi, si, t[i + 1], t[flip[1] if flip else k], net, flip[0] if flip else np.nan))
                    free = (flip[1] if flip else k) + 1
    return out


WINDOWS = {21, 22, 23, 5, 6, 7, 11, 12, 13}  # UTC hours = KST 06-08, 14-16, 20-22


def coin_a(job):
    path, tag = job
    d = json.load(open(path))
    q = np.array(d["5m"][:-1], dtype=float)
    if len(q) < 1000:
        return []
    x = {k: q[:, j] for k, j in (("t", 0), ("o", 1), ("h", 2), ("l", 3), ("c", 4), ("v", 5))}
    h, l, c, v = x["h"], x["l"], x["c"], x["v"]
    x["atr"] = a = rm.atr(h, l, c)
    r = rm.rsi(c)
    atrp = a / c
    quiet = rm.prev(atrp) <= rm.prev(rm.roll(atrp, 288, lambda w, axis: np.quantile(w, 0.3, axis=axis)))
    surge = v >= 3 * rm.prev(rm.roll(v, 144, np.mean))
    hi, lo = rm.prev(rm.roll(h, 72, np.max)), rm.prev(rm.roll(l, 72, np.min))
    sig = {1: quiet & surge & (r > 60) & (rm.prev(r) <= 60) & (c > hi), -1: quiet & surge & (r < 40) & (rm.prev(r) >= 40) & (c < lo)}
    rm.HOLD = 288
    out = []
    for s, m in sig.items():
        idx = np.nonzero(np.nan_to_num(m, nan=0).astype(bool) & (np.arange(len(c)) > 300))[0]
        for ei, ex in enumerate(((1.5, 3.0, None), (2.0, None, 2.0))):
            free = -1
            for i in idx:
                if i < free:
                    continue
                res = rm.settle(x, i, s, ex)
                if res is None:
                    break
                hour = int(x["t"][i] // 3_600_000 % 24)
                out.append((s, ei, x["t"][i + 1], x["t"][res[1]], res[0], hour in WINDOWS, tag == "90d"))
                free = res[1] + 1
    return out


def fmt(a):
    n, w, m, pf = rm.stat(np.asarray(a))
    return f"{n:5}건 승 {w:4.0%} 평균 {m:+.3f}% PF {pf:.2f}"


def main():
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        rb = [r for part in pool.map(coin_b, sorted(glob.glob(os.path.join(CACHE, "*_3m.json")))) for r in part]
        ra = [r for part in pool.map(coin_a, [(p, tag) for tag in ("old90", "90d")
                                             for p in sorted(glob.glob(os.path.join(CACHE, f"*_{tag}.json")))
                                             if not os.path.basename(p).startswith(("funding", "BTCUSDT_1", "BTCUSDT_3"))])
              for r in part]
    B = np.array(rb, dtype=float)
    mid = np.median(B[:, 3])
    print("=== B. 3분·5분 Supertrend 윗선 돌파 시도 롱, 실패하면 숏으로 전환 (3분봉, 최근 약 60일) ===")
    for pi, px_ in enumerate(PROX):
        for vi, vm in enumerate(VOL):
            for si, sm in enumerate(STOPS):
                m = (B[:, 0] == pi) & (B[:, 1] == vi) & (B[:, 2] == si)
                halves = [m & (B[:, 3] < mid), m & (B[:, 3] >= mid)]
                both = [np.where(np.isnan(B[k, 6]), B[k, 5], B[k, 5] + B[k, 6]) for k in halves]
                slot = rm.one_slot(np.column_stack([B[m, 3], B[m, 4], np.where(np.isnan(B[m, 6]), B[m, 5], B[m, 5] + B[m, 6])]))
                ok = all(len(b) >= 100 and b.mean() > 0 and rm.stat(b)[3] >= 1.1 for b in both) and slot[1] > 0
                print(f"{'✅' if ok else '  '} 선까지 {px_} ATR, 거래량 {vm}배, 손절 {sm} ATR\n"
                      f"     롱만: 앞 {fmt(B[halves[0], 5])} | 뒤 {fmt(B[halves[1], 5])}\n"
                      f"     실패 뒤 숏: 앞 {fmt(B[halves[0] & ~np.isnan(B[:, 6]), 6])} | 뒤 {fmt(B[halves[1] & ~np.isnan(B[:, 6]), 6])}\n"
                      f"     롱+전환 합: 앞 {fmt(both[0])} | 뒤 {fmt(both[1])} | 1포지션 {slot[0]}건 합 {slot[1]:+.0f}% MDD {slot[2]:.0f}%")
    A = np.array(ra, dtype=float)
    mid = np.median(A[A[:, 6] == 1, 2])
    per = np.where(A[:, 6] == 0, 0, np.where(A[:, 2] < mid, 1, 2))
    print("\n=== A. 급등·급락 전: 조용하던 코인 + 거래량 3배 + RSI 60/40 돌파 + 6시간 고점·저점 돌파 (5분봉) ===")
    for s in (1, -1):
        for ei, en in enumerate(("E1 손절1.5/익절3", "E2 손절2+추적2")):
            for wl, wm in (("모든 시간", np.ones(len(A), bool)), ("한국 06-08·14-16·20-22시", A[:, 5] == 1), ("그 외 시간", A[:, 5] == 0)):
                m = (A[:, 0] == s) & (A[:, 1] == ei) & wm
                parts = [A[m & (per == p), 4] for p in (0, 1, 2)]
                slot = rm.one_slot(A[m][:, [2, 3, 4]])
                ok = all(len(p) >= 40 and p.mean() > 0 and rm.stat(p)[3] >= 1.1 for p in parts) and slot[1] > 0
                print(f"{'✅' if ok else '  '} {'롱' if s > 0 else '숏'} {en} {wl}\n     이전 {fmt(parts[0])} | 최근앞 {fmt(parts[1])} | "
                      f"최근뒤 {fmt(parts[2])} | 1포지션 {slot[0]}건 합 {slot[1]:+.0f}% MDD {slot[2]:.0f}%")


if __name__ == "__main__":
    main()
