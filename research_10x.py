"""Owner 2026-12-05: "10x is fine - at 10x a 1-2% move is 10-20%, find something". Fixed price exits sized for 10x:
take 1.5 / 2 / 3%, stop 2 / 3% (= -20 / -30% of margin), hold 12 / 24 / 72h; stop first when a candle hits both,
a gap past the stop fills at the open; 0.14% cost. 1h candles, every USDT perpetual coin incl. delisted ones
(fetch_alts.py), funding history (fetch_funding.py). Ideas with a reason behind them, not indicator soup:
  L  new listing: short a new coin N hours after its first candle (fresh tokens tend to sink as supply unlocks)
  F  funding extreme: one side crowded -> fade it (squeeze) or follow it; funding known at its settlement time
  R  alt-only jump: this hour's move not explained by BTC (beta 240h), >= z of its usual size -> fade / follow
  W  capitulation wick: a 1h candle >= 3 ATR with a 60%+ wick on 3x volume -> trade the wick's way back
Each idea is checked against random entries on the same coins / side / exit (the base) per period: FIND 2021-12..
2024-06, CHECK A 2024-07..2025-09, CHECK B 2025-10..2026-12. Pass = 60+ trades and above 0 and above the base in
every period, and one position at a time (across coins) positive in every period. Luck test: the same search on
signals slid to random other times on the same coin (2 seeds); a real edge must pass far more often.
Usage: python research_10x.py > research_10x_out.txt"""
import glob
import json
import os
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

import research_many as rm

COST, H = 0.14, 3_600_000
COST_TP = float(os.environ.get("COST_TP", COST))  # COST_TP=0.09: a take-profit filled as a limit (maker 0.02%, no slippage) would cost ~0.07 + entry 0.02 = 0.09
EXITS = [(tp, sl, hold) for tp in (1.5, 2.0, 3.0) for sl in (2.0, 3.0) for hold in (12, 24, 72)]
CUT1, CUT2 = pd.Timestamp("2024-07-01").value // 10**6, pd.Timestamp("2025-10-01").value // 10**6
P_NAMES = ("탐색 22-24", "검증A 24-25", "검증B 25-26")
BTC = None


def btc():
    global BTC
    if BTC is None:
        b = np.array(json.load(open(os.path.join(rm.CACHE, "btc_5y_1h.json"))), float)
        BTC = {int(t): c for t, c in zip(b[:, 0], b[:, 4])}
    return BTC


def exits(o, h, l, c, ev, s, cf):
    """ev: signal indices (entry at the next open), s: +1 / -1, cf: cumulative funding % settled at each candle's
    close -> {exit index: (signal idx, net % after cost and funding paid / received, exit idx)}."""
    out = {}
    ev = ev[ev + 1 < len(c)]
    px = o[ev + 1]
    for ei, (tp, sl, hold) in enumerate(EXITS):
        net, at = np.full(len(ev), np.nan), np.full(len(ev), -1)
        alive = np.ones(len(ev), bool)
        take, stop = px * (1 + s * tp / 100), px * (1 - s * sl / 100)
        for k in range(1, hold + 1):
            i = ev + k
            ok = alive & (i < len(c))
            ii = np.minimum(i, len(c) - 1)
            bad = (l[ii] if s > 0 else h[ii])
            good = (h[ii] if s > 0 else l[ii])
            hit_s = ok & (s * (bad - stop) <= 0)
            fill = np.where(s * (o[ii] - stop) > 0, stop, o[ii])
            net[hit_s], at[hit_s] = s * (fill[hit_s] / px[hit_s] - 1) * 100 - COST, ii[hit_s]
            alive &= ~hit_s
            hit_t = ok & alive & (s * (good - take) >= 0)
            net[hit_t], at[hit_t] = tp - COST_TP, ii[hit_t]
            alive &= ~hit_t
            if k == hold:
                end = alive & (i < len(c))
                net[end], at[end] = s * (c[ii][end] / px[end] - 1) * 100 - COST, ii[end]
        keep = at >= 0
        net[keep] -= s * (cf[at[keep]] - cf[ev[keep]])  # longs pay positive funding, shorts receive it
        out[ei] = (ev[keep], net[keep], at[keep])
    return out


def ideas(t, o, h, l, c, v, fund, tb):
    """{idea name: (signal mask, side)} for one coin."""
    n = len(c)
    out = {}
    b = btc()
    bc = np.array([b.get(int(x), np.nan) for x in t])
    r, rb = c / rm.prev(c) - 1, bc / rm.prev(bc) - 1
    A, B = pd.Series(r), pd.Series(rb)
    m = lambda x: x.rolling(240, min_periods=192).mean()
    beta = ((m(A * B) - m(A) * m(B)) / (m(B * B) - m(B) ** 2)).values
    res = r - beta * rb
    sd = pd.Series(res).rolling(240, min_periods=192).std().shift(1).values
    z = res / sd
    age = np.arange(n)
    if t[0] > min(b) + 86_400_000:  # listed inside our window
        for hrs in (24, 72, 168, 336):
            out[f"L 상장 {hrs}시간 뒤 숏"] = (age == hrs, -1)
    for q in (0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3):
        hi, lo = fund >= q / 100, fund <= -q / 100
        out[f"F 펀딩 +{q}%이상 -> 숏 (롱 쏠림 반대)"] = (hi, -1)
        out[f"F 펀딩 +{q}%이상 -> 롱 (따라가기)"] = (hi, 1)
        out[f"F 펀딩 -{q}%이하 -> 롱 (숏 쏠림 반대)"] = (lo, 1)
        out[f"F 펀딩 -{q}%이하 -> 숏 (따라가기)"] = (lo, -1)
    for zz in (4, 6):
        out[f"R 알트 단독 급등 {zz}σ -> 숏 (되돌림)"] = (z >= zz, -1)
        out[f"R 알트 단독 급등 {zz}σ -> 롱 (계속)"] = (z >= zz, 1)
        out[f"R 알트 단독 급락 {zz}σ -> 롱 (되돌림)"] = (z <= -zz, 1)
        out[f"R 알트 단독 급락 {zz}σ -> 숏 (계속)"] = (z <= -zz, -1)
    a = rm.atr(h, l, c)
    rng = h - l
    vr = v / rm.prev(rm.roll(v, 24, np.mean))
    big = (rng >= 3 * rm.prev(a)) & (vr >= 3)
    out["W 1시간 아래꼬리 60%+ 큰 봉 + 거래량 3배 -> 롱"] = (big & ((np.minimum(o, c) - l) >= 0.6 * rng), 1)
    out["W 1시간 윗꼬리 60%+ 큰 봉 + 거래량 3배 -> 숏"] = (big & ((h - np.maximum(o, c)) >= 0.6 * rng), -1)
    # trend over days (time-series momentum, the one effect crypto papers keep finding); checked at the daily close
    daily = (t // H) % 24 == 23
    c7 = c / rm.prev(c, 168) * 100 - 100
    bup = bc > pd.Series(bc).ewm(span=1200, adjust=False, ignore_na=True).mean().values
    for x in (15, 30):
        out[f"M 7일 -{x}% + BTC 50일선 아래 -> 숏 (추세)"] = (daily & (c7 <= -x) & ~bup, -1)
        out[f"M 7일 +{x}% + BTC 50일선 위 -> 롱 (추세)"] = (daily & (c7 >= x) & bup, 1)
    out["M 20일 고점 돌파 (일봉 마감) -> 롱"] = (daily & (c > rm.prev(rm.roll(h, 480, np.max))), 1)
    out["M 20일 저점 이탈 (일봉 마감) -> 숏"] = (daily & (c < rm.prev(rm.roll(l, 480, np.min))), -1)
    e30 = rm.ema(c, 720)
    c4 = c / rm.prev(c, 4) * 100 - 100
    out["P 30일선 20%+ 아래 코인 4시간 +10% 반등 -> 숏"] = ((c < 0.8 * e30) & (c4 >= 10), -1)
    out["P 30일선 20%+ 위 코인 4시간 -10% 눌림 -> 롱"] = ((c > 1.2 * e30) & (c4 <= -10), 1)
    # taker flow: aggressive buying that does not lift the price = passive sellers absorbing it (and the mirror)
    tbr = np.where(v > 0, tb / np.maximum(v, 1e-12), np.nan)
    tz = (tbr - pd.Series(tbr).rolling(240, min_periods=192).mean().shift(1).values) / \
        pd.Series(tbr).rolling(240, min_periods=192).std().shift(1).values
    r1 = c / o - 1
    hv = vr >= 2
    for zz in (2, 3):
        out[f"T 공격 매수 {zz}σ인데 가격 안 오름 + 거래량 2배 -> 숏 (흡수)"] = ((tz >= zz) & (r1 <= 0) & hv, -1)
        out[f"T 공격 매도 {zz}σ인데 가격 안 빠짐 + 거래량 2배 -> 롱 (흡수)"] = ((tz <= -zz) & (r1 >= 0) & hv, 1)
        out[f"T 공격 매수 {zz}σ + 거래량 2배 -> 롱 (따라가기)"] = ((tz >= zz) & hv, 1)
        out[f"T 공격 매도 {zz}σ + 거래량 2배 -> 숏 (따라가기)"] = ((tz <= -zz) & hv, -1)
    # time of day: enter at the open of KST hour k every day
    hr = ((t // H) + 1) % 24  # the hour the next candle (the entry) opens, UTC
    for k in range(0, 24, 3):
        out[f"S 매일 한국 {(k + 9) % 24}시 진입 -> 롱"] = (hr == k, 1)
        out[f"S 매일 한국 {(k + 9) % 24}시 진입 -> 숏"] = (hr == k, -1)
    return out


def coin(job):
    """Pass 1 (want None): {(idea, side, exit, luck): [[n, sum, wins] per period]}. Pass 2: trade rows for the keys
    in want only (the full rows of every idea would not fit in memory)."""
    path, want = job
    sym = os.path.basename(path)[4:-8]
    q = np.array(json.load(open(path)), float)
    if len(q) < 500:
        return {} if want is None else []
    live = np.nonzero(q[:, 5] > 0)[0]
    q = q[:live[-1] + 1] if len(live) else q[:0]  # a delisted coin's tail of zero-volume candles is not tradable
    if len(q) < 500:
        return {} if want is None else []
    t, o, h, l, c, v, tb = (q[:, j] for j in range(7))
    fund = np.full(len(t), np.nan)
    fp = os.path.join(rm.CACHE, f"fund_{sym}.json")
    if os.path.exists(fp):
        f = np.array(json.load(open(fp)), float).reshape(-1, 2)
        st = (f[:, 0] // H) * H - H  # the candle whose close is the settlement
        ix = np.searchsorted(t, st).clip(max=len(t) - 1)
        ok = t[ix] == st
        fund[ix[ok]] = f[ok, 1]
    cf = np.cumsum(np.nan_to_num(fund)) * 100
    rng = np.random.default_rng(zlib.crc32(sym.encode()))  # same luck shifts in both passes
    agg, rows = {}, []

    def take(key, ev, net, at):
        per = np.where(t[ev + 1] < CUT1, 0, np.where(t[ev + 1] < CUT2, 1, 2))
        if want is None:
            agg[key] = np.array([[(per == p).sum(), net[per == p].sum(), (net[per == p] > 0).sum()] for p in (0, 1, 2)])
        elif key in want:
            rows.extend((sym,) + key + (a, b, x) for a, b, x in zip(t[ev + 1], t[at], net))

    if want is None:
        for s in (1, -1):
            for ei, r in exits(o, h, l, c, np.arange(250, len(c) - 1, 7), s, cf).items():
                take(("기준", s, ei, 0), *r)
    for name, (mk, s) in ideas(t, o, h, l, c, v, fund, tb).items():
        mk = np.nan_to_num(mk, nan=0).astype(bool)
        mk[:250] = False
        shifts = rng.integers(500, max(501, len(c) - 500), 2)
        for luck in (0, 1, 2):
            ev = np.nonzero(mk)[0]
            if luck:
                ev = np.sort((ev + shifts[luck - 1]) % len(c))
            ev = ev[ev >= 250]
            if not len(ev) or (want is not None and not any(k[0] == name and k[3] == luck for k in want)):
                continue
            for ei, r in exits(o, h, l, c, ev, s, cf).items():
                take((name, s, ei, luck), *r)
    return agg if want is None else rows


def main():
    files = sorted(glob.glob(os.path.join(rm.CACHE, "alt_*_1h.json")))
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        aggs = pool.map(coin, [(f, None) for f in files], chunksize=4)
        tot = {}
        for a in aggs:
            for k, x in a.items():
                tot[k] = tot.get(k, 0) + x
        base = {k: x[:, 1] / np.maximum(x[:, 0], 1) for k, x in tot.items() if k[0] == "기준"}
        print(f"코인 {sum(1 for a in aggs if a)}개\n")
        print("=== 기준 (아무 때나 진입, 7시간마다) 거래당 %: 탐색 검증A 검증B ===")
        for ei, (tp, sl, hold) in enumerate(EXITS):
            print(f"  익절 {tp}% 손절 {sl}% {hold:2d}h: 롱 " + " ".join(f"{x:+.3f}" for x in base[("기준", 1, ei, 0)]) +
                  " | 숏 " + " ".join(f"{x:+.3f}" for x in base[("기준", -1, ei, 0)]))
        cand = set()
        for k, x in tot.items():
            if k[0] == "기준":
                continue
            m = x[:, 1] / np.maximum(x[:, 0], 1)
            if (x[:, 0] >= 60).all() and (m > 0).all() and (m > base[("기준", k[1], k[2], 0)]).all():
                cand.add(k)
        print("\n=== 가장 가까운 15개 (세 기간 중 가장 나쁜 기간의 거래당 %, 통과 여부 무관) ===")
        near = sorted(((x[:, 1] / np.maximum(x[:, 0], 1)).min(), k, x) for k, x in tot.items() if k[0] != "기준" and k[3] == 0
                      and (x[:, 0] >= 30).all())[::-1][:15]
        for worst, k, x in near:
            tp, sl, hold = EXITS[k[2]]
            print(f"  {k[0]} / 익절 {tp} 손절 {sl} {hold}h: " + " | ".join(
                f"{int(x[p, 0])}건 승 {x[p, 2] / max(x[p, 0], 1):.0%} {x[p, 1] / max(x[p, 0], 1):+.3f}%" for p in (0, 1, 2)))
        rows = [r for p in pool.map(coin, [(f, cand) for f in files], chunksize=4) for r in p]
    df = pd.DataFrame(rows, columns=["sym", "idea", "side", "exit", "luck", "te", "tx", "net"])
    dead = set(json.load(open(os.path.join(rm.CACHE, "alt_delisted.json"))))
    df["per"] = np.where(df.te < CUT1, 0, np.where(df.te < CUT2, 1, 2))
    df["dead"] = df.sym.isin(dead)
    found = {0: [], 1: [], 2: []}
    for (idea, side, ei, luck), g in df.groupby(["idea", "side", "exit", "luck"]):
        slot = [rm.one_slot(g[g.per == p][["te", "tx", "net"]].values) for p in (0, 1, 2)]
        if all(sm > 0 for _, sm, _ in slot):
            st = [g[g.per == p].net for p in (0, 1, 2)]
            b = base[("기준", side, ei, 0)]
            found[luck].append((min(x.mean() - b[p] for p, x in enumerate(st)), idea, side, ei, st, slot, g, b))
    tried = sum(1 for k in tot if k[0] != "기준" and k[3] == 0)
    print(f"\n시험 {tried}개. 운 기준 (신호 시간 무작위 이동): 통과 {len(found[1])}개, {len(found[2])}개 / 진짜: 통과 {len(found[0])}개\n")
    for edge, idea, side, ei, st, slot, g, b in sorted(found[0], key=lambda f: -f[0])[:30]:
        tp, sl, hold = EXITS[ei]
        print(f"{idea} / 익절 {tp}% 손절 {sl}% 최대 {hold}h (기준 대비 최소 +{edge:.3f}%)")
        print("   " + " | ".join(f"{nm} {len(x)}건 승 {(x > 0).mean():.0%} {x.mean():+.3f}% (기준 {b[p]:+.3f})"
                                for p, (nm, x) in enumerate(zip(P_NAMES, st))))
        print("   1포지션: " + " | ".join(f"{nm} {k}건 합 {sm:+.0f}% MDD {dd:.0f}%" for nm, (k, sm, dd) in zip(P_NAMES, slot)) +
              "  (10배면 x10)")
        for tag, sel in (("살아있는 코인", ~g.dead), ("상장폐지 코인", g.dead)):
            gg = g[sel]
            print(f"   {tag}: " + " | ".join(f"{(gg.per == p).sum()}건 {gg[gg.per == p].net.mean() if (gg.per == p).any() else 0:+.3f}%"
                                         for p in (0, 1, 2)))


if __name__ == "__main__":
    main()
