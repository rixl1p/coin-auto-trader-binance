"""Owner 2026-12-05: "why no real scalping - make 1m / 3m / 5m price-action algorithms". No indicators: setups read
from the candles themselves (highs / lows, sweeps, volume, bar size), on 1m candles and 3m / 5m built from them,
9 months, BTC + top 40 coins + delisted ones that were alive (fetch_scalp.py).
  S  sweep: a bar pokes under the prior N-bar low and closes back above it (stops taken, buyers back) -> long; mirror
  B  breakout: close beyond the prior N-bar high on 3x volume with a 60%+ body -> follow; also fade
  P  first pullback: within 10 bars of a breakout, price comes back to the broken level and closes above it -> long
  C  compression: the last 20 bars' range under half its usual size, then a close beyond it -> follow
  I  impulse bar: range 4x the usual, closing in its last 20% -> follow / fade
Exits: fixed price % (take / stop) or the structure stop (beyond the setup's low / high) with take 1-2R; 2h limit,
stop first, entry at the next bar's open. Cost 0.14% (market both ways) and 0.06% (limit entry + limit take, maker
0.02% x2, + a little). Funding is ignored (2h). Periods: FIND (first half), CHECK A, CHECK B (a quarter each).
Pass = 60+ trades, net > 0 and > the base (random entries, same coin / tf / side / exit) in all 3 periods, and the
one-position-at-a-time replay positive in all 3. Luck: the whole search on signals shifted to random times (2 seeds).
Usage: python research_scalp.py > research_scalp_out.txt"""
import glob
import json
import os
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

import research_many as rm

CACHE = rm.CACHE
CUT1, CUT2 = pd.Timestamp("2026-07-21").value // 10**6, pd.Timestamp("2026-09-28").value // 10**6
TFS = (1, 3, 5)
COSTS = (0.14, 0.06)
FIXED = ((0.5, 0.5), (0.8, 0.5), (1.0, 0.7), (1.5, 1.0), (2.0, 1.0))
RS = (1.0, 1.5, 2.0)
EXITS = [f"익절 {tp}% 손절 {sl}%" for tp, sl in FIXED] + [f"구조 손절, 익절 {r}R" for r in RS]
SMIN, SMAX, COOL = 0.15, 2.0, 10


def bars(path, k):
    q = np.array(json.load(open(path)), float)
    live = np.nonzero(q[:, 5] > 0)[0] if len(q) else []
    q = q[:live[-1] + 1] if len(live) else q[:0]
    if len(q) < 20_000:
        return None
    if k > 1:
        key = q[:, 0] // (k * 60_000)
        st = np.r_[0, np.nonzero(np.diff(key))[0] + 1]
        q = np.c_[key[st] * k * 60_000, q[st, 1], np.maximum.reduceat(q[:, 2], st), np.minimum.reduceat(q[:, 3], st),
                  q[np.r_[st[1:] - 1, len(q) - 1], 4], np.add.reduceat(q[:, 5], st)]
    return tuple(q[:, j] for j in range(6))


def setups(o, h, l, c, v):
    """{name: (signal mask, side, structure stop price or None)}"""
    out = {}
    rng = h - l
    avr = rm.prev(rm.roll(rng, 50, np.mean))
    avv = rm.prev(rm.roll(v, 20, np.mean))
    body = np.abs(c - o) / np.where(rng > 0, rng, np.nan)
    for n in (20, 60):
        lo, hi = rm.prev(rm.roll(l, n, np.min)), rm.prev(rm.roll(h, n, np.max))
        out[f"S 스윕 {n}봉 저점 -> 롱"] = ((l < lo) & (c > lo), 1, l)
        out[f"S 스윕 {n}봉 고점 -> 숏"] = ((h > hi) & (c < hi), -1, h)
        bu = (c > hi) & (v >= 3 * avv) & (body >= 0.6) & (c > o)
        bd = (c < lo) & (v >= 3 * avv) & (body >= 0.6) & (c < o)
        out[f"B 돌파 {n}봉 고점 거래량3배 -> 롱"] = (bu, 1, l)
        out[f"B 돌파 {n}봉 저점 거래량3배 -> 숏"] = (bd, -1, h)
        out[f"B 돌파 {n}봉 고점 거래량3배 -> 숏 (가짜 돌파)"] = (bu, -1, h)
        out[f"B 돌파 {n}봉 저점 거래량3배 -> 롱 (가짜 돌파)"] = (bd, 1, l)
        lvl_u = pd.Series(np.where(c > hi, hi, np.nan)).ffill(limit=10).values
        lvl_d = pd.Series(np.where(c < lo, lo, np.nan)).ffill(limit=10).values
        pu = ~(c > hi) & (l <= lvl_u * 1.001) & (c > lvl_u)
        pd_ = ~(c < lo) & (h >= lvl_d * 0.999) & (c < lvl_d)
        out[f"P 돌파 후 첫 눌림 ({n}봉) -> 롱"] = (pu & ~rm.prev(pu.astype(float), 1).astype(bool), 1, np.minimum(l, lvl_u))
        out[f"P 이탈 후 첫 반등 ({n}봉) -> 숏"] = (pd_ & ~rm.prev(pd_.astype(float), 1).astype(bool), -1, np.maximum(h, lvl_d))
    lo20, hi20 = rm.prev(rm.roll(l, 20, np.min)), rm.prev(rm.roll(h, 20, np.max))
    box = (hi20 - lo20) / c
    tight = box < 0.5 * pd.Series(box).rolling(2000, min_periods=500).median().values
    out["C 압축 후 위로 돌파 -> 롱"] = (tight & (c > hi20), 1, lo20)
    out["C 압축 후 아래로 이탈 -> 숏"] = (tight & (c < lo20), -1, hi20)
    big = rng >= 4 * avr
    up, dn = big & (c >= h - 0.2 * rng), big & (c <= l + 0.2 * rng)
    out["I 장대양봉 고가 마감 -> 롱 (따라가기)"] = (up, 1, l)
    out["I 장대양봉 고가 마감 -> 숏 (되돌림)"] = (up, -1, h)
    out["I 장대음봉 저가 마감 -> 숏 (따라가기)"] = (dn, -1, h)
    out["I 장대음봉 저가 마감 -> 롱 (되돌림)"] = (dn, 1, l)
    return out


def cool(ix):
    keep, last = [], -10**9
    for i in ix:
        if i - last >= COOL:
            keep.append(i)
            last = i
    return np.array(keep, int)


def run_exits(o, h, l, c, ev, s, tp, sl, hold):
    """ev signal idx (entry next open), tp / sl arrays of % -> gross % and exit idx (-1 = no data)."""
    px = o[ev + 1]
    take, stop = px * (1 + s * tp / 100), px * (1 - s * sl / 100)
    g, at = np.full(len(ev), np.nan), np.full(len(ev), -1)
    alive = np.ones(len(ev), bool)
    for k in range(1, hold + 1):
        i = ev + k
        ok = alive & (i < len(c))
        ii = np.minimum(i, len(c) - 1)
        bad, good = (l[ii], h[ii]) if s > 0 else (h[ii], l[ii])
        hs = ok & (s * (bad - stop) <= 0)
        fill = np.where(s * (o[ii] - stop) > 0, stop, o[ii])
        g[hs], at[hs] = s * (fill[hs] / px[hs] - 1) * 100, ii[hs]
        alive &= ~hs
        ht = ok & alive & (s * (good - take) >= 0)
        g[ht], at[ht] = tp[ht], ii[ht]
        alive &= ~ht
        if k == hold:
            e = alive & (i < len(c))
            g[e], at[e] = s * (c[ii][e] / px[e] - 1) * 100, ii[e]
    return g, at


def events(o, h, l, c, v, t, shift_seed, sym, k):
    """[(name, side, ev, structure stop %)]; shift_seed: signals moved to random times (luck test)."""
    out = []
    n = len(c)
    rng = np.random.default_rng(zlib.crc32(f"{sym}{k}{shift_seed}".encode())) if shift_seed else None
    for name, (m, s, sp) in setups(o, h, l, c, v).items():
        ev = np.nonzero(np.nan_to_num(m.astype(float)) > 0)[0]
        ev = ev[(ev > 2000) & (ev + 2 < n)]
        if not len(ev):
            continue
        dist = s * (o[ev + 1] - sp[ev]) / o[ev + 1] * 100 + 0.05  # a hair beyond the structure
        if rng is not None:
            ev = np.sort(rng.integers(2001, n - 2, len(ev)))
        ev, dist = ev, dist
        keep = cool(ev)
        idx = np.searchsorted(ev, keep)
        out.append((name, s, keep, dist[idx]))
    return out


def coin(job):
    """job = (path, shift seed, want rows for {(tf, name, exit)} or None) -> aggregates or rows."""
    path, seed, want = job
    sym = os.path.basename(path).split("_")[1]
    agg, rows = {}, []
    for k in TFS:
        b = bars(path, k)
        if b is None:
            return None
        t, o, h, l, c, v = b
        per = np.where(t < CUT1, 0, np.where(t < CUT2, 1, 2))
        hold = 120 // k
        evs = events(o, h, l, c, v, t, seed, sym, k)
        rnd = np.sort(np.random.default_rng(zlib.crc32(f"{sym}{k}base".encode())).integers(2001, len(c) - 2, len(c) // 60))
        for s in (1, -1):  # the base: random entries, fixed exits
            for ei, (tp, sl) in enumerate(FIXED):
                g, at = run_exits(o, h, l, c, rnd, s, np.full(len(rnd), tp), np.full(len(rnd), sl), hold)
                ok = at >= 0
                key = (k, "기준", s, ei)
                agg[key] = (np.bincount(per[rnd[ok]], minlength=3), np.bincount(per[rnd[ok]], g[ok], minlength=3), 0)
        for name, s, ev, dist in evs:
            for ei, ex in enumerate(EXITS):
                if want is not None and (k, name, ei) not in want:
                    continue
                if ei < len(FIXED):
                    tp, sl = np.full(len(ev), FIXED[ei][0]), np.full(len(ev), FIXED[ei][1])
                    e2 = ev
                else:
                    okd = (dist >= SMIN) & (dist <= SMAX)
                    e2, sl = ev[okd], dist[okd]
                    tp = RS[ei - len(FIXED)] * sl
                if not len(e2):
                    continue
                g, at = run_exits(o, h, l, c, e2, s, tp, sl, hold)
                ok = at >= 0
                if want is not None:
                    rows.append(pd.DataFrame({"tf": k, "name": name, "ei": ei, "te": t[e2[ok] + 1], "tx": t[at[ok]],
                                              "g": g[ok], "per": per[e2[ok]]}))
                    continue
                p = per[e2[ok]]
                agg[(k, name, s, ei)] = (np.bincount(p, minlength=3), np.bincount(p, g[ok], minlength=3),
                                         np.bincount(p, g[ok] > COSTS[0], minlength=3))
    return rows if want is not None else agg


def merge(parts):
    tot = {}
    for a in parts:
        for key, (n, sm, w) in a.items():
            if key in tot:
                n0, s0, w0 = tot[key]
                tot[key] = (n0 + n, s0 + sm, w0 + w)
            else:
                tot[key] = (n.astype(float), sm.astype(float), np.asarray(w, float))
    return tot


def search(tot, cost):
    """Candidates passing the per-period test at this cost: [(tf, name, side, exit, means, counts, wins)]."""
    out = []
    for (k, name, s, ei), (n, sm, w) in tot.items():
        if name == "기준" or (n < 60).any():
            continue
        mean = sm / n - cost
        bi = ei if ei < len(FIXED) else 0  # structure exits: compared with the tightest fixed exit's base
        bn, bs, _ = tot[(k, "기준", s, bi)]
        base = bs / np.maximum(bn, 1) - cost
        if (mean > 0).all() and (mean > base).all():
            out.append((k, name, s, ei, mean, n, w / n))
    return out


def main():
    files = sorted(f for f in glob.glob(os.path.join(CACHE, "*_1m.json")) if "_30d" not in f)
    print(f"코인 {len(files)}개 (BTC 포함), 1분봉 9개월, 1분·3분·5분, 보유 최대 2시간, 신호 사이 최소 {COOL}봉")
    print(f"기간: 탐색 ~{pd.Timestamp(CUT1, unit='ms'):%Y-%m-%d} | 검증A ~{pd.Timestamp(CUT2, unit='ms'):%Y-%m-%d} | 검증B\n")
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        real = merge(p for p in pool.map(coin, [(f, 0, None) for f in files]) if p)
        luck = [merge(p for p in pool.map(coin, [(f, sd, None) for f in files]) if p) for sd in (1, 2)]
        for cost in COSTS:
            cands = search(real, cost)
            nl = [len(search(lk, cost)) for lk in luck]
            print(f"===== 비용 {cost}% : 통과 후보 {len(cands)}개 (가짜 신호 {nl[0]}개, {nl[1]}개) =====")
            if not cands:
                continue
            want = {(k, name, ei) for k, name, s, ei, *_ in cands}
            rows = pd.concat([r for p in pool.map(coin, [(f, 0, want) for f in files]) if p for r in p])
            for k, name, s, ei, mean, n, wr in sorted(cands, key=lambda x: -x[4].min()):
                r = rows[(rows.tf == k) & (rows.name == name) & (rows.ei == ei)]
                slots = [rm.one_slot(np.c_[x.te, x.tx, x.g - cost]) for _, x in r.groupby("per")]
                flag = "통과" if len(slots) == 3 and all(sm > 0 for _, sm, _ in slots) else "1포지션 탈락"
                print(f"  [{flag}] {k}분 {name} | {EXITS[ei]} | " + " | ".join(
                    f"{int(n[p])}건 승 {wr[p]:.0%} {mean[p]:+.3f}%" for p in range(3)) + " | 1포지션 " +
                    " / ".join(f"{sm:+.0f}% (MDD {dd:.0f})" for _, sm, dd in slots))
        print("\n===== 가까운 것 (비용 0.14%, 3기간 중 가장 나쁜 기간 평균 상위 15) =====")
        near = []
        for (k, name, s, ei), (n, sm, w) in real.items():
            if name != "기준" and (n >= 60).all():
                near.append(((sm / n).min() - COSTS[0], k, name, ei, sm / n - COSTS[0], n))
        for worst, k, name, ei, mean, n in sorted(near, key=lambda x: -x[0])[:15]:
            print(f"  {k}분 {name} | {EXITS[ei]} | " + " | ".join(f"{int(n[p])}건 {mean[p]:+.3f}%" for p in range(3)))


if __name__ == "__main__":
    main()
