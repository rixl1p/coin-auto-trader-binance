"""Owner 2026-12-05: "download long alt history, link alts to BTC, find how alts move with BTC's trend and indicators,
and work out on your own how to make money". 1h candles, 5 years (fetch_alts.py, fetch_btc_5y.py).
Part 1 - how alts follow BTC: beta / correlation by year, next-hour follow-through after a BTC hour, catch-up of alts
that lagged, fade or follow of alt-only moves.
Part 2 - event families turned into trades (entry next open, exit after h hours, 0.14% cost), scored per period:
FIND 2021-12..2024-06, CHECK A 2024-07..2025-09, CHECK B 2025-10..2026-12, next to the plain drift of the same side
and hold (all alts, every hour) so a bull market alone can't pass. One position at a time replay for the survivors.
shortcut: today's coin list (delisted coins missing) and time exits only; stops come after a family survives.
Usage: python research_btc_alts.py > research_btc_alts_out.txt"""
import glob
import json
import os
from itertools import product

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import research_many as rm

COST, HS = 0.14, (1, 4, 12, 24, 72)
P_NAMES = ("탐색 22-24", "검증A 24-25", "검증B 25-26")


def load():
    b = np.array(json.load(open(os.path.join(rm.CACHE, "btc_5y_1h.json"))), float)
    T, n = b[:, 0], len(b)
    files = sorted(glob.glob(os.path.join(rm.CACHE, "alt_*_1h.json")))
    syms = [os.path.basename(f)[4:-8] for f in files]
    O, H, L, C = (np.full((len(files), n), np.nan) for _ in range(4))
    for j, f in enumerate(files):
        q = np.array(json.load(open(f)), float)
        if not len(q):
            continue
        ix = np.searchsorted(T, q[:, 0]).clip(max=n - 1)
        ok = (T[ix] == q[:, 0]) & (q[:, 5] > 0)  # zero-volume candles (a delisted coin's flat tail) are not tradable
        O[j, ix[ok]], H[j, ix[ok]], L[j, ix[ok]], C[j, ix[ok]] = q[ok, 1], q[ok, 2], q[ok, 3], q[ok, 4]
    return T, b[:, 1], b[:, 4], syms, O, H, L, C


def ahead(x, h, fn):
    """fn (np.min / np.max) of x over the next h candles t+1..t+h, at t."""
    y = np.full_like(x, np.nan)
    y[:, :-h] = fn(sliding_window_view(x[:, 1:], h, axis=1), -1)
    return y


def shift(x, k):
    """x[:, t + k] at t (nan past the ends); works on 1-d too."""
    y = np.full_like(x, np.nan)
    if k > 0:
        y[..., :-k] = x[..., k:]
    else:
        y[..., -k:] = x[..., :x.shape[-1] + k]
    return y


def main():
    T, bo, bc, syms, O, H, L, C = load()
    n = len(T)
    gone = os.path.join(rm.CACHE, "alt_delisted.json")
    dead = np.isin(syms, json.load(open(gone)) if os.path.exists(gone) else [])
    yrs = pd.to_datetime(T, unit="ms").year.values
    per = np.where(T < pd.Timestamp("2024-07-01").value // 10**6, 0, np.where(T < pd.Timestamp("2025-10-01").value // 10**6, 1, 2))
    ra, rb = C / shift(C, -1) - 1, bc / shift(bc, -1) - 1
    # rolling 30-day beta / correlation of 1h returns, from data up to t
    A, B = pd.DataFrame(ra.T), pd.Series(rb)
    m = lambda x: x.rolling(720, min_periods=300).mean()
    mx, my = m(A), m(B)
    cov = m(A.mul(B, axis=0)).sub(mx.mul(my, axis=0))
    vb = m(B * B) - my * my
    va = m(A * A) - mx * mx
    beta = cov.div(vb, axis=0).values.T
    corr = (cov.div(np.sqrt(va.mul(vb, axis=0)))).values.T
    pct = lambda a, b: (a / b - 1) * 100
    bk = {k: pct(bc, shift(bc, -k)) for k in (1, 4, 24, 168)}
    ak = {k: pct(C, shift(C, -k)) for k in (1, 4, 24, 168)}
    res = {k: ak[k] - beta * bk[k] for k in (1, 4, 24)}
    ema50d = rm.ema(bc, 1200)
    regime = np.sign(bc - ema50d)
    o1 = shift(O, 1)
    fwd = {h: pct(shift(C, h), o1) for h in HS}  # long return, entry next open, exit close h hours later
    low = {h: pct(ahead(L, h, np.min), o1) for h in HS}
    high = {h: pct(ahead(H, h, np.max), o1) for h in HS}

    def net(s, h, sl):
        """% per event after cost with a price stop sl%. shortcut: a stop fills at its price (no gap slippage)."""
        hit = (low[h] <= -sl) if s > 0 else (high[h] >= sl)
        return np.where(hit, -sl, s * fwd[h]) - COST

    def slots(msk, s, h, sl):
        """One position at a time across coins, per period: (trades, total %, max drawdown %)."""
        v = net(s, h, sl)
        j, t = np.nonzero(msk & ~np.isnan(v))  # v is nan where t + h runs past the data
        rows = np.c_[T[t + 1], T[t + h], v[j, t]]
        return [rm.one_slot(rows[per[t] == p]) if (per[t] == p).any() else (0, 0.0, 0.0) for p in (0, 1, 2)]

    print(f"알트 {sum(~np.isnan(C).all(1))}개 (상장폐지 {dead.sum()}개 포함), BTC 1시간봉 {n:,}개 ({pd.to_datetime(T[0], unit='ms'):%Y-%m-%d} ~ "
          f"{pd.to_datetime(T[-1], unit='ms'):%Y-%m-%d})\n")
    print("=== 1. 알트가 BTC를 얼마나 따라가나 (1시간 수익률, 알트 중앙값) ===")
    for y in np.unique(yrs):
        cm = yrs == y
        bb = np.nanmedian(np.nanmean(np.where(cm, beta, np.nan), 1))
        cc = np.nanmedian(np.nanmean(np.where(cm, corr, np.nan), 1))
        print(f"  {y}: 베타 {bb:.2f} (BTC 1% -> 알트 {bb:.2f}%), 상관 {cc:.2f}")
    lead = [np.corrcoef(rb[1:-1][ok], ra[j, 2:][ok])[0, 1] for j in range(len(syms))
            for ok in [~np.isnan(ra[j, 2:]) & ~np.isnan(rb[1:-1])] if ok.sum() > 1000]
    print(f"  BTC 이번 시간 -> 알트 다음 시간 상관 (선행): 중앙값 {np.median(lead):+.3f} (0이면 바로 따라잡음)\n")

    def cell(mask, s, h):
        v = s * fwd[h] - COST
        out = []
        for p in (0, 1, 2):
            x = v[mask & (per == p)[None, :] & ~np.isnan(v)]
            out.append((len(x), x.mean() if len(x) else 0.0, (x > 0).mean() if len(x) else 0.0))
        return out

    every = np.ones_like(C, bool)
    base = {(s, h): cell(every, s, h) for s in (1, -1) for h in HS}
    print("=== 기준: 아무 때나 같은 방향·같은 보유시간 (알트 전체, 거래당 %, 비용 포함) ===")
    for (s, h), c in base.items():
        print(f"  {'롱' if s > 0 else '숏'} {h:2d}시간: " + " | ".join(f"{nm} {m_:+.3f}%" for nm, (_, m_, _) in zip(P_NAMES, c)))

    fam = []  # (name, mask, side matrix or int)
    sg = lambda x: np.sign(x)[None, :] if x.ndim == 1 else np.sign(x)
    for x, c_min, lag in product((0.7, 1.0, 1.5, 2.0), (0.0, 0.6), (False, True)):
        mk = (np.abs(bk[1]) >= x)[None, :] & (corr >= c_min)
        if lag:
            mk &= sg(bk[1]) * res[1] <= 0
        fam.append((f"A BTC 1시간 {x}%+ 따라가기" + (f", 상관 {c_min}+" if c_min else "") + (", 덜 움직인 알트" if lag else ""),
                    mk, sg(bk[1])))
    for k, x, z in product((4, 24), (1.0, 2.0, 4.0), (1.0, 2.0, 4.0)):
        mk = (np.abs(bk[k]) >= x)[None, :] & (sg(bk[k]) * res[k] <= -z)
        fam.append((f"B BTC {k}시간 {x}%+ 인데 알트가 {z}%+ 덜 감 -> 따라잡기", mk, sg(bk[k])))
        fam.append((f"B' BTC {k}시간 {x}%+ 인데 알트가 {z}%+ 덜 감 -> 반대 (약한 놈 계속 약함)", mk, -sg(bk[k])))
    for z, bcalm in product((5.0, 10.0, 20.0), (False, True)):
        for d in (1, -1):
            mk = d * res[24] >= z
            if bcalm:
                mk &= (np.abs(bk[24]) < 2)[None, :]
            tag = f"알트 단독 24시간 {'+' if d > 0 else '-'}{z}%+" + (" (BTC 조용)" if bcalm else "")
            fam.append((f"C {tag} -> 되돌림", mk, -d))
            fam.append((f"C {tag} -> 계속", mk, d))
    daily = (pd.to_datetime(T, unit="ms").hour.values == 0)[None, :]
    rel7 = ak[168] - bk[168][None, :]
    for z, reg in product((10.0, 20.0, 40.0), (False, True)):
        for d in (1, -1):
            mk = daily & (d * rel7 >= z)
            if reg:
                mk &= (regime == d)[None, :]
            tag = f"7일 BTC 대비 {'+' if d > 0 else '-'}{z}%+" + (", BTC 50일선 같은 쪽" if reg else "")
            fam.append((f"D {tag} -> 계속", mk, d))
            fam.append((f"D {tag} -> 되돌림", mk, -d))

    print(f"\n=== 2. 신호 {len(fam)}종 x 보유 {len(HS)}종: 세 기간 모두 기준보다 낫고 + 이익 (각 100건+) ===")
    def scan(off=0):
        keep = []
        for name, mk, side in fam:
            for s in (1, -1):
                msk = mk & (side == s)
                if off:  # luck test: the same signal pattern slid in time
                    msk = np.roll(msk, off, axis=1)
                if not msk.any():
                    continue
                for h in HS:
                    c = cell(msk, s, h)
                    b0 = base[(s, h)]
                    if not all(cn >= 100 and cm > 0 and cm > bm for (cn, cm, _), (_, bm, _) in zip(c, b0)):
                        continue
                    sl5 = slots(msk, s, h, 5)  # the real test: one position at a time, 5% stop, every period up
                    if all(sm > 0 for _, sm, _ in sl5):
                        keep.append((min(sm for _, sm, _ in sl5), name, s, h, c, b0, msk))
        return keep

    for off in (24 * 97 + 5, 24 * 211 + 11, 24 * 389 + 17):
        print(f"운 기준 (신호를 {off // 24}일 밀어서): 통과 {len(scan(off))}개", flush=True)
    keep = scan()
    print(f"진짜: 시험 {len(fam) * 2 * len(HS)}개 중 통과 {len(keep)}개\n")
    for edge, name, s, h, c, b0, msk in sorted(keep, key=lambda k: -k[0])[:30]:
        print(f"{'롱' if s > 0 else '숏'} {name} / {h}시간 보유 (손절 5% 1포지션 최저 기간 합 {edge:+.0f}%)")
        print("   전체 신호: " + " | ".join(f"{nm} {cn}건 승 {cw:.0%} {cm:+.3f}% (기준 {bm:+.3f})"
                                       for nm, (cn, cm, cw), (_, bm, _) in zip(P_NAMES, c, b0)))
        for sl in (3, 5, 8, 100):
            print(f"   1포지션 {'손절 ' + str(sl) + '%' if sl < 100 else '손절 없음'}: " + " | ".join(
                f"{nm} {k}건 합 {sm:+.0f}% MDD {dd:.0f}%" for nm, (k, sm, dd) in zip(P_NAMES, slots(msk, s, h, sl))))
        for tag, rowsel in (("지금 살아있는 코인만", ~dead), ("상장폐지된 코인만", dead)):
            print(f"   {tag} 손절 5%: " + " | ".join(
                f"{nm} {k}건 합 {sm:+.0f}%" for nm, (k, sm, _) in zip(P_NAMES, slots(msk & rowsel[:, None], s, h, 5))))


if __name__ == "__main__":
    main()
