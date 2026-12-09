"""BTC trend-start signals, both ways (owner 2026-11-30: "a signal that tells when a down / up trend starts, search
everything"). Data: fetch_btc_long.py (Binance futures 1h since 2020: BTC with taker volume, ETH, premium index,
funding, Coinbase BTC-USD, Fear & Greed).
Every trigger fires on a closed 1h candle (24h cooldown per side). An event is judged from the next open:
  start  price runs 3% the trigger's way before 1.5% against (within 72h)  = "a trend started"
  trend  a trend-following trade: stop 2 ATR14(1h) + 2 ATR trailing, 72h limit, 0.14% cost (research_many.settle)
  fwd72  the 72h return the trigger's way
Baseline: every hour (24h apart) per side. A signal = trigger + 0-2 conditions (feature above / below its
20/40/60/80% point), FOUND on BTC 2020-2023, CHECKED on BTC 2024-01..2025-05 and 2025-06..now, and on ETH (all
years, never used to find anything). Luck baseline: the check periods' outcomes shuffled among that trigger's hours.
Usage: python research_btc_trend.py > research_btc_trend_out.txt (UTF-8)"""
import json, os
from itertools import combinations

import numpy as np

import research_bigbeluga as bb
import research_many as rm
import tv_indicators as tv
from research_btc_top import H, H4, SPLITS, at, events, tf4

rm.HOLD = 72
cross_up, prev, roll, ema = rm.cross_up, rm.prev, rm.roll, rm.ema
EXIT = (2.0, None, 2.0)
D = json.load(open(os.path.join(rm.CACHE, "btc_long.json")))


def ichimoku(h, l, c):
    tk = (roll(h, 9, np.max) + roll(l, 9, np.min)) / 2
    kj = (roll(h, 26, np.max) + roll(l, 26, np.min)) / 2
    a, b = prev((tk + kj) / 2, 26), prev((roll(h, 52, np.max) + roll(l, 52, np.min)) / 2, 26)
    return tk, kj, np.fmax(a, b), np.fmin(a, b)


def pair(m):
    """(long mask, short mask) from a +1 / -1 state's flips."""
    return (m == 1) & (prev(m) != 1), (m == -1) & (prev(m) != -1)


def build(key):
    q = np.array(D[key], dtype=float)[:-1]
    x = {k: q[:, i] for k, i in (("t", 0), ("o", 1), ("h", 2), ("l", 3), ("c", 4), ("v", 5), ("tb", 9))}
    t, o, h, l, c, v = (x[k] for k in "tohlcv")
    close_t = t + H - 1
    x["atr"] = A = rm.atr(h, l, c)
    r = rm.rsi(c)
    y, k4 = tf4(x)
    m4 = lambda a: np.where(k4 >= 0, a[np.maximum(k4, 0)], np.nan)
    new4 = np.r_[False, np.diff(k4) != 0]
    on4 = lambda m: new4 & np.nan_to_num(m4(m.astype(float))).astype(bool)  # a 4h event, seen when that 4h closes
    yh, yl, yc = y["h"], y["l"], y["c"]
    st1, st4 = rm.supertrend_dir(h, l, c), rm.supertrend_dir(yh, yl, yc)
    e20, e50, e200 = ema(c, 20), ema(c, 50), ema(c, 200)
    e20_4, e50_4 = ema(yc, 20), ema(yc, 50)
    macd4 = ema(yc, 12) - ema(yc, 26)
    adx, pdi, mdi = rm.adx_di(h, l, c)
    adx4, pdi4, mdi4 = rm.adx_di(yh, yl, yc)
    m20, sd20 = tv.sma(c, 20), roll(c, 20, np.std)
    bw = 4 * sd20 / m20
    squeeze = prev(bw) <= prev(roll(bw, 120, np.min)) * 1.1
    atrp = A / c
    calm = prev(atrp) <= prev(roll(atrp, 720, np.min)) * 1.3  # volatility near its 30-day low
    v24 = prev(roll(v, 24, np.mean))
    delta = (2 * x["tb"] - v) / np.maximum(v, 1e-12)
    d24 = roll(2 * x["tb"] - v, 24, np.sum) / roll(v, 24, np.sum)
    tk, kj, top, bot = ichimoku(yh, yl, yc)
    cloud4 = np.where(yc > top, 1, np.where(yc < bot, -1, 0))
    tk4 = np.where(tk > kj, 1, -1)
    eth = np.array(D["eth"], dtype=float)
    btc = np.array(D["btc"], dtype=float)
    other = eth if key == "btc" else btc
    oc = at(other[:, 0], other[:, 4], t)
    prem = np.array(D["premium"], dtype=float)
    cb = np.array(D["coinbase"], dtype=float)
    cbp = (at(cb[:, 0], cb[:, 1], t) / at(btc[:, 0], btc[:, 4], t) - 1) * 100
    cbp6 = roll(np.nan_to_num(cbp), 6, np.mean)
    fund = np.array(D["funding"], dtype=float)
    fr = at(fund[:, 0], fund[:, 1], close_t) * 100
    fng = np.array(sorted(D["fng"]), dtype=float)
    fg = at(fng[:, 0], fng[:, 1], close_t)
    hi = lambda n: prev(roll(h, n, np.max))
    lo = lambda n: prev(roll(l, n, np.min))
    don = lambda n: ((c > hi(n)) & (prev(c) <= prev(hi(n))), (c < lo(n)) & (prev(c) >= prev(lo(n))))
    T = {
        "1h Supertrend 전환": pair(st1),
        "4h Supertrend 전환": tuple(on4(m) for m in pair(st4)),
        "1h EMA20/50 교차": (cross_up(e20, e50), cross_up(e50, e20)),
        "1h EMA200 돌파": (cross_up(c, e200), cross_up(e200, c)),
        "4h EMA20/50 교차": (on4(cross_up(e20_4, e50_4)), on4(cross_up(e50_4, e20_4))),
        "4h MACD 교차": (on4(cross_up(macd4, ema(macd4, 9))), on4(cross_up(ema(macd4, 9), macd4))),
        "24h 고저점 돌파": don(24), "72h 고저점 돌파": don(72), "7일 고저점 돌파": don(168), "30일 고저점 돌파": don(720),
        "볼밴 수축 후 돌파": (squeeze & (c > m20 + 2 * sd20), squeeze & (c < m20 - 2 * sd20)),
        "저변동 후 24h 돌파": (calm & don(24)[0], calm & don(24)[1]),
        "거래량 2배 + 24h 돌파": (don(24)[0] & (v > 2 * v24), don(24)[1] & (v > 2 * v24)),
        "1h ADX 20 상향 + DI": (cross_up(adx, np.full(len(c), 20.0)) & (pdi > mdi), cross_up(adx, np.full(len(c), 20.0)) & (mdi > pdi)),
        "4h ADX 20 상향 + DI": tuple(on4(cross_up(adx4, np.full(len(yc), 20.0)) & m) for m in (pdi4 > mdi4, mdi4 > pdi4)),
        "1h VIDYA 전환": pair(bb.vidya_trend(h, l, c)),
        "4h VIDYA 전환": tuple(on4(m) for m in pair(bb.vidya_trend(yh, yl, yc))),
        "1h QQE 전환": tv.flips(tv.qqe(r)),
        "4h 일목 구름 돌파": tuple(on4(m) for m in pair(cloud4)),
        "4h 일목 전환/기준선 교차": tuple(on4(m) for m in pair(tk4)),
        "4h Parabolic SAR 전환": tuple(on4(m) for m in tv.flips(tv.psar(yh, yl))),
        "4h Hull MA 전환": tuple(on4(m) for m in tv.flips(np.sign(tv.hma(yc, 55) - prev(tv.hma(yc, 55))))),
        "4h 하이킨아시 전환": tuple(on4(m) for m in tv.flips(tv.heikin(y["o"], yh, yl, yc))),
        "CVD 24h 부호 전환": (cross_up(d24, np.zeros(len(c))), cross_up(np.zeros(len(c)), d24)),
        "코인베이스 프리미엄 부호 전환": (cross_up(cbp6, np.zeros(len(c))), cross_up(np.zeros(len(c)), cbp6)),
        "매시간 (트리거 없음)": (np.ones(len(c), bool), np.ones(len(c), bool)),
    }
    # features seen from a side: (array, signed?) - signed ones are multiplied by the side
    F = {
        "4h 추세(ST)": (m4(st4), True), "4h 일목 구름 위치": (m4(cloud4), True), "1일 추세 (EMA 1200)": (np.sign(c - ema(c, 1200)), True),
        "EMA200 거리 ATR": ((c - e200) / A, True), "24h 수익률%": ((c / prev(c, 24) - 1) * 100, True),
        "7일 수익률%": ((c / prev(c, 168) - 1) * 100, True), "RSI 1h": (r - 50, True), "RSI 4h": (m4(rm.rsi(yc)) - 50, True),
        "ADX 1h": (adx, False), "ADX 4h": (m4(adx4), False), "ATR%": (atrp * 100, False), "볼밴 폭%": (bw * 100, False),
        "거래량 배수": (v / v24, False), "이번 봉 매수비중": (delta, True), "24h 매수비중": (d24, True),
        "펀딩%": (fr, True), "프리미엄%": (at(prem[:, 0], prem[:, 4], t) * 100, True), "코인베이스 프리미엄%": (cbp6, True),
        "상대 코인 24h 대비%": (((oc / prev(oc, 24)) / (c / prev(c, 24)) - 1) * 100, True), "공포탐욕": (fg - 50, True),
        "UTC 시각": (((t // H) % 24).astype(float), False),
    }
    ok = ~np.isnan(A) & (np.arange(len(c)) > 1300) & (np.arange(len(c)) < len(c) - 73)
    out = {}
    for s in (1, -1):
        start, trend, fwd = np.full(len(c), np.nan), np.full(len(c), np.nan), np.full(len(c), np.nan)
        for i in np.nonzero(ok)[0]:
            px = o[i + 1]
            win = h[i + 1:i + 73] >= px * 1.03 if s > 0 else l[i + 1:i + 73] <= px * 0.97
            bad = l[i + 1:i + 73] <= px * 0.985 if s > 0 else h[i + 1:i + 73] >= px * 1.015
            a_, b_ = (np.argmax(win) if win.any() else 99), (np.argmax(bad) if bad.any() else 99)
            start[i] = 1.0 if a_ < b_ else 0.0
            trend[i] = rm.settle(x, i, s, EXIT)[0]
            fwd[i] = s * (c[i + 72] / px - 1) * 100
        out[s] = (start, trend, fwd)
    per = np.searchsorted(SPLITS, t)
    return T, F, ok, out, per


def stat(ix, o):
    start, trend, fwd = o
    if len(ix) == 0:
        return 0, np.nan, np.nan, np.nan, np.nan
    tr = trend[ix]
    return len(ix), start[ix].mean(), tr.mean(), tr[tr > 0].sum() / max(-tr[tr < 0].sum(), 1e-9), fwd[ix].mean()


def main():
    T, F, ok, out, per = build("btc")
    Te, Fe, oke, oute, _ = build("eth")
    pn = ("BTC 20-23", "BTC 24~25.5", "BTC 25.6~", "ETH 전체")
    fmt = lambda p: f"{p[0]:4}회 시작 {p[1]:4.0%} 추세매매 {p[2]:+.2f}% PF {p[3]:.2f} 72h {p[4]:+.2f}%"
    side = {1: "상승", -1: "하락"}
    for s in (1, -1):
        print(f"\n===== {side[s]} 추세 시작 =====")
        base = [stat(events(ok & (per == p)), out[s]) for p in (0, 1, 2)] + [stat(events(oke), oute[s])]
        print("기준 (아무 때나): " + " | ".join(f"{n} {fmt(b)}" for n, b in zip(pn, base)))
        k = 0 if s > 0 else 1
        for nm in T:
            ps = [stat(events(ok & T[nm][k] & (per == p)), out[s]) for p in (0, 1, 2)] + [stat(events(oke & Te[nm][k]), oute[s])]
            good = all(p[0] >= 10 and p[2] > 0 and p[1] > b[1] for p, b in zip(ps, base))
            print(f"{'✅' if good else '  '} {nm}\n   " + " | ".join(f"{n} {fmt(p)}" for n, p in zip(pn, ps)))

        C, CM, CMe = [], [], []
        for nm, (arr, signed) in F.items():
            a = arr * s if signed else arr
            col = a[ok & (per == 0)]
            col = col[~np.isnan(col)]
            for qv in np.unique(np.round(np.quantile(col, [0.2, 0.4, 0.6, 0.8]), 4)):
                for op in (">=", "<="):
                    C.append((nm, op, qv, f"{nm}{'(방향)' if signed else ''} {op} {qv:g}"))
                    ae = Fe[nm][0] * s if signed else Fe[nm][0]
                    with np.errstate(invalid="ignore"):
                        CM.append(a >= qv if op == ">=" else a <= qv)
                        CMe.append(ae >= qv if op == ">=" else ae <= qv)

        def search(seed):
            rng, found, tried = np.random.default_rng(seed), [], 0
            o_chk = tuple(z.copy() for z in out[s])
            o_eth = tuple(z.copy() for z in oute[s])
            for nm in T:
                m, me = ok & T[nm][k], oke & Te[nm][k]
                if seed is not None:
                    for ix, src, dst in [(np.nonzero(m & (per == p))[0], out[s], o_chk) for p in (1, 2)] + [(np.nonzero(me)[0], oute[s], o_eth)]:
                        perm = rng.permutation(ix)
                        for z_src, z_dst in zip(src, dst):
                            z_dst[ix] = z_src[perm]
                single = []
                for ci, cm in enumerate(CM):
                    p0 = stat(events(m & cm & (per == 0)), out[s])
                    if p0[0] >= 30:
                        single.append((p0[2], ci))
                top = [ci for _, ci in sorted(single, reverse=True)[:15]]
                for combo in [()] + [(ci,) for ci in top] + list(combinations(top, 2)):
                    if len(combo) == 2 and C[combo[0]][0] == C[combo[1]][0]:
                        continue
                    tried += 1
                    mm, mme = m.copy(), me.copy()
                    for ci in combo:
                        mm &= CM[ci]
                        mme &= CMe[ci]
                    p0 = stat(events(mm & (per == 0)), out[s])
                    if not (p0[0] >= 30 and p0[2] > 0 and p0[3] >= 1.15 and p0[1] > base[0][1]):
                        continue
                    ps = [stat(events(mm & (per == p)), o_chk) for p in (1, 2)] + [stat(events(mme), o_eth)]
                    if all(p[0] >= n and p[2] > 0 and p[3] >= 1.1 and p[1] > b[1]
                           for p, b, n in zip(ps, base[1:], (12, 12, 30))):
                        found.append((min(p[2] for p in ps), nm, [C[ci][3] for ci in combo], [p0] + ps))
            return tried, found

        print(f"\n--- {side[s]}: 트리거 + 조건 0~2개 (BTC 2020-23에서 찾고, BTC 이후 두 기간 + ETH 전체에서 확인) ---")
        for seed in (7, 8, 9):
            print(f"운 기준 (확인 결과 섞음, seed {seed}): 통과 {len(search(seed)[1])}개", flush=True)
        tried, found = search(None)
        print(f"진짜: 시험 {tried:,}개, 통과 {len(found)}개")
        for _, nm, cs, ps in sorted(found, key=lambda f: -f[0])[:30]:
            print(f"{nm}{' + ' + ' + '.join(cs) if cs else ''}\n   " + " | ".join(f"{n} {fmt(p)}" for n, p in zip(pn, ps)))


if __name__ == "__main__":
    main()
