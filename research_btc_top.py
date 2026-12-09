"""BTC up-then-down turns (owner 2026-11-30: "BTC sometimes rallies then turns down; is there an algorithm? if not,
use every site / signal and build one"). Data: fetch_btc_long.py (Binance futures 1h since 2020 with taker volume,
premium index, funding, ETH, Coinbase BTC-USD, Fear & Greed).
Context: BTC made its 7-day high within the last 48 hours (it was rallying). Inside that context each trigger fires on
a closed 1h candle (24h cooldown between events). Each event is judged three ways from the next open:
  turn   BTC falls 3% before it rises 1.5% (within 48h)
  short  a BTC short, stop 1.5 / take 3 ATR14(1h), 48h limit, 0.14% cost (research_many.settle)
  fwd24  the 24h return
A detector = trigger + 0-2 conditions (feature above / below its 20/40/60/80% point among the context hours),
FOUND on 2020-2023, CHECKED on 2024-01..2025-05 and 2025-06..now. Luck baseline: the same search with the check
periods' outcomes shuffled among that trigger's events (seeds 7, 8, 9).
Usage: python research_btc_top.py > research_btc_top_out.txt (UTF-8)"""
import json, os
from itertools import combinations

import numpy as np

import research_bigbeluga as bb
import research_many as rm
import tv_indicators as tv

H, H4 = 3_600_000, 14_400_000
SPLITS = (1704067200000, 1748736000000)  # 2024-01-01, 2025-06-01
rm.HOLD = 48
cross_up, prev, roll, ema = rm.cross_up, rm.prev, rm.roll, rm.ema


def at(times, vals, t):
    """Last value whose time <= t (NaN before the first)."""
    k = np.searchsorted(times, t, "right") - 1
    return np.where(k >= 0, np.asarray(vals, float)[np.maximum(k, 0)], np.nan)


def tf4(x):
    """4h candles from the 1h ones, mapped back to each hour as the last CLOSED 4h candle's index."""
    g = x["t"] // H4
    starts = np.r_[0, np.nonzero(np.diff(g))[0] + 1]
    y = {"t": x["t"][starts], "o": x["o"][starts], "h": np.maximum.reduceat(x["h"], starts),
         "l": np.minimum.reduceat(x["l"], starts), "c": x["c"][np.r_[starts[1:] - 1, len(g) - 1]]}
    grp = np.cumsum(np.isin(np.arange(len(g)), starts)) - 1
    last = (x["t"] + H) % H4 == 0  # this hour closes its 4h candle
    k = np.where(last, grp, grp - 1)
    return y, k


def build():
    d = json.load(open(os.path.join(rm.CACHE, "btc_long.json")))
    q = np.array(d["btc"], dtype=float)[:-1]
    x = {k: q[:, i] for k, i in (("t", 0), ("o", 1), ("h", 2), ("l", 3), ("c", 4), ("v", 5), ("tb", 9))}
    t, o, h, l, c, v = (x[k] for k in "tohlcv")
    close_t = t + H - 1
    x["atr"] = A = rm.atr(h, l, c)
    r = rm.rsi(c)
    e20, e50 = ema(c, 20), ema(c, 50)
    y, k4 = tf4(x)
    m4 = lambda a: np.where(k4 >= 0, a[np.maximum(k4, 0)], np.nan)
    st4, r4, e20_4 = m4(rm.supertrend_dir(y["h"], y["l"], y["c"])), m4(rm.rsi(y["c"])), m4(ema(y["c"], 20))
    macd4 = ema(y["c"], 12) - ema(y["c"], 26)
    mh4 = m4(macd4 - ema(macd4, 9))
    new4 = np.r_[False, np.diff(k4) != 0]
    macd = ema(c, 12) - ema(c, 26)
    sig = ema(macd, 9)
    hi168, hi48 = roll(h, 168, np.max), roll(c, 48, np.max)
    ctx = roll((h >= hi168).astype(float), 48, np.max) == 1
    st1 = rm.supertrend_dir(h, l, c)
    m20, sd20 = tv.sma(c, 20), roll(c, 20, np.std)
    up_bb = m20 + 2 * sd20
    delta = 2 * x["tb"] - v  # taker buy - taker sell
    d24 = roll(delta, 24, np.sum) / roll(v, 24, np.sum)
    # prior 48h high (6..48 bars back) for divergences
    j = np.array([i - 48 + int(np.argmax(c[i - 48:i - 5])) if i >= 48 else 0 for i in range(len(c))])
    newhi = c >= hi48
    eth = np.array(d["eth"], dtype=float)
    ec = at(eth[:, 0], eth[:, 4], t)
    prem = np.array(d["premium"], dtype=float)
    cb = np.array(d["coinbase"], dtype=float)
    cbp = (at(cb[:, 0], cb[:, 1], t) / c - 1) * 100
    cbp6 = roll(np.nan_to_num(cbp), 6, np.mean)
    fund = np.array(d["funding"], dtype=float)
    fr = at(fund[:, 0], fund[:, 1], close_t) * 100
    fng = np.array(sorted(d["fng"]), dtype=float)
    adx = rm.adx_di(h, l, c)[0]
    body = np.abs(c - o)
    T = {
        "1h 종가 EMA20 하향 이탈": cross_up(e20, c),
        "1h EMA20/50 데드크로스": cross_up(e50, e20),
        "1h Supertrend 하락 전환": (st1 == -1) & (prev(st1) == 1),
        "4h Supertrend 하락 전환": new4 & (st4 == -1) & (prev(st4) == 1),
        "4h EMA20 하향 이탈": (c < e20_4) & (prev(c) >= prev(e20_4)),
        "24h 저점 이탈": c < prev(roll(l, 24, np.min)),
        "1h VIDYA 하락 전환": (lambda vv: (vv == -1) & (prev(vv) != -1))(bb.vidya_trend(h, l, c)),
        "1h MACD 0선 위 데드크로스": cross_up(sig, macd) & (macd > 0),
        "4h MACD 데드크로스": new4 & (mh4 < 0) & (prev(mh4) >= 0),
        "1h Parabolic SAR 하락 전환": tv.flips(tv.psar(h, l))[1],
        "1h Hull MA 55 하락 전환": tv.flips(np.sign(tv.hma(c, 55) - prev(tv.hma(c, 55))))[1],
        "1h QQE 하락 전환": tv.flips(tv.qqe(r))[1],
        "1h RSI 하락 다이버전스": newhi & (r < r[j] - 5),
        "4h RSI 70 하향": new4 & (r4 < 70) & (prev(r4) >= 70),
        "1h 볼밴 상단 복귀": (c < up_bb) & (prev(c) > prev(up_bb)),
        "7일 고점 긴 윗꼬리": (h >= hi168) & (h - np.maximum(o, c) >= np.maximum(2 * body, 0.5 * A)),
        "고점 거래량 폭발 음봉": (v > 3 * prev(roll(v, 24, np.mean))) & (c < o) & (hi168 - h <= A),
        "CVD 하락 다이버전스": newhi & (d24 < d24[j]) & (d24 < 0),
        "코인베이스 프리미엄 음전환": (cbp6 < 0) & (prev(cbp6) >= 0),
        "상승 후 매시간 (트리거 없음)": np.ones(len(c), bool),
    }
    F = {
        "펀딩%": fr, "펀딩 3일평균%": roll(np.nan_to_num(fr), 72, np.mean), "프리미엄%": at(prem[:, 0], prem[:, 4], t) * 100,
        "코인베이스 프리미엄%": cbp6, "ETH-BTC 24h%": (ec / prev(ec, 24) - c / prev(c, 24)) * 100,
        "공포탐욕": at(fng[:, 0], fng[:, 1], close_t), "RSI 1h": r, "RSI 4h": r4,
        "EMA50 거리 ATR": (c - e50) / A, "72h 상승%": (c / prev(c, 72) - 1) * 100, "거래량 배수": v / prev(roll(v, 24, np.mean)),
        "24h 매수비중": d24, "ADX 1h": adx, "ATR%": A / c * 100, "7일고점 대비%": (c / hi168 - 1) * 100, "4h 추세(ST)": st4,
    }
    ok = ctx & ~np.isnan(A) & (np.arange(len(c)) > 400)
    # outcomes for every hour (computed once)
    n = len(c)
    turn, short, fwd = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i in np.nonzero(ok)[0]:
        if i + 49 >= n:
            continue
        px = o[i + 1]
        lo_hit = np.nonzero(l[i + 1:i + 49] <= px * 0.97)[0]
        hi_hit = np.nonzero(h[i + 1:i + 49] >= px * 1.015)[0]
        a_, b_ = (lo_hit[0] if len(lo_hit) else 99), (hi_hit[0] if len(hi_hit) else 99)
        turn[i] = 1.0 if a_ < b_ else 0.0  # same bar: counted as not a turn
        short[i] = rm.settle(x, i, -1, (1.5, 3.0, None))[0]
        fwd[i] = (c[i + 24] / px - 1) * 100
    per = np.searchsorted(SPLITS, t)  # 0 find, 1 / 2 check
    return T, F, ok & ~np.isnan(turn), turn, short, fwd, per


def events(m):
    """24h cooldown between events."""
    out, free = [], -1
    for i in np.nonzero(m)[0]:
        if i >= free:
            out.append(i)
            free = i + 24
    return np.array(out, int)


def stat(ix, turn, short, fwd):
    if len(ix) == 0:
        return 0, np.nan, np.nan, np.nan, np.nan
    s = short[ix]
    pf = s[s > 0].sum() / max(-s[s < 0].sum(), 1e-9)
    return len(ix), turn[ix].mean(), s.mean(), pf, fwd[ix].mean()


def main():
    T, F, ok, turn, short, fwd, per = build()
    names = list(F)
    base = [stat(events(ok & (per == p)), turn, short, fwd) for p in (0, 1, 2)]
    pn = ("2020-23", "24~25.5", "25.6~")
    fmt = lambda p: f"{p[0]:4}회 하락전환 {p[1]:4.0%} 숏 {p[2]:+.2f}% PF {p[3]:.2f} 24h {p[4]:+.2f}%"
    print("상황: BTC가 최근 48시간 안에 7일 고점을 찍은 뒤 (상승 중이던 때)")
    print("기준 (상승 후 아무 때나, 24시간 간격): " + " | ".join(f"{n} {fmt(b)}" for n, b in zip(pn, base)))
    print("\n=== 트리거 하나만 ===")
    for nm, m in T.items():
        ps = [stat(events(ok & m & (per == p)), turn, short, fwd) for p in (0, 1, 2)]
        print(f"{nm}\n   " + " | ".join(f"{n} {fmt(p)}" for n, p in zip(pn, ps)))
    ctxv = {k: v[ok & (per == 0)] for k, v in F.items()}
    C = []
    for fi, nm in enumerate(names):
        col = ctxv[nm][~np.isnan(ctxv[nm])]
        if nm == "4h 추세(ST)":
            C += [(nm, ">=", 1, "4h 추세 상승"), (nm, "<=", -1, "4h 추세 하락")]
            continue
        for qv in np.unique(np.round(np.quantile(col, [0.2, 0.4, 0.6, 0.8]), 4)):
            C += [(nm, ">=", qv, f"{nm} >= {qv:g}"), (nm, "<=", qv, f"{nm} <= {qv:g}")]
    with np.errstate(invalid="ignore"):
        CM = [F[nm] >= th if op == ">=" else F[nm] <= th for nm, op, th, _ in C]

    def search(seed):
        rng, found, tried = np.random.default_rng(seed), [], 0
        tu, sh, fw = turn.copy(), short.copy(), fwd.copy()
        for nm, m in T.items():
            if seed is not None:  # shuffle check-period outcomes among this trigger's events
                for p in (1, 2):
                    ix = np.nonzero(ok & m & (per == p))[0]
                    perm = rng.permutation(ix)
                    tu[ix], sh[ix], fw[ix] = turn[perm], short[perm], fwd[perm]
            single = []
            for k, cm in enumerate(CM):
                p0 = stat(events(ok & m & cm & (per == 0)), turn, short, fwd)
                if p0[0] >= 30:
                    single.append((p0[2], k))
            top = [k for _, k in sorted(single, reverse=True)[:15]]
            for combo in [()] + [(k,) for k in top] + list(combinations(top, 2)):
                if len(combo) == 2 and C[combo[0]][0] == C[combo[1]][0]:
                    continue
                tried += 1
                mm = ok & m
                for k in combo:
                    mm = mm & CM[k]
                p0 = stat(events(mm & (per == 0)), turn, short, fwd)
                if not (p0[0] >= 30 and p0[2] > 0 and p0[3] >= 1.15 and p0[1] > base[0][1]):
                    continue
                p1, p2 = (stat(events(mm & (per == p)), tu, sh, fw) for p in (1, 2))
                if all(p[0] >= 12 and p[2] > 0 and p[3] >= 1.1 and p[1] > b[1] for p, b in ((p1, base[1]), (p2, base[2]))):
                    found.append((min(p1[2], p2[2]), nm, [C[k][3] for k in combo], p0, p1, p2))
        return tried, found

    print("\n=== 트리거 + 조건 0~2개 (2020-23에서 찾고 이후 두 기간에서 확인) ===")
    for seed in (7, 8, 9):
        print(f"운 기준 (확인 기간 결과 섞음, seed {seed}): 통과 {len(search(seed)[1])}개", flush=True)
    tried, found = search(None)
    print(f"진짜: 시험 {tried:,}개, 통과 {len(found)}개\n")
    for _, nm, cs, p0, p1, p2 in sorted(found, key=lambda f: -f[0])[:40]:
        print(f"{nm}{' + ' + ' + '.join(cs) if cs else ''}\n   " + " | ".join(f"{n} {fmt(p)}" for n, p in zip(pn, (p0, p1, p2))))


if __name__ == "__main__":
    main()
