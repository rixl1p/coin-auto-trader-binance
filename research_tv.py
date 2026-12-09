"""Round 4 (owner 2026-11-30: "bring every TradingView indicator, combine freely, find the best"): round 3 plus
the popular TradingView indicators in tv_indicators.py (13 setups, 19 conditions). Also a luck baseline: the same
search with the recent trades' results shuffled inside each setup, so the conditions cannot know them.
Round 3 (owner 2026-11-30: "combine every indicator we have"): research_many_combo.py plus the BigBeluga scripts
(research_bigbeluga.py): setups "VIDYA trend turn", "SPO reversal", "VIDYA trend + SPO"; conditions VIDYA trend on
15m / 1h / 4h (with the trade, against, flat) and the SPO value seen from the trade's side.
Round 2 (2026-11-29): no single setup paid (research_many.py), so combine them. Every trade of every
research_many setup (15m signal, next open, E1 / E2 exits) gets the conditions at its signal:
  conf   how many OTHER setups fired the same way in the last 4 candles (confluence)
  t1h / t4h  1h / 4h trend with the trade (+1), against (-1) or mixed (0)
  mv24   coin 24h move in the trade's direction %      btc1h / btc24  BTC 1h / 24h move in the trade's direction %
  atrp   15m ATR % of price    rsi  RSI14 seen from the trade's side (short: 100 - RSI)    vol  volume / 20-candle avg
  adx    ADX14                 dist (close - EMA50) / ATR in the trade's direction      pos  place in 24h range (0 low, 1 high, trade's side)
  hour   UTC hour
A combo = one setup + one exit + one or two conditions (each a feature above / below one of its 20/40/60/80% points).
Combos are FOUND on the older ~134 days only, then CHECKED on the recent 90 days (two halves) they never saw.
Kept: older n >= 150, mean > 0, PF >= 1.15; recent: each half n >= 40, mean > 0, PF >= 1.1.
Usage: python research_many_combo.py > out.txt   (UTF-8; trades cached in history_cache/many_combo_<tag>.npz)"""
import glob, json, os
from itertools import combinations
from multiprocessing import Pool

import numpy as np

import research_bigbeluga as bb
import research_many as rm
import tv_indicators as tv

FEATS = ["conf", "t1h", "t4h", "mv24", "btc1h", "btc24", "atrp", "rsi", "vol", "adx", "dist", "pos", "hour", "vid15", "vid1h", "vid4h", "spo"] + list(tv.KIND)
EXITS = [0, 1]  # E1, E2 (E3 lost everywhere)
_BTC = {}


def _tv_names():
    r = np.random.default_rng(0).normal(0, 1, 600).cumsum() + 100
    x = {"o": r, "h": r + 1, "l": r - 1, "c": r + 0.5, "v": np.ones(600), "atr": np.ones(600), "e50": r, "rsi": np.full(600, 50.0)}
    with np.errstate(all="ignore"):
        return list(tv.setups(x))


TV_NAMES = _tv_names()
EXTRA = ["VIDYA 추세 전환", "SPO 반전 신호", "VIDYA 추세 + SPO 반전"]


def btc(tag):
    if tag not in _BTC:
        q = np.array(json.load(open(os.path.join(rm.CACHE, f"BTCUSDT_{tag}.json")))["15m"][:-1], dtype=float)
        c = q[:, 4]
        _BTC[tag] = (q[:, 6], c / rm.prev(c, 4) * 100 - 100, c / rm.prev(c, 96) * 100 - 100)
    return _BTC[tag]


def coin(job):
    path, tag = job
    d = json.load(open(path))
    q = np.array(d["15m"][:-1], dtype=float)
    if len(q) < 500:
        return np.zeros((0, 6 + len(FEATS)))
    x = {k: q[:, i] for k, i in (("t", 0), ("o", 1), ("h", 2), ("l", 3), ("c", 4), ("v", 5))}
    h, l, c, v = x["h"], x["l"], x["c"], x["v"]
    for n in (9, 21, 50, 100):
        x[f"e{n}"] = rm.ema(c, n)
    x["rsi"], x["atr"] = rm.rsi(c), rm.atr(h, l, c)
    x["st"] = rm.supertrend_dir(h, l, c)
    x["adx"], x["pdi"], x["mdi"] = rm.adx_di(h, l, c)

    def trend(rows):
        a = np.array(rows[:-1], dtype=float)
        cc, e20, e50 = a[:, 4], rm.ema(a[:, 4], 20), rm.ema(a[:, 4], 50)
        k = np.searchsorted(a[:, 6], q[:, 6], "right") - 1
        up, dn = (cc > e50) & (e20 > e50), (cc < e50) & (e20 < e50)
        return np.where(k >= 0, up[np.maximum(k, 0)].astype(int) - dn[np.maximum(k, 0)].astype(int), 0)

    t1h, t4h = trend(d["1h"]), trend(d["4h"])
    x["up1h"], x["dn1h"] = t1h == 1, t1h == -1
    bt, b1, b24 = btc(tag)
    kb = np.clip(np.searchsorted(bt, q[:, 6], "right") - 1, 0, len(bt) - 1)
    mv24 = c / rm.prev(c, 96) * 100 - 100
    v20 = rm.roll(rm.prev(v), 20, np.mean)
    hi96, lo96 = rm.roll(h, 96, np.max), rm.roll(l, 96, np.min)
    pos = (c - lo96) / np.maximum(hi96 - lo96, 1e-12)
    def vid(rows):
        a = np.array(rows[:-1], dtype=float)
        k = np.searchsorted(a[:, 6], q[:, 6], "right") - 1
        return np.where(k >= 0, bb.vidya_trend(a[:, 2], a[:, 3], a[:, 4])[np.maximum(k, 0)], 0)

    v15, v1h, v4h = bb.vidya_trend(h, l, c), vid(d["1h"]), vid(d["4h"])
    spo = bb.spo_line(c)
    buy, sell = bb.spo(c, spo)
    turn_up, turn_dn = (v15 == 1) & (rm.prev(v15) != 1), (v15 == -1) & (rm.prev(v15) != -1)
    with np.errstate(all="ignore"):
        S = rm.strategies(x)
        S.update(zip(EXTRA, [(turn_up, turn_dn), (buy, sell), (buy & (v15 == 1), sell & (v15 == -1))]))
        S.update(tv.setups(x))
        TVF = tv.features(x)
    sigs = {s: [np.nan_to_num(v_[0 if s > 0 else 1]).astype(bool) for v_ in S.values()] for s in (1, -1)}
    recent = {s: [rm.roll(a.astype(float), 4, np.max) == 1 for a in sigs[s]] for s in (1, -1)}
    tot = {s: np.sum(recent[s], axis=0) for s in (1, -1)}
    out = []
    for si in range(len(S)):
        for s in (1, -1):
            idx = np.nonzero(sigs[s][si] & ~np.isnan(x["atr"]) & (np.arange(len(c)) >= 150))[0]
            for ei in EXITS:
                ex = list(rm.EXITS.values())[ei]
                free = -1
                for i in idx:
                    if i < free:
                        continue
                    r = rm.settle(x, i, s, ex)
                    if r is None:
                        break
                    f = [tot[s][i] - 1, s * t1h[i], s * t4h[i], s * mv24[i], s * b1[kb[i]], s * b24[kb[i]],
                         x["atr"][i] / c[i] * 100, x["rsi"][i] if s > 0 else 100 - x["rsi"][i], v[i] / v20[i],
                         x["adx"][i], s * (c[i] - x["e50"][i]) / x["atr"][i], pos[i] if s > 0 else 1 - pos[i],
                         (q[i, 6] // 3_600_000) % 24, s * v15[i], s * v1h[i], s * v4h[i], s * spo[i]] + [tv.seen(a[i], kd, s) for a, kd in TVF.values()]
                    out.append([si, s, ei, x["t"][i + 1], x["t"][r[1]], r[0]] + f)
                    free = r[1] + 1
    return np.array(out, dtype=float).reshape(-1, 6 + len(FEATS))  # compact: lists of numpy scalars overflow the pool pipe


def load(tag):
    path = os.path.join(rm.CACHE, f"many_tv_{tag}.npz")
    if os.path.exists(path):
        return np.load(path)["T"]
    files = sorted(p for p in glob.glob(os.path.join(rm.CACHE, f"*_{tag}.json")))
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        res = pool.map(coin, [(p, tag) for p in files])
    T = np.concatenate(res)
    np.savez_compressed(path, T=T)
    return T


def stat(a):
    if len(a) == 0:
        return 0, 0.0, 0.0, 0.0
    return len(a), (a > 0).mean(), a.mean(), a[a > 0].sum() / max(-a[a < 0].sum(), 1e-9)


def conds(F):
    """Candidate conditions (feature index, op, threshold, label) from the older period's quantiles."""
    out = []
    for fi, nm in enumerate(FEATS):
        col = F[:, fi]
        col = col[~np.isnan(col)]
        if nm in ("t1h", "t4h", "vid15", "vid1h", "vid4h") or nm in tv.TREND:
            out += [(fi, ">=", 1, f"{nm} 같은 방향"), (fi, "<=", -1, f"{nm} 반대 방향"), (fi, ">=", 0, f"{nm} 반대 아님")]
            continue
        if nm == "conf":
            out += [(fi, ">=", k, f"다른 셋업 {k}개+ 동시") for k in (1, 2, 3)]
            continue
        for qv in np.unique(np.round(np.quantile(col, [0.2, 0.4, 0.6, 0.8]), 3)):
            out += [(fi, ">=", qv, f"{nm} >= {qv:g}"), (fi, "<=", qv, f"{nm} <= {qv:g}")]
    return out


def mask(F, c):
    fi, op, th, _ = c
    with np.errstate(invalid="ignore"):
        return F[:, fi] >= th if op == ">=" else F[:, fi] <= th


def main():
    O, R = load("old90"), load("90d")
    with np.errstate(all="ignore"):
        names = list(rm.strategies(rm.dummy())) + EXTRA + TV_NAMES
    mid = np.median(R[:, 3])
    exn = list(rm.EXITS)
    print(f"이전 기간 거래 {len(O):,}건으로 조합 찾기 -> 최근 90일 거래 {len(R):,}건으로 검증\n", flush=True)
    rng, luck = np.random.default_rng(7), None
    for shuffled in (True, False):
        found = []
        tried = 0
        for si in range(len(names)):
            for s in (1, -1):
                for ei in EXITS:
                    mo = (O[:, 0] == si) & (O[:, 1] == s) & (O[:, 2] == ei)
                    mr = (R[:, 0] == si) & (R[:, 1] == s) & (R[:, 2] == ei)
                    if mo.sum() < 300:
                        continue
                    Fo, Fr, no, nr = O[mo, 6:], R[mr, 6:], O[mo, 5], R[mr, 5]
                    rr, tr = R[mr, 3], R[mr]
                    if shuffled:
                        nr = rng.permutation(nr)
                    C = conds(Fo)
                    mo_c = [mask(Fo, c) for c in C]
                    single = []
                    for k, m in enumerate(mo_c):
                        n, _, mean, pf = stat(no[m])
                        if n >= 150:
                            single.append((mean, k))
                    single.sort(reverse=True)
                    top = [k for _, k in single[:25]]
                    cands = [(k,) for k in top] + list(combinations(top, 2))
                    for combo in cands:
                        if len(combo) == 2 and C[combo[0]][0] == C[combo[1]][0]:
                            continue
                        tried += 1
                        m = np.logical_and.reduce([mo_c[k] for k in combo])
                        po = stat(no[m])
                        if not (po[0] >= 150 and po[2] > 0 and po[3] >= 1.15):
                            continue
                        mR = np.logical_and.reduce([mask(Fr, C[k]) for k in combo])
                        pa, pb = stat(nr[mR & (rr < mid)]), stat(nr[mR & (rr >= mid)])
                        ok = all(p[0] >= 40 and p[2] > 0 and p[3] >= 1.1 for p in (pa, pb))
                        found.append((ok, min(pa[2], pb[2]), names[si], s, exn[ei], [C[k][3] for k in combo], po, pa, pb,
                                      rm.one_slot(tr[mR][:, [3, 4, 5]]), rm.one_slot(O[mo][m][:, [3, 4, 5]])))
        ok = [f for f in found if f[0]]
        if shuffled:
            luck = (len(found), len(ok))
            continue
        print(f"운 기준 (최근 결과를 섞은 데이터): 이전 통과 {luck[0]:,}개 중 최근 앞뒤 통과 {luck[1]}개")
        print(f"시험한 조합 {tried:,}개, 이전 기간 통과 {len(found):,}개, 최근 90일 앞뒤 모두 통과 {len(ok)}개\n")
        fmt = lambda p: f"{p[0]:5}건 승 {p[1]:3.0%} 평균 {p[2]:+.3f}% PF {p[3]:.2f}"
        seen = set()
        ok.sort(key=lambda f: -f[1])
        for f in ok:
            key = (f[2], f[3], tuple(f[5]))
            if key in seen:
                continue
            seen.add(key)
            _, _, nm, s, ex, cs, po, pa, pb, sr, so = f
            print(f"{'롱' if s > 0 else '숏'} {nm} + {' + '.join(cs)} / {ex}\n"
                  f"   이전 {fmt(po)} | 최근앞 {fmt(pa)} | 최근뒤 {fmt(pb)}\n"
                  f"   한 번에 1포지션: 이전 {so[0]}건 합 {so[1]:+.1f}% MDD {so[2]:.1f}% | 최근 {sr[0]}건 합 {sr[1]:+.1f}% MDD {sr[2]:.1f}%")
        # how many would pass by luck: share of older-period winners that also pass recent
        print(f"\n참고: 이전 기간 통과 조합 중 최근에도 통과한 비율 {len(ok) / max(len(found), 1):.1%}")


if __name__ == "__main__":
    main()
