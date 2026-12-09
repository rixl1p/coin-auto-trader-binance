"""Wicks and the 3m bounce long (owner's request 2026-11-29: "upper wicks mostly go back up - wait through them").
Part 1: after a 3m candle with a long wick (>= 1 ATR) in an up-trend, how often does price come back past the wick
        end within 30 min / 1 h / 2 h, against candles without one?
Part 2: the live 3m bounce entries (3m Supertrend turns up, coin 24h <= -3.36%, BTC 1h > +0.24%), next candle's open,
        2 ATR stop, 2 ATR trailing stop, Supertrend turn exit, 48h, 0.14% cost - exit variants:
  now      trail hit by any price inside the candle, best price = candle highs (what runs live, 10s mark checks)
  close    trail hit only when a candle CLOSES under it (exit at the next open); the first 2 ATR stop stays intrabar
  body     trail hit inside the candle, best price = candle body tops (an upper wick does not raise the trail)
  both     close + body
Discovery = first half of the days, check = second half.
Usage: python research_st3m_wick.py > out.txt   (UTF-8)"""
import glob, json, os
from multiprocessing import Pool

import numpy as np

import research_st3m as r3
import supertrend_engine as ste

MODES = ["now", "close", "body", "both"]
LABEL = {"now": "지금 (꼬리에도 청산)", "close": "종가가 선 아래일 때만 청산", "body": "윗꼬리로 청산선 안 올림",
         "both": "종가 청산 + 윗꼬리 무시"}
AHEAD = (10, 20, 40)  # 3m candles: 30 min, 1 h, 2 h


def sim(cands, st, e, mode):
    """Net % for a long entered at candle e's open."""
    px, atr = cands[e][1], st[e - 1][0]
    stop0, trail, best = px - 2 * atr, 2 * atr, px
    for j in range(e, min(len(cands) - 1, e + 960)):
        o, h, l, c = cands[j][1:5]
        line = max(stop0, best - trail)
        if mode in ("now", "body"):
            if l <= line:
                return ((line if o > line else o) / px - 1) * 100 - r3.COST
        else:
            if l <= stop0:
                return ((stop0 if o > stop0 else o) / px - 1) * 100 - r3.COST
            if c <= line:
                return (cands[j + 1][1] / px - 1) * 100 - r3.COST
        best = max(best, h if mode in ("now", "close") else max(o, c))
        if ste.exit_now(cands, st, "LONG", j):
            return (cands[j + 1][1] / px - 1) * 100 - r3.COST
        if j == e + 959:
            return (c / px - 1) * 100 - r3.COST
    return None


def coin(job):
    path, btc = job
    cands = [tuple(r) for r in json.load(open(path))]
    if len(cands) < 2000:
        return [], []
    x = r3.context(cands, btc)
    st = x["st"]
    o, h, l, c = (np.array([q[k] for q in cands]) for k in (1, 2, 3, 4))
    # part 1: up-trend candles; [kind, t, came back within 10/20/40]  kind 0 = plain, 1 = upper wick, 2 = lower wick
    wick = []
    for i in range(500, len(cands) - max(AHEAD)):
        if st[i][2] != 1 or not st[i][0]:
            continue
        up, dn = h[i] - max(o[i], c[i]), min(o[i], c[i]) - l[i]
        kind = 1 if up >= st[i][0] else 2 if dn >= st[i][0] else 0
        if kind == 0 and i % 10:  # plain candles: every 10th is enough for a base rate
            continue
        back = [(h[i + 1:i + 1 + n].max() > h[i]) if kind != 2 else (l[i + 1:i + 1 + n].min() < l[i]) for n in AHEAD]
        wick.append([kind, cands[i][0]] + back)
    # part 2: bounce entries
    cfg = {**ste.DEFAULTS, **ste.INSTANCES["supertrend_3m_bounce"]}
    fi = r3.FEATS
    traded, trades = {}, []
    for i in range(500, len(cands) - 12):
        sig = ste.evaluate(cands, st, cfg, traded, i)
        if not sig or sig["side"] != "LONG":
            continue
        traded[sig["trend"]] = True
        f = r3.features(x, i, 1)
        if not (f[fi.index("btc_move1h")] > 0.24 and f[fi.index("move24h")] <= -3.36):
            continue
        nets = [sim(cands, st, i + 1, m) for m in MODES]
        if None not in nets:
            trades.append([cands[i][0]] + nets)
    return wick, trades


def stats(a):
    if not len(a):
        return "0건"
    pf = a[a > 0].sum() / -a[a < 0].sum() if (a < 0).any() else float("inf")
    return f"{len(a):4}건 승률 {(a > 0).mean():4.0%} 평균 {a.mean():+.3f}% PF {pf:.2f}"


def main():
    btc = r3.btc_context()
    paths = [p for p in glob.glob(os.path.join(r3.CACHE, "*_3m.json"))]
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        res = pool.map(coin, [(p, btc) for p in paths])
    W = np.array([w for a, _ in res for w in a], dtype=float)
    T = np.array([t for _, b in res for t in b], dtype=float)
    days = (W[:, 1].max() - W[:, 1].min()) / r3.DAY
    print(f"코인 {len(paths)}개, 3분봉 {days:.0f}일\n")
    print("=== 1. 상승 추세 3분봉에서 꼬리(1 ATR 이상) 뒤에 다시 꼬리 끝을 넘는 비율 ===")
    for kind, name in ((0, "꼬리 없는 캔들: 고점을 다시 넘음"), (1, "윗꼬리 캔들: 꼬리 끝(고점)을 다시 넘음"),
                       (2, "아랫꼬리 캔들: 꼬리 끝(저점)을 다시 깨고 내려감")):
        x = W[W[:, 0] == kind]
        print(f"  {name:34} {len(x):7}개 | " + " | ".join(f"{n * 3}분 안 {x[:, 2 + k].mean():.0%}" for k, n in enumerate(AHEAD)))
    mid = np.median(T[:, 0])
    print(f"\n=== 2. 3분봉 반등 롱 ({len(T)}건) 청산 방식별 ===")
    for k, m in enumerate(MODES):
        a = T[:, 1 + k]
        print(f"  {LABEL[m]:24} 앞 {stats(a[T[:, 0] < mid])} | 뒤 {stats(a[T[:, 0] >= mid])}")


if __name__ == "__main__":
    main()
