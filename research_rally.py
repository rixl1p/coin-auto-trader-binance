"""Owner's idea (2026-11-28): coins on Binance's Top Movers 'Rally' list keep climbing with the trend - study them and
maybe give them their own rules. Binance publishes no definition; its alerts read like '+X% in 5 minutes', so a
rally here is a coin's 5m (or 15m) gain of X% or more, the first one in an hour.
For every rally on ~208 coins, recent 90 days and an older 103 days never used for picking anything:
- does price keep going? net return (0.14% costs) 15m / 1h / 4h after buying the rally candle's close
- fixed take-profit / stop pairs, stop first when one candle hits both, 4h limit
- by context: 4h EMA20 side, BTC 1h trend, rally candle volume, 24h move, distance from the 24h high
Closed candles only, entry at the close of the rally candle (the bot would see it then).
Usage: python research_rally.py > out.txt   (UTF-8)"""
import glob, json, os
from multiprocessing import Pool

import numpy as np

from research_grid import CACHE
from research_mom import ema_s

COST = 0.14
H = {"15분": 3, "1시간": 12, "4시간": 48}
EXITS = [(1.0, 1.0), (1.5, 1.0), (2.0, 1.0), (3.0, 1.5), (5.0, 2.5), (1.5, 1.5)]  # (take-profit %, stop %)


def coin(job):
    path, btc_path = job
    d = json.load(open(path))
    r5 = d["5m"][:-1]
    if len(r5) < 400:
        return []
    T, o, h, l, c, v = (np.array([r[i] for r in r5], dtype=float) for i in (6, 1, 2, 3, 4, 5))
    r4 = d["4h"][:-1]
    T4, c4 = np.array([r[6] for r in r4]), [r[4] for r in r4]
    e20 = ema_s(c4, 20)
    b = json.load(open(btc_path))["1h"][:-1]
    bT, bc = np.array([r[6] for r in b]), [r[4] for r in b]
    b50, b200 = ema_s(bc, 50), ema_s(bc, 200)
    out, last = [], -10 ** 9
    for t in range(300, len(c) - 49):
        g5 = (c[t] / o[t] - 1) * 100
        g15 = (c[t] / o[t - 2] - 1) * 100
        if max(g5, g15) < 2.0 or t - last < 12:  # 2%+ in 5 or 15 minutes, first in an hour
            continue
        last = t
        i4 = np.searchsorted(T4, T[t], "right") - 1
        ib = np.searchsorted(bT, T[t], "right") - 1
        if i4 < 20 or ib < 200 or e20[i4] is None or b200[ib] is None:
            continue
        px = c[t]
        fwd = {k: (c[t + n] / px - 1) * 100 - COST for k, n in H.items()}
        res = []
        for tp, sl in EXITS:
            r = None
            for j in range(t + 1, t + 49):
                if l[j] <= px * (1 - sl / 100):
                    r = -sl - COST
                    break
                if h[j] >= px * (1 + tp / 100):
                    r = tp - COST
                    break
            res.append(r if r is not None else (c[t + 48] / px - 1) * 100 - COST)
        day_hi = h[t - 288:t].max()
        out.append([T[t], g5, g15, v[t] / (v[t - 20:t].mean() or 1e-12), (c[t] / c[t - 288] - 1) * 100,
                    (day_hi / px - 1) * 100, float(c4[i4] > e20[i4]), float(b50[ib] > b200[ib]),
                    *fwd.values(), *res])
    return out


COLS = ["t", "g5", "g15", "vol", "move24", "below_hi", "up4h", "btc_up"] + list(H) + [f"tp{a}/sl{b}" for a, b in EXITS]


def load(tag):
    path = os.path.join(CACHE, f"rally_{tag}.npy")
    if not os.path.exists(path):
        files = sorted(glob.glob(os.path.join(CACHE, f"*_{tag}.json")))
        btc = os.path.join(CACHE, f"BTCUSDT_{tag}.json")
        with Pool(max(1, os.cpu_count() - 1)) as pool:
            parts = pool.map(coin, [(f, btc) for f in files])
        np.save(path, np.array([r for p in parts for r in p], dtype=float))
    return np.load(path)


def main():
    data = {"최근90일": load("90d"), "이전103일": load("old90")}
    col = {k: i for i, k in enumerate(COLS)}
    days = {k: (e[:, 0].max() - e[:, 0].min()) / 86_400_000 for k, e in data.items()}

    def line(e, mk, name):
        x = e[mk]
        if len(x) < 30:
            return f"{name}: n {len(x)} (too few)"
        f = " ".join(f"{h} {x[:, col[h]].mean():+.2f}%" for h in H)
        ex = " ".join(f"{k} {x[:, col[k]].mean():+.2f}%/{(x[:, col[k]] > 0).mean():.0%}" for k in COLS[8 + len(H):])
        return f"{name}: n {len(x)} | 보유 후 평균 {f} | 익절/손절별 평균/승률 {ex}"

    for size in (2, 3, 4, 5):
        print(f"\n===== 5분 또는 15분에 {size}% 이상 급등 (rally)")
        for p, e in data.items():
            g = np.maximum(e[:, col["g5"]], e[:, col["g15"]])
            base = g >= size
            print(f"  [{p}] 하루 {base.sum() / days[p]:.1f}건")
            print("   ", line(e, base, "전체"))
            print("   ", line(e, base & (e[:, col["up4h"]] > 0) & (e[:, col["btc_up"]] > 0), "4h 상승 + BTC 상승"))
            print("   ", line(e, base & (e[:, col["vol"]] >= 5), "급등 봉 거래량 5배+"))
            print("   ", line(e, base & (e[:, col["below_hi"]] <= 0.5), "24h 신고가 근처(0.5% 이내)"))
            print("   ", line(e, base & (e[:, col["move24"]] >= 10), "24h 이미 10%+ 상승"))
            print("   ", line(e, base & (e[:, col["move24"]] < 3), "24h 3% 미만 (첫 급등)"))


if __name__ == "__main__":
    main()
