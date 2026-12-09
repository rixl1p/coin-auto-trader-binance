"""Does the '분석' long/short score (bot.lean_score) mean anything? (owner 2026-11-29: "score it and say long or short")
Every 15m candle of the cached coins: the score from the same factors (no combo signals - rare), entry at the next
open, exit 4h (16 candles) later at the close, 0.14% cost, traded the way the score points. Older ~134 days and the
recent 90 days (two halves). Usage: python research_lean.py > research_lean_out.txt (UTF-8)"""
import glob, json, os
from multiprocessing import Pool

import combo_engine as ce
from bot import lean_score

CACHE = "history_cache"
AHEAD, COST = 16, 0.14


def coin(job):
    path, tag = job
    d, b = json.load(open(path)), json.load(open(os.path.join(CACHE, f"BTCUSDT_{tag}.json")))
    q, h1 = d["15m"][:-1], d["1h"][:-1]
    if len(q) < 500 or len(h1) < 60:
        return []
    o, h, l, c = ([float(x[k]) for x in q] for k in (1, 2, 3, 4))
    e20, e50, R, A = ce._ema(c, 20), ce._ema(c, 50), ce._rsi(c), ce._adx(h, l, c)
    hc = [float(x[4]) for x in h1]
    h20, h50 = ce._ema(hc, 20), ce._ema(hc, 50)
    bc = {int(x[0]): float(x[4]) for x in b["15m"]}
    out, j = [], -1
    for i in range(300, len(c) - AHEAD - 1):
        close_ms = int(q[i][6])
        while j + 1 < len(h1) and int(h1[j + 1][6]) <= close_ms:
            j += 1
        if j < 50:
            continue
        t = int(q[i][0])
        b0, b4 = bc.get(t), bc.get(t - 4 * 900_000)
        if not (b0 and b4):
            continue
        t15 = 1 if c[i] > e50[i] and e20[i] > e50[i] else -1 if c[i] < e50[i] and e20[i] < e50[i] else 0
        t1h = 1 if hc[j] > h50[j] and h20[j] > h50[j] else -1 if hc[j] < h50[j] and h20[j] < h50[j] else 0
        pts, _ = lean_score(t15, t1h, A[i], R[i], (b0 / b4 - 1) * 100)
        out.append((t, pts, (c[i + AHEAD] / o[i + 1] - 1) * 100))
    return out


def show(rows, label):
    print(f"\n[{label}] 캔들 {len(rows):,}개")
    for p in range(-7, 8):
        r = [x[2] for x in rows if x[1] == p]
        if len(r) >= 200:
            print(f"  점수 {p:+d}: {len(r):7,}개 · 4시간 뒤 평균 {sum(r) / len(r):+.3f}% · 오른 비율 {sum(x > 0 for x in r) / len(r):.0%}")
    for at in (2, 3, 4, 5):
        tr = [x[2] - COST if x[1] >= at else -x[2] - COST for x in rows if abs(x[1]) >= at]
        if tr:
            print(f"  |점수|>={at} 점수대로 매매: {len(tr):,}건 · 평균 {sum(tr) / len(tr):+.3f}% · 승률 "
                  f"{sum(x > 0 for x in tr) / len(tr):.0%}")


def main():
    for tag in ("old90", "90d"):
        files = [p for p in sorted(glob.glob(os.path.join(CACHE, f"*_{tag}.json"))) if "BTCUSDT_" not in p]
        with Pool(max(1, os.cpu_count() - 1)) as pool:
            rows = [r for part in pool.map(coin, [(p, tag) for p in files]) for r in part]
        if tag == "old90":
            show(rows, "이전 ~134일")
        else:
            mid = sorted(x[0] for x in rows)[len(rows) // 2]
            show([x for x in rows if x[0] < mid], "최근 90일 앞")
            show([x for x in rows if x[0] >= mid], "최근 90일 뒤")


if __name__ == "__main__":
    main()
