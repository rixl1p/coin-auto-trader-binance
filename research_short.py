"""Backtest of the short engine (short_engine.py) on the 30 days of 1m candles research_mom.py cached, run through the
engine's own code (short_engine.scan / plan), one closed 1m candle at a time with no look-ahead: each minute sees
only candles closed by then (5m / 15m / 1h are built from finished 1m candles).
Each strategy is tested on its own (its conditions + the risk rules, any score), then with the live score rule
(short_engine.ENTER_SCORE), and the live engine as a whole (first ready strategy at that score, one short per coin).
Exits like the live bot: the strategy's stop, take +1.5%, 24h; a 1m candle touching both counts as the stop. Entry at
the signal candle's close. Costs: 0.05% fee + 0.02% slippage per fill. A strategy re-enters a coin only after its
last short there closed and 15 minutes passed (the live cooldown).
Not tested (no history here): the 5/15/30-second checks, the order book, open interest. A 1m-candle test is not proof
of 5-second entries.
Usage: python research_short.py"""
import bisect, glob, json, os
from multiprocessing import Pool
from statistics import mean

import short_engine as se

HERE = os.path.dirname(os.path.abspath(__file__))
FEE, SLIP = 0.10, 0.04       # % per round trip
TP, MAX_HOLD, COOL = se.TP_PCT, 24 * 60, se.COOLDOWN_MIN
NAMES = ("A 일목 구름", "B 피벗 R2/R3", "C 조기 붕괴", "D 저항 매물")


def buckets(r1, minutes):
    """Finished candles of `minutes` from REST-like 1m rows -> (rows, index of the 1m row each one is known at)."""
    ms, out, ends = minutes * 60_000, [], []
    for i, r in enumerate(r1):
        b = r[0] // ms * ms
        if out and out[-1][0] == b:
            c = out[-1]
            c[2], c[3], c[4], c[5], c[7], c[10] = max(c[2], r[2]), min(c[3], r[3]), r[4], c[5] + r[5], c[7] + r[7], \
                c[10] + r[10]
            ends[-1] = i
        else:
            out.append([b, r[1], r[2], r[3], r[4], r[5], b + ms - 1, r[7], 0, 0, r[10]])
            ends.append(i)
    last_ok = (r1[-1][0] + 60_000) % ms == 0  # the final bucket counts only if its last minute is in
    return (out, ends) if last_ok else (out[:-1], ends[:-1])


def settle(r1, i, stop_pct):
    """Short from row i's close -> (net %, minutes, MAE %, MFE %) or None if the data ends first."""
    px = r1[i][4]
    stop, take, hi, lo = px * (1 + stop_pct / 100), px * (1 - TP / 100), px, px
    for j in range(i + 1, min(i + 1 + MAX_HOLD, len(r1))):
        hi, lo = max(hi, r1[j][2]), min(lo, r1[j][3])
        out = (stop if r1[j][2] >= stop else take if r1[j][3] <= take
               else r1[j][4] if j == i + MAX_HOLD else None)
        if out is not None:
            return (px / out - 1) * 100 - FEE - SLIP, j - i, -(hi / px - 1) * 100, (1 - lo / px) * 100
    return None


def run_coin(job):
    sym, path, btc_path = job
    load = lambda p: [[r[0], r[1], r[2], r[3], r[4], r[5], r[0] + 59_999, r[7], 0, 0, r[6]] for r in json.load(open(p))]
    r1 = load(path)
    btc = {r[0]: r[4] for r in json.load(open(btc_path))}
    tf = {m: buckets(r1, m) for m in (5, 15, 60)}
    max_stop = 2.0 if sym in ("BTCUSDT", "ETHUSDT") else 4.0  # the bot's safety stop at 30x / 15x
    busy, out, unsettled = {}, [], 0
    for i in range(30, len(r1) - 1):
        n = {m: bisect.bisect_right(tf[m][1], i) for m in tf}
        if n[5] < 100 or n[15] < 100 or n[60] < 50:
            continue
        k = {"1m": r1[i - 30:i + 1], "5m": tf[5][0][n[5] - 100:n[5]], "15m": tf[15][0][n[15] - 100:n[15]],
             "1h": tf[60][0][n[60] - 50:n[60]]}
        t, b15 = r1[i][0], btc.get(r1[i][0] - 900_000)
        btc_move = (btc[t] / b15 - 1) * 100 if t in btc and b15 else 0.0
        x, st, setups, _, sc, _, _ = se.scan(sym, k, btc_move, None, t + 60_000)
        engine_done = False
        for name, entry_type, stop_px, _extra in setups:
            stop, no = se.plan(x, entry_type, stop_px, max_stop)
            if no:
                continue
            modes = [name, f"{name} {se.ENTER_SCORE}+"] if sc >= se.ENTER_SCORE else [name]
            if sc >= se.ENTER_SCORE and not engine_done:
                modes.append("엔진 (실거래 규칙)")
                engine_done = True
            for mode in modes:
                if i < busy.get(mode, 0):
                    continue
                res = settle(r1, i, stop)
                if res is None:
                    unsettled += 1
                    continue
                busy[mode] = max(i + res[1], i + COOL)
                out.append({"mode": mode, "sym": sym, "t": t, "net": res[0], "hold": res[1], "mae": res[2],
                            "mfe": res[3], "timing": "하락 전" if entry_type in se.EARLY else "하락 확인 후",
                            "entry_type": entry_type, "score": sc, "stop": stop,
                            # how late: fall already made from the last hour's high, in % and in 15m ATRs
                            "drop1h": (x["hi1h"] / x["px"] - 1) * 100, "drop_atr": (x["hi1h"] - x["px"]) / x["a15"]})
    return out, unsettled


def line(xs):
    xs = sorted(xs, key=lambda x: x["t"])
    wins, losses = [x["net"] for x in xs if x["net"] > 0], [x["net"] for x in xs if x["net"] <= 0]
    cum = peak = mdd = 0.0
    for x in xs:
        cum += x["net"]
        peak, mdd = max(peak, cum), max(mdd, peak - cum)
    return (f"{len(xs):5} | {len(wins) / len(xs):4.0%} | {sum(wins) / -sum(losses) if losses else 99:4.2f} | "
            f"{mean(x['net'] for x in xs):+.3f}% | {mean(wins) if wins else 0:+.2f}% | {mean(losses) if losses else 0:+.2f}% | "
            f"{mdd:6.1f}% | {mean(x['mae'] for x in xs):+.2f}% | {mean(x['mfe'] for x in xs):+.2f}% | "
            f"{mean(x['hold'] for x in xs):4.0f}분")


def main():
    cache = os.path.join(HERE, "history_cache")
    paths = sorted(glob.glob(os.path.join(cache, "*_1m_30d.json")))
    btc = os.path.join(cache, "BTCUSDT_1m_30d.json")
    jobs = [(os.path.basename(p).split("_")[0], p, btc) for p in paths]
    with Pool(min(len(jobs), max(1, os.cpu_count() - 1))) as pool:
        parts = pool.map(run_coin, jobs)
    rows = [r for part, _ in parts for r in part]
    json.dump(rows, open(os.path.join(cache, "short_backtest.json"), "w"))
    days = (json.load(open(btc))[-1][0] - json.load(open(btc))[0][0]) / 86_400_000
    print(f"코인 {len(jobs)}개, 1분봉 {days:.0f}일 (앞 약 2일은 지표 준비), 비용 수수료 {FEE}% + 슬리피지 {SLIP}%(가정), "
          f"익절 +{TP}% / 손절 전략별 / 최대 24시간, 데이터 끝까지 안 끝난 거래 {sum(u for _, u in parts)}건 제외\n")
    print("전략 | 건수 | 승률 | PF | 순기대값 | 평균 수익 | 평균 손실 | MDD(누적%) | MAE | MFE | 보유")
    for mode in [*NAMES, *(f"{n} {se.ENTER_SCORE}+" for n in NAMES), "엔진 (실거래 규칙)"]:
        xs = [r for r in rows if r["mode"] == mode]
        print(f"{mode:16} | {line(xs) if xs else '    0'}")
        for t in ("하락 전", "하락 확인 후"):
            ys = [r for r in xs if r["timing"] == t]
            if ys:
                print(f"  └ {t:9} | {line(ys)}")
    print("\n진입 방식별 (점수 무관)")
    for et in sorted({r["entry_type"] for r in rows}):
        xs = [r for r in rows if r["entry_type"] == et and r["mode"] in NAMES]
        print(f"  {et:12} | {line(xs)}")


if __name__ == "__main__":
    main()
