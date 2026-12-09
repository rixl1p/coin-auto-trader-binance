"""Replay backtest of four entry methods on real Binance trades (aggTrade), replayed trade by trade through the real-time
engine's own code (realtime.Coin / features / score / timing / exits), so each 5-second decision sees the price, CVD and
volume it would have seen live:
  A 즉시 추격    momentum.breakout() on each closed 1m candle, entered at the next trade
  B 눌림목       the same breakout, entered when one of the next 5 candles pulls back to the level and closes beyond it
  C 5초 실시간   realtime.score() every 5 s + reward/risk gate + timing check, entered at the next trade
  D 돌파 순간    the first trade through the 20-candle high/low while the last 60 s traded >= 1.5x the 1m average
All exit like the live bot: stop at their own structure (>= 0.3%, at most the 15x safety stop of 4%), take +1.5%, 24h;
the trade that crosses a level closes it. Costs: 0.05% fee + 0.02% slippage per fill. One open trade per strategy and coin.
Data limits, stated, not papered over:
 - REST aggTrades reach back only 2 days (Binance -4166): ~47 hours of COINS coins, a small sample.
 - No order book history: C cannot earn its 10 book points, so its score is scaled from 90 to 100 (85 -> 77 raw);
   spread / depth / slippage gates are skipped and slippage is an assumption, not a measurement.
 - BTC's direction and spike filter come from BTC 1m candles (BTC's own trades run ~1.7M a day).
Usage: python replay.py [COINS=12] [HOURS=47]"""
import csv, gzip, json, os, sys, time
from multiprocessing import Pool, cpu_count
from statistics import mean

import bot
import momentum
import realtime as rt
from research_mom import get

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache")
SLIP, FEE = 0.02, rt.FEE_PCT
TAKE, MAX_STOP, HOLD_MS, LEV = float(bot.TAKE_PROFIT_PCT), float(bot.safety_stop_pct(15)), 24 * 3_600_000, 15
NAMES = ("A 즉시 추격", "B 눌림목", "C 5초 실시간", "D 돌파 순간")


def agg_trades(sym, start, end):
    """[(ms, price, qty, buyer is maker)] from start to end, cached as gzip CSV."""
    path = os.path.join(CACHE, f"agg_{sym}_{start // 3_600_000}_{end // 3_600_000}.csv.gz")
    if os.path.exists(path):
        with gzip.open(path, "rt") as fh:
            return [(int(a), float(b), float(c), d == "1") for a, b, c, d in csv.reader(fh)]
    out, frm, t0 = [], None, start
    while True:
        q = f"fromId={frm}" if frm is not None else f"startTime={t0}&endTime={t0 + 3_599_999}"
        batch = get(f"/fapi/v1/aggTrades?symbol={sym}&{q}&limit=1000")
        time.sleep(0.65)  # weight 20 a call: ~1850 a minute, under Binance's 2400
        if not batch:
            if frm is None and t0 + 3_600_000 < end:  # an hour without trades
                t0 += 3_600_000
                continue
            break
        out += [(r["T"], float(r["p"]), float(r["q"]), r["m"]) for r in batch if r["T"] < end]
        if batch[-1]["T"] >= end:
            break
        frm = batch[-1]["a"] + 1
    os.makedirs(CACHE, exist_ok=True)
    with gzip.open(path, "wt", newline="") as fh:
        csv.writer(fh).writerows((a, b, c, int(d)) for a, b, c, d in out)
    return out


def klines_1m(sym, start, end):
    rows = []
    while start < end:
        batch = get(f"/fapi/v1/klines?symbol={sym}&interval=1m&startTime={start}&limit=1000")
        rows += [rt.row_rest(r) for r in batch if r[6] < end]
        if len(batch) < 1000:
            break
        start = batch[-1][0] + 60_000
    return rows


def run_coin(job):
    sym, start, end, warm, btc = job
    trades = agg_trades(sym, start, end)
    c = rt.Coin(sym)
    c.load(warm)
    opened, out, armed, b_watch, d_done = {}, [], {}, [], {1: None, -1: None}
    cur, next_eval, prev, c_min, lv = None, 0, None, None, {}

    def btc_moves(ms):
        m = ms // 60_000 * 60_000 - 60_000  # last closed BTC minute
        now_, b5, b15 = btc.get(m), btc.get(m - 300_000), btc.get(m - 900_000)
        return ((now_ / b5 - 1) * 100 if now_ and b5 else 0.0), ((now_ / b15 - 1) * 100 if now_ and b15 else 0.0)

    def enter(name, s, px, ms, stop_px, **extra):
        if name in opened or abs(btc_moves(ms)[1]) > rt.BTC_SPIKE_PCT:
            return False
        e = px * (1 + s * SLIP / 100)
        stop = min(max(s * (e - stop_px) / e * 100, rt.MIN_STOP_PCT), MAX_STOP)
        opened[name] = {"s": s, "entry": e, "ms": ms, "stop": e * (1 - s * stop / 100), "take": e * (1 + s * TAKE / 100),
                        "mae": 0.0, "mfe": 0.0, **extra}
        return True

    def finish(name, px, ms, why):
        t = opened.pop(name)
        s = t["s"]
        x = px * (1 - s * SLIP / 100)
        out.append({"strategy": name, "sym": sym, "side": "LONG" if s > 0 else "SHORT", "ms": t["ms"], "exit_ms": ms,
                    "net": s * (x / t["entry"] - 1) * 100 - 2 * FEE, "hold": (ms - t["ms"]) / 60_000, "why": why,
                    "mae": t["mae"], "mfe": t["mfe"], "phase": t.get("phase", ""), "score": t.get("score", 0)})

    def candle_closed(px, ms):
        k, h, l = c.c[-1], [x[2] for x in c.c[-21:-1]], [x[3] for x in c.c[-21:-1]]
        for w in list(b_watch):  # B: pullback to the broken level within 5 candles
            w[0] -= 1
            s, level, stop_px = w[1], w[2], w[3]
            if s * ((k[3] if s > 0 else k[2]) - stop_px) <= 0 or w[0] < 0:
                b_watch.remove(w)
            elif s * ((k[3] if s > 0 else k[2]) - (level + s * 0.2 * c.atr)) <= 0 and s * (k[4] - level) > 0:
                enter("B 눌림목", s, px, ms, stop_px)
                b_watch.remove(w)
        for s in (1, -1):  # A: the existing 1m breakout chase
            plan = momentum.breakout(c.c[-30:], s)
            if plan:
                stop_px = k[4] * (1 - s * plan["stop_pct"] / 100)
                enter("A 즉시 추격", s, px, ms, stop_px)
                b_watch.append([5, s, max(h) if s > 0 else min(l), stop_px])
        lv[1], lv[-1] = max(x[2] for x in c.c[-20:]), min(x[3] for x in c.c[-20:])  # D's levels

    for ms, px, qty, maker in trades:
        for name in list(opened):  # exits first: a trade never closes the position it opened
            t = opened[name]
            s = t["s"]
            move = s * (px / t["entry"] - 1) * 100
            t["mae"], t["mfe"] = min(t["mae"], move), max(t["mfe"], move)
            why = ("stop" if s * (px - t["stop"]) <= 0 else "take" if s * (px - t["take"]) >= 0
                   else "time" if ms - t["ms"] >= HOLD_MS else "")
            if why:
                finish(name, px, ms, why)
        minute = ms // 60_000 * 60_000
        if cur is not None and minute > cur[0]:
            c.close(cur)
            while cur[0] + 60_000 < minute:  # minutes without a trade
                cur = [cur[0] + 60_000] + [cur[4]] * 4 + [0.0, cur[0] + 119_999, 0.0, 0, 0.0, 0.0]
                c.close(cur)
            cur = None
            if len(c.c) >= 60:
                candle_closed(px, ms)
        if cur is None:
            cur = c.cur = [minute, px, px, px, px, 0.0, minute + 59_999, 0.0, 0, 0.0, 0.0]
        if ms >= next_eval and len(c.c) >= 60:  # C: the 5-second check, on the state before this trade
            now, next_eval = ms // 5000 * 5, (ms // 5000 + 1) * 5000
            f = rt.features(c, now)
            btc5 = btc_moves(ms)[0]
            for s in (1, -1) if f else ():
                raw, hits = rt.score(f, s, btc5)
                sc = round(raw / 0.9)  # no book history: 90 points possible, scaled to the live 100
                if sc < rt.WATCH:
                    armed[s] = True
                if sc >= rt.ENTER and armed.get(s, True) and c_min != minute:
                    stop, take = rt.exits(f, s, LEV)
                    if rt.net_rr(stop, take, SLIP) >= rt.MIN_NET_RR and not rt.timing(f, s, sc, stop):
                        if enter("C 5초 실시간", s, px, ms, f["px"] * (1 - s * stop / 100), phase=rt.phase(f, s), score=sc):
                            armed[s], c_min = False, minute
        if prev is not None and lv:  # D: the moment price trades through the 20-candle level
            for s in (1, -1):
                level = lv[s]
                if s * (prev - level) <= 0 < s * (px - level) and d_done[s] != level:
                    f = rt.features(c, ms / 1000)
                    if f and f["v60"] >= 1.5 * f["vavg"]:
                        if enter("D 돌파 순간", s, px, ms, level - s * c.atr):
                            d_done[s] = level
        c.on_trade(ms, px, qty, maker)
        cur[2], cur[3], cur[4] = max(cur[2], px), min(cur[3], px), px
        cur[5], cur[7], cur[8] = cur[5] + qty, cur[7] + px * qty, cur[8] + 1
        if not maker:  # taker buy
            cur[9], cur[10] = cur[9] + qty, cur[10] + px * qty
        prev = px
    for name in list(opened):
        finish(name, prev, trades[-1][0], "end")
    return out


def line(xs):
    if not xs:
        return "0건"
    xs = sorted(xs, key=lambda x: x["exit_ms"])
    wins, losses = [x["net"] for x in xs if x["net"] > 0], [x["net"] for x in xs if x["net"] <= 0]
    cum = peak = mdd = 0.0
    for x in xs:
        cum += x["net"]
        peak, mdd = max(peak, cum), max(mdd, peak - cum)
    return (f"{len(xs):4}건 | 승률 {len(wins) / len(xs):4.0%} | PF {sum(wins) / -sum(losses) if losses else 99:4.2f} | "
            f"평균 {mean(x['net'] for x in xs):+.3f}% | 평균손실 {mean(losses) if losses else 0:+.3f}% | "
            f"MDD {mdd:5.2f}% | 보유 {mean(x['hold'] for x in xs):5.1f}분 | MAE {mean(x['mae'] for x in xs):+.3f}% | "
            f"MFE {mean(x['mfe'] for x in xs):+.3f}% | 미청산 {sum(x['why'] == 'end' for x in xs)}")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    hours = int(sys.argv[2]) if len(sys.argv) > 2 else 47
    end = int(time.time() // 3600 * 3_600_000)
    start = end - hours * 3_600_000
    rules = bot.symbol_rules()
    tickers = [t for t in get("/fapi/v1/ticker/24hr") if t["symbol"] in rules and t["symbol"].isascii()
               and t["symbol"] not in bot.MAJORS and time.time() * 1000 - bot.LISTED[t["symbol"]] > 14 * 86_400_000]
    syms = [t["symbol"] for t in sorted(tickers, key=lambda t: -float(t["quoteVolume"]))[:n]]
    btc = {r[0]: r[4] for r in klines_1m("BTCUSDT", start - 1_200_000, end)}
    jobs = []
    for i, s in enumerate(syms, 1):
        print(f"[{i}/{len(syms)}] {s} trades", flush=True)
        agg_trades(s, start, end)
        warm = [rt.row_rest(r) for r in get(f"/fapi/v1/klines?symbol={s}&interval=1m&endTime={start - 1}&limit=1500")]
        jobs.append((s, start, end, warm, btc))
    with Pool(max(1, cpu_count() - 1)) as pool:
        rows = [r for part in pool.map(run_coin, jobs) for r in part]
    json.dump(rows, open(os.path.join(CACHE, "replay_results.json"), "w"))
    print(f"\n{hours}시간, 코인 {len(syms)}개 ({', '.join(syms)}), 실제 체결 재생. 비용: 수수료 {FEE}% + 슬리피지 {SLIP}%(가정) x 2")
    print(f"청산: 손절 구조 기준 0.3~{MAX_STOP}%, 익절 +{TAKE}%, 최대 24시간\n")
    for name in NAMES:
        print(f"{name:9} {line([x for x in rows if x['strategy'] == name])}")
    print("\nC 5초 실시간, 구간별 / 방향별 / 점수별")
    c = [x for x in rows if x["strategy"] == NAMES[2]]
    for label, xs in ([(p, [x for x in c if x["phase"] == p]) for p in ("급등 초기", "돌파 직전", "돌파 순간", "추세 지속")]
                      + [(sd, [x for x in c if x["side"] == sd]) for sd in ("LONG", "SHORT")]
                      + [("85~89점", [x for x in c if x["score"] < 90]), ("90점 이상", [x for x in c if x["score"] >= 90])]):
        print(f"  {label:9} {line(xs)}")


if __name__ == "__main__":
    main()
