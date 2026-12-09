"""Real-time entry engine, PAPER mode: 1m candles give trend and structure, live trades and the order book give the
timing. Trades (aggTrade), 1m kline updates and the top-10 order book (every 0.5 s) arrive over WebSocket; every 5
seconds each coin gets a long and a short score out of 100:
  EMA9 > EMA20 10 | price above session VWAP 10 | RSI7 turning up 5 | last-60s volume >= 1.5x the 1m average 15 |
  CVD accelerating 20 (real taker trades, not candles) | bids >= 55% of the top-10 book 10 |
  price beyond the 15-candle high 15 | aggressive buying >= 1.5x its 3-minute pace 10 | BTC 5m direction agrees 5.
Shorts mirror. Under 70 nothing, 70-84 watched, 85+ entry check, 90+ strong (more stretch allowed). An entry also needs
every hard gate (liquidity, spread, expected slippage, net reward/risk, BTC spike and news blocks, no open position,
orderable size) and the timing check (not stalling, not already run away). RSI over 70 never blocks.
Exits are the live bot's: chart stop capped before liquidation (bot.stop_for), take-profit bot.TAKE_PROFIT_PCT,
bot.MAX_HOLD_HOURS. Every paper trade, entry data and outcome, goes to rt_trades.csv. No real orders, no alerts.
bookTicker is not subscribed: 50 coins sent ~6000 messages/s, too much for this 1-OCPU server; best bid/ask come
from the depth stream. Open interest has no stream: it is read once per entry for the record.
Run: python3 realtime.py"""
import csv, json, logging, os, threading, time
from collections import deque

import websocket  # websocket-client (Ubuntu: apt install python3-websocket)

import bot
import market
from indicators import atr, ema, rsi

MARKET_WS = "wss://fstream.binance.com/market/stream?streams="  # trades and klines (Binance split its streams)
PUBLIC_WS = "wss://fstream.binance.com/public/stream?streams="  # order book
PER_CONN = 200            # streams per connection
EVAL_SECONDS = 5
KEEP_SECONDS = 300        # per-second trade buckets kept for the flow windows
ENTER, STRONG, WATCH = 85, 90, 70  # score tiers: a setup re-arms only after falling under WATCH
MIN_NET_RR = 1.5          # (take - costs) / (stop + costs)
MAX_SLIPPAGE_PCT = 0.05   # expected fill vs mid; beyond it an IOC limit at this cap
BTC_SPIKE_PCT = 1.5       # the spec's BTC gate for this engine (the live bot dropped its own on 2026-11-28)
DEPTH_MULT = 5            # the 10 book levels we would hit must hold 5x the order
MIN_STOP_PCT = 0.3        # tighter 1m stops are mostly noise
FEE_PCT, EXIT_SLIP_PCT = 0.05, 0.02  # taker fee per fill; assumed slippage on the exit
FILL_DELAY_MS = 250       # a paper entry fills on the first trade this long after the decision (order latency)
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "rt_trades.csv")
COLUMNS = ["symbol", "strategy", "tier", "phase", "side", "score", "hits", "entry_utc", "sec_in_candle",
           "decision_px", "entry_px", "order", "filled_pct", "exp_slip_pct", "slip_pct", "rsi7", "cvd15_usdt",
           "cvd60_usdt", "vol_ratio", "ema9_gap_atr", "vwap_gap_pct", "obi", "spread_pct", "btc_5m_pct", "oi",
           "oi_1h_pct", "lev", "stop_pct", "take_pct", "exit_utc", "exit_px", "result", "net_pct", "hold_min",
           "mae_pct", "mfe_pct"]
LOCK = threading.Lock()   # WebSocket threads write coin state, the 5-second loop reads it
log = logging.getLogger("rt")


def row_rest(r):
    """REST kline row -> numbers, same layout (momentum.py reads it too)."""
    return [int(r[0])] + [float(x) for x in r[1:6]] + [int(r[6]), float(r[7]), int(r[8]), float(r[9]), float(r[10])]


def row_ws(k):
    return [k["t"], float(k["o"]), float(k["h"]), float(k["l"]), float(k["c"]), float(k["v"]), k["T"], float(k["q"]),
            k["n"], float(k["V"]), float(k["Q"])]


class Coin:
    def __init__(self, sym):
        self.sym, self.c, self.cur, self.ready, self.px = sym, [], None, False, None
        self.secs = deque()  # [second, aggressive buy USDT, aggressive sell USDT, last price, base volume]
        self.bids, self.asks = [], []  # [(price, qty)] best first
        self.pv = self.vv = 0.0  # session VWAP sums over closed candles
        self.day = None

    def load(self, rows):
        """Closed 1m candles (row_rest layout), oldest first: rebuilds the history and today's VWAP."""
        self.c, self.day, self.ready = [], None, True
        for r in rows:
            self.close(r)

    def close(self, r):
        """A closed 1m candle: trend and structure are re-checked here, once per candle."""
        if not self.ready or (self.c and r[0] <= self.c[-1][0]):
            return
        if self.c and r[0] > self.c[-1][0] + 60_000:  # missed a candle (reconnect): reload history
            self.ready = False
            return
        if r[0] // 86_400_000 != self.day:  # session VWAP restarts at 00:00 UTC
            self.day, self.pv, self.vv = r[0] // 86_400_000, 0.0, 0.0
        self.pv, self.vv = self.pv + (r[2] + r[3] + r[4]) / 3 * r[5], self.vv + r[5]
        self.c.append(r)
        del self.c[:-120]
        if len(self.c) >= 60:
            h, l, cl, v = ([x[i] for x in self.c] for i in (2, 3, 4, 5))
            self.atr = atr(h, l, cl)
            self.rsi_c = [rsi(cl[:len(cl) - j], 7) for j in (2, 1, 0)]  # last three closed candles
            self.vavg = sum(v[-20:]) / 20
            self.hi15, self.lo15, self.hi5, self.lo5 = max(h[-15:]), min(l[-15:]), max(h[-5:]), min(l[-5:])
            self.hi60, self.lo60 = max(h[-60:]), min(l[-60:])

    def on_trade(self, ms, px, qty, buyer_maker):
        """One aggregated trade. Buyer is maker -> a seller hit the bid: aggressive sell (real CVD, not candles)."""
        sec = ms // 1000
        if self.secs and self.secs[-1][0] == sec:
            b = self.secs[-1]
        else:
            b = [sec, 0.0, 0.0, px, 0.0]
            self.secs.append(b)
            while self.secs[0][0] < sec - KEEP_SECONDS:
                self.secs.popleft()
        b[2 if buyer_maker else 1] += px * qty
        b[3], b[4], self.px = px, b[4] + qty, px


def features(c, now):
    """What score, gates and timing need at `now` (epoch s); None while the coin warms up. The forming candle counts at
    the latest price, so everything here is provisional until the candle closes."""
    if not c.ready or len(c.c) < 60 or c.px is None:
        return None
    px = c.px
    flow = {w: [0.0, 0.0, 0.0] for w in (5, 15, 30, 60, 180)}  # aggressive buy USDT, sell USDT, base volume
    then = {}  # seconds ago -> last price at or before then
    for b in reversed(c.secs):
        age = now - b[0]
        for w, acc in flow.items():
            if age < w:
                acc[0], acc[1], acc[2] = acc[0] + b[1], acc[1] + b[2], acc[2] + b[4]
        for w in (5, 15, 30):
            if w not in then and age >= w:
                then[w] = b[3]
    cur = c.cur if c.cur and c.cur[0] > c.c[-1][0] else None
    vw = (c.pv + ((cur[2] + cur[3] + cur[4]) / 3 * cur[5] if cur else 0)) / ((c.vv + (cur[5] if cur else 0)) or 1)
    cl = [x[4] for x in c.c[-60:]] + [px]
    bq, aq = sum(p * q for p, q in c.bids), sum(p * q for p, q in c.asks)
    bid, ask = (c.bids[0][0], c.asks[0][0]) if c.bids and c.asks else (None, None)
    return {"px": px, "atr": c.atr, "e9": ema(cl, 9)[-1], "e20": ema(cl, 20)[-1], "rsi": rsi(cl, 7), "rsi_c": c.rsi_c,
            "vwap": vw, "vavg": c.vavg, "v60": flow[60][2], "v15": flow[15][2], "v15_prev": flow[30][2] - flow[15][2],
            "buy15": flow[15][0], "sell15": flow[15][1], "buy180": flow[180][0], "sell180": flow[180][1],
            "cvd5": flow[5][0] - flow[5][1], "cvd15": flow[15][0] - flow[15][1], "cvd60": flow[60][0] - flow[60][1],
            "q15": flow[15][0] + flow[15][1], "chg5": (px / then[5] - 1) * 100 if 5 in then else 0.0,
            "chg15": (px / then[15] - 1) * 100 if 15 in then else 0.0,
            "chg30": (px / then[30] - 1) * 100 if 30 in then else 0.0,
            "obi": bq / (bq + aq) if bq + aq else None, "mid": (bid + ask) / 2 if bid else None,
            "spread": (ask - bid) / ((ask + bid) / 2) * 100 if bid else None,
            "hi15": c.hi15, "lo15": c.lo15, "hi60": c.hi60, "lo60": c.lo60,
            "hi5": max(c.hi5, cur[2] if cur else px), "lo5": min(c.lo5, cur[3] if cur else px)}


def score(f, s, btc_chg5):
    """(points, names of the conditions met) for side s: 1 long, -1 short (every condition mirrored)."""
    rs = [x if s > 0 else 100 - x for x in f["rsi_c"] + [f["rsi"]]]  # last three closed candles, then now
    mine15, other15 = (f["buy15"], f["sell15"]) if s > 0 else (f["sell15"], f["buy15"])
    pace = (f["buy180"] if s > 0 else f["sell180"]) / 12  # this side's average per 15 s over 3 minutes
    pts = {
        "EMA9/20": 10 * (s * (f["e9"] - f["e20"]) > 0),
        "VWAP": 10 * (s * (f["px"] - f["vwap"]) > 0),
        "RSI7 전환": 5 * (rs[3] > rs[2] and (rs[2] <= rs[1] or rs[1] <= rs[0])),
        "거래량": 15 * (f["v60"] >= 1.5 * f["vavg"] > 0),
        "CVD 가속": 20 * (s * f["cvd15"] > 0.2 * f["q15"] and s * f["cvd5"] / 5 > max(s * f["cvd60"] / 60, 0)),
        "호가 우위": 10 * (f["obi"] is not None and (f["obi"] if s > 0 else 1 - f["obi"]) >= 0.55),
        "고점 돌파" if s > 0 else "저점 이탈": 15 * (s * (f["px"] - (f["hi15"] if s > 0 else f["lo15"])) > 0),
        "공격 체결": 10 * (mine15 >= 1.5 * pace and mine15 > other15),
        "BTC": 5 * (s * btc_chg5 > 0),
    }
    return sum(pts.values()), [k for k, v in pts.items() if v]


def phase(f, s):
    """Where the move is, measured from the 15-candle high (low for shorts) in 1m ATRs."""
    d = s * (f["px"] - (f["hi15"] if s > 0 else f["lo15"])) / f["atr"]
    return "급등 초기" if d <= -0.5 else "돌파 직전" if d <= 0 else "돌파 순간" if d <= 0.5 else "추세 지속"


def exits(f, s, lev):
    """(stop %, take %): stop just beyond the last 5 candles' extreme (0.2 ATR buffer), at least MIN_STOP_PCT and
    capped before liquidation like the live bot; take = the live bot's take-profit."""
    edge = (f["lo5"] if s > 0 else f["hi5"]) - s * 0.2 * f["atr"]
    stop = max(s * (f["px"] - edge) / f["px"] * 100, MIN_STOP_PCT)
    return float(bot.stop_for(round(stop, 3), lev)), float(bot.TAKE_PROFIT_PCT)


def net_rr(stop, take, slip):
    cost = 2 * FEE_PCT + max(slip, 0) + EXIT_SLIP_PCT
    return (take - cost) / (stop + cost)


def order_plan(f, levels, s, qty):
    """How the entry order would go: ("MARKET", qty, avg, expected slippage % vs mid) when the book fills it within
    MAX_SLIPPAGE_PCT, else an IOC limit at that cap: ("IOC", what fills within the cap, avg, slippage)."""
    got, avg = market.walk_book(levels, qty, s)
    slip = s * (avg / f["mid"] - 1) * 100 if got else 99.0
    if got >= qty and slip <= MAX_SLIPPAGE_PCT:
        return "MARKET", got, avg, slip
    got, avg = market.walk_book(levels, qty, s, f["mid"] * (1 + s * MAX_SLIPPAGE_PCT / 100))
    return "IOC", got, avg, (s * (avg / f["mid"] - 1) * 100 if got else 0.0)


def gates(c, f, s, notional, rule, holding, block):
    """Hard rules every entry passes whatever its score -> (why not, or '' and the order plan)."""
    if c.sym in holding:
        return "이미 포지션 있음", None
    if block:
        return block, None
    if bot.VOLUME_24H.get(c.sym, 0) < bot.MIN_QUOTE_VOLUME:
        return "거래대금 부족", None
    if f["spread"] is None or f["spread"] > bot.MAX_SPREAD_PCT:
        return f"스프레드 {f['spread']}", None
    levels = c.asks if s > 0 else c.bids
    if sum(p * q for p, q in levels) < DEPTH_MULT * notional:
        return "호가 얇음", None
    qty = float(bot.floor_step(notional / f["px"], rule[0]))
    if qty * f["px"] < float(rule[2]):
        return "주문 가능 수량 미달", None
    order = order_plan(f, levels, s, qty)
    if order[1] * f["px"] < float(rule[2]):
        return "슬리피지 한도 안에서 체결 불가", None
    return "", order + (qty,)


def timing(f, s, sc, stop):
    """'' when now is a good moment to enter, else why to wait. A fresh push enters at once; a move that already ran
    (far from EMA9 / VWAP / the breakout level, or a 30-second spike) waits. RSI is not looked at."""
    a, stretch = f["atr"], 2.0 if sc >= STRONG else 1.5
    if s * f["chg5"] < 0:
        return "5초 가격 역행"
    if s * f["cvd5"] < 0:
        return "5초 체결 역전"
    if s * (f["px"] - f["e9"]) > stretch * a:
        return "EMA9에서 너무 멂"
    if s * (f["px"] - f["vwap"]) > 4 * stretch * a:
        return "VWAP에서 너무 멂"
    if s * (f["px"] - (f["hi15"] if s > 0 else f["lo15"])) > (stretch - 0.5) * a:
        return "돌파 뒤 이미 많이 감"
    if s * f["chg30"] / 100 * f["px"] > 2 * stretch * a:
        return "30초 급등 끝물"
    wall = f["hi60"] if s > 0 else f["lo60"]
    if s * (wall - f["px"]) > 0 and s * (wall - f["px"]) / f["px"] * 100 < stop:
        return "바로 앞 1시간 고점/저점"
    return ""


class Paper:
    """Paper positions, one per coin: filled on the first trade FILL_DELAY_MS after the decision (never better than
    the book walk), closed by the trade that crosses the stop or take-profit, or at the hold limit."""

    def __init__(self, path):
        self.path, self.open = path, {}  # shortcut: open paper trades are lost on restart; persist if restarts matter

    def on_trade(self, sym, ms, px):
        t = self.open.get(sym)
        if not t:
            return
        s, t["last"] = t["s"], px
        if "entry_px" not in t:
            if ms >= t["t_ms"] + FILL_DELAY_MS:
                e = s * max(s * px, s * t["exp_px"])
                t.update(entry_px=e, slip_pct=round(s * (e / t["mid"] - 1) * 100, 4), mae=0.0, mfe=0.0, filled_ms=ms,
                         stop_px=e * (1 - s * t["stop_pct"] / 100), take_px=e * (1 + s * t["take_pct"] / 100))
            return
        move = s * (px / t["entry_px"] - 1) * 100
        t["mae"], t["mfe"] = min(t["mae"], move), max(t["mfe"], move)
        if s * (px - t["stop_px"]) <= 0:
            self.close(sym, ms, px, "stop")
        elif s * (px - t["take_px"]) >= 0:
            self.close(sym, ms, px, "take")

    def expire(self, now_ms):
        for sym, t in list(self.open.items()):
            if "entry_px" not in t and now_ms - t["t_ms"] > 60_000:
                del self.open[sym]  # no trade came to fill it
            elif "entry_px" in t and now_ms - t["filled_ms"] >= bot.MAX_HOLD_HOURS * 3_600_000:
                self.close(sym, now_ms, t["last"], "time")

    def close(self, sym, ms, px, why):
        t = self.open.pop(sym)
        s = t["s"]
        row = {**t, "exit_utc": time.strftime("%m-%d %H:%M:%S", time.gmtime(ms / 1000)), "exit_px": px,
               "result": why, "net_pct": round(s * (px / t["entry_px"] - 1) * 100 - 2 * FEE_PCT - EXIT_SLIP_PCT, 4),
               "hold_min": round((ms - t["filled_ms"]) / 60000, 1), "mae_pct": round(t["mae"], 3),
               "mfe_pct": round(t["mfe"], 3), "entry_px": round(t["entry_px"], 8)}
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, COLUMNS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
        log.info("paper exit %s %s %s %+.3f%%", sym, t["side"], why, row["net_pct"])


def open_interest(sym):
    """(open interest, 1h % change) for the entry record; blanks if Binance does not answer."""
    try:
        return float(bot.api("GET", "/fapi/v1/openInterest", {"symbol": sym})["openInterest"]), market.oi_change(sym)
    except Exception:
        return "", ""


def warm_loop(coins):
    """1m history for coins not ready (since 00:00 UTC for the session VWAP, at least 100 candles), one coin every
    1.5 s so the live bot keeps most of the shared request budget."""
    while True:
        todo = [c for c in list(coins.values()) if not c.ready]
        if not todo:
            time.sleep(1)
            continue
        c = min(todo, key=lambda c: getattr(c, "tried", 0))  # a coin that keeps failing cannot block the rest
        c.tried = time.time()
        try:
            limit = min(1500, max(100, int(time.time() % 86400 // 60) + 2))
            rows = bot.api("GET", "/fapi/v1/klines", {"symbol": c.sym, "interval": "1m", "limit": limit})[:-1]
            if bot.KEY:
                bot.max_leverage(c.sym)  # cached now, so the 5-second loop never waits on it
            with LOCK:
                c.load([row_rest(r) for r in rows])
        except Exception as e:
            log.warning("history %s: %s", c.sym, e)
        time.sleep(1.5)


class Feed:
    """WebSocket connections for the followed coins: they reconnect by themselves and are rebuilt when the coin list
    changes (a missed candle then triggers a history reload)."""

    def __init__(self, coins, paper):
        self.coins, self.paper, self.socks, self.syms = coins, paper, [], set()

    def follow(self, syms):
        if set(syms) == self.syms:
            return
        for ws in self.socks:
            ws.close()
        self.syms = set(syms)
        names = sorted(s.lower() for s in syms)
        mk = [f"{s}@{k}" for s in names for k in ("aggTrade", "kline_1m")]
        pb = [f"{s}@depth10@500ms" for s in names]
        self.socks = [self._open(base, st[i:i + PER_CONN]) for base, st in ((MARKET_WS, mk), (PUBLIC_WS, pb))
                      for i in range(0, len(st), PER_CONN)]

    def _open(self, base, streams):
        ws = websocket.WebSocketApp(base + "/".join(streams), on_message=self.on_message,
                                    on_error=lambda _, e: log.warning("websocket: %s", e))
        threading.Thread(target=ws.run_forever, kwargs={"reconnect": 5}, daemon=True).start()
        return ws

    def on_message(self, _, raw):
        d = json.loads(raw).get("data") or {}
        c = self.coins.get(d.get("s"))
        if c is None:
            return
        e = d.get("e")
        with LOCK:
            if e == "aggTrade":
                px = float(d["p"])
                c.on_trade(d["T"], px, float(d["q"]), d["m"])
                self.paper.on_trade(c.sym, d["T"], px)
            elif e == "kline":
                c.cur = row_ws(d["k"])
                if d["k"]["x"]:
                    c.close(c.cur)
            elif e == "depthUpdate":
                c.bids = [(float(p), float(q)) for p, q in d["b"]]
                c.asks = [(float(p), float(q)) for p, q in d["a"]]


def pick(rules):
    """The live bot's trading universe, sized by BTC's 1h ATR like bot.run()."""
    b = bot.api("GET", "/fapi/v1/klines", {"symbol": "BTCUSDT", "interval": "1h", "limit": 31})[:-1]
    h, l, c = ([float(r[i]) for r in b] for i in (2, 3, 4))
    return bot.universe(rules, atr(h, l, c) / c[-1] * 100)[0]


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rules, coins, paper = bot.symbol_rules(), {}, Paper(LOG)
    feed = Feed(coins, paper)
    threading.Thread(target=warm_loop, args=(coins,), daemon=True).start()
    armed, last_min, last_why = {}, {}, {}
    picked_at = news_at = 0.0
    news, holidays, wallet = [], set(), bot.wallet_usdt()
    log.info("realtime paper engine: score >= %s, 5s checks, exits as the live bot, log %s", ENTER, LOG)
    while True:
        time.sleep(EVAL_SECONDS - time.time() % EVAL_SECONDS)
        now = time.time()
        try:
            if now - picked_at > 300:  # the coin list moves slowly, like the live bot's
                picked_at, syms = now, set(pick(rules)) | {"BTCUSDT"}
                wallet = bot.wallet_usdt()
                with LOCK:
                    syms |= set(paper.open)  # keep following coins with an open paper trade
                    for s in syms - set(coins):
                        coins[s] = Coin(s)
                    for s in set(coins) - syms:
                        del coins[s]
                feed.follow(syms)
                log.info("following %s coins, %s ready, %s paper trades open", len(coins),
                         sum(c.ready for c in coins.values()), len(paper.open))
            if now - news_at > 600 and os.path.exists(os.path.join(HERE, "news.json")):  # the live bot's calendar
                c = json.load(open(os.path.join(HERE, "news.json")))
                news, holidays, news_at = [tuple(e) for e in c["news"]], set(c["holidays"]), now
            todo = []
            with LOCK:
                paper.expire(now * 1000)
                btc = coins.get("BTCUSDT")
                fb = btc and features(btc, now)
                if not fb:
                    continue
                btc5, btc15 = ((fb["px"] / btc.c[-n][4] - 1) * 100 for n in (5, 15))
                block = (bot.news_block(news, now) or bot.market_block(now, holidays)
                         or (f"BTC 15분 {btc15:+.1f}% 급변" if abs(btc15) > BTC_SPIKE_PCT else ""))
                for sym, c in coins.items():
                    f = features(c, now)
                    if not f:
                        continue
                    for s in (1, -1):
                        sc, hits = score(f, s, btc5)
                        key = (sym, s)
                        if sc < WATCH:
                            armed[key] = True  # the setup reset: a later 85+ is a new, independent signal
                        if sc < ENTER or not armed.get(key, True) or last_min.get(sym) == int(now // 60):
                            continue
                        lev = bot.leverage_for(wallet, sym)
                        if bot.KEY:
                            lev = min(lev, bot.max_leverage(sym))
                        notional = float(wallet * bot.FUND_PCT / 100) * lev
                        stop, take = exits(f, s, lev)
                        why, order = gates(c, f, s, notional, rules[sym], paper.open, block)
                        if not why:
                            rr = net_rr(stop, take, order[3])
                            why = f"순손익비 {rr:.2f}" if rr < MIN_NET_RR else timing(f, s, sc, stop)
                        if why:
                            if last_why.get(key) != why:
                                log.info("%s %s %s점 보류: %s", sym, "LONG" if s > 0 else "SHORT", sc, why)
                                last_why[key] = why
                            continue
                        armed[key], last_min[sym] = False, int(now // 60)
                        todo.append({
                            "symbol": sym, "strategy": "realtime 5s", "tier": "강한 진입" if sc >= STRONG else "진입 검토",
                            "phase": phase(f, s), "side": "LONG" if s > 0 else "SHORT", "score": sc,
                            "hits": "+".join(hits), "entry_utc": time.strftime("%m-%d %H:%M:%S", time.gmtime(now)),
                            "sec_in_candle": int(now % 60), "decision_px": f["px"], "order": order[0],
                            "filled_pct": round(order[1] / order[4] * 100), "exp_slip_pct": round(order[3], 4),
                            "rsi7": round(f["rsi"], 1), "cvd15_usdt": round(f["cvd15"]),
                            "cvd60_usdt": round(f["cvd60"]), "vol_ratio": round(f["v60"] / f["vavg"], 2),
                            "ema9_gap_atr": round((f["px"] - f["e9"]) / f["atr"], 2),
                            "vwap_gap_pct": round((f["px"] / f["vwap"] - 1) * 100, 3), "obi": round(f["obi"], 3),
                            "spread_pct": round(f["spread"], 4), "btc_5m_pct": round(btc5, 3), "lev": lev,
                            "stop_pct": stop, "take_pct": take, "s": s, "t_ms": int(now * 1000),
                            "exp_px": order[2], "mid": f["mid"]})
            for rec in todo:  # network calls outside the lock
                rec["oi"], rec["oi_1h_pct"] = open_interest(rec["symbol"])
                with LOCK:
                    paper.open[rec["symbol"]] = rec
                log.info("paper entry %s %s score %s (%s) %s, %s order, expected slippage %.3f%%, stop %.2f%% take %s%%",
                         rec["symbol"], rec["side"], rec["score"], rec["hits"], rec["phase"], rec["order"],
                         rec["exp_slip_pct"], rec["stop_pct"], rec["take_pct"])
        except Exception:
            log.exception("realtime loop")


if __name__ == "__main__":
    main()
