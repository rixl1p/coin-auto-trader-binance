"""Binance USDⓈ-M futures bot. Standard library only, one-way position mode, one position at a time.

Scans BTCUSDT plus the top 24h gainers, enters on strategy.signal(), and protects every entry with
stop-loss / take-profit orders on the exchange. Settings come from environment variables (README.md).
DRY_RUN=1 (default) logs orders instead of sending them, and works without API keys.
"""
import csv, hashlib, hmac, json, logging, os, statistics, threading, time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from indicators import atr
import ai_apply
import ai_approve
import btc_signal
import chart
import cloud
import combo_engine
import dip_engine
import ml_engine
import tv_engine
import engines
import long_hunter
import market  # spreads (market.py imports bot lazily at call time, so the circular import is harmless)
import paper
import supertrend as stx
import supertrend_engine
from learn import Learner, report as learn_report
import momentum
import short_engine
import strategy
from learn import report_by_strategy
from strategy import broken, fading, signal, strength

# .env next to this file (KEY=VALUE lines); real environment variables win
_env = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(_env):
    for _line in open(_env, encoding="utf-8"):
        _k, _, _v = _line.strip().partition("=")
        if _k and not _k.startswith("#"):
            os.environ.setdefault(_k.strip(), _v.strip())

BASE = "https://fapi.binance.com"
SPOT_BASE = "https://api.binance.com"  # API key permission info lives on the spot API
KEY = os.environ.get("BINANCE_API_KEY", "")
SECRET = os.environ.get("BINANCE_API_SECRET", "")
# Scalp mode (owner's choice: high leverage, short trades). research.py, 90 days x 80 coins: calm coins + BTC 1h
# trend + RSI 50/65 with take +1.5% / stop -2% / 24h = 771 trades, 65% win, +0.22% avg (hold mode with a 6% stop
# did better, 85% / +0.47%, but a 6% stop cannot carry 15x). Stop -2% at 15x costs ~30% of margin, at 30x ~60%.
LEVERAGE = int(os.environ.get("LEVERAGE", "10"))
BOOST_LEVERAGE = int(os.environ.get("BOOST_LEVERAGE", "15"))  # every coin but the majors, at any balance
MAJORS = ("BTCUSDT", "ETHUSDT")  # always scanned; deep markets allow up to 100x+
MAJOR_BOOST_LEVERAGE = int(os.environ.get("MAJOR_BOOST_LEVERAGE", "30"))  # BTC / ETH, at any balance
FUND_PCT = Decimal(os.environ.get("FUND_PCT", "95"))  # % of available USDT used as margin; rest covers fees
# exits are % price moves, so a higher leverage scales profit and loss instead of tightening the stop
STOP_LOSS_PCT = Decimal(os.environ.get("STOP_LOSS_PCT", "2"))
TAKE_PROFIT_PCT = Decimal(os.environ.get("TAKE_PROFIT_PCT", "1.5"))
TAKE_PROFIT_PCT_STRONG = Decimal(os.environ.get("TAKE_PROFIT_PCT_STRONG", "1.5"))  # only 1.5% was tested
MAX_HOLD_HOURS = 24
SAFETY_STOP_SHARE = "0.6"  # safety stop at 60% of the way to liquidation; a hit costs ~60% of margin
STRONG_ADX = float(os.environ.get("STRONG_ADX", "30"))
TOP_MOVERS = int(os.environ.get("TOP_MOVERS", "15"))  # learner list: gainers and, separately, losers
# trading universe (spec part 2): top coins by 24h quote volume, sized by BTC's mood, minus untradeable ones
# owner's choice (2026-11-27): as many coins as the API budget allows; the 3M volume floor + spread filter leave ~150.
# The 90-day backtest covered coins down to ~1.3M USDT/day.
UNIVERSE_BUSY, UNIVERSE_NORMAL, UNIVERSE_QUIET = 100, 200, 200
UNIVERSE_MOVERS = 15         # plus the top 15 24h gainers and top 15 losers
MIN_QUOTE_VOLUME = float(os.environ.get("MIN_QUOTE_VOLUME", "3000000"))
USED_WEIGHT = [0]            # Binance X-MBX-USED-WEIGHT-1M from the latest reply (IP-wide, limit 2400/min)
LEARN_WEIGHT_CAP = 1200      # above this the learner waits for the next minute so the trading scan keeps its room
ENGINE_WEIGHT_CAP = 1000     # above this the paper engines (new engines, paper books) skip a turn
PAPER_CHECK_MIN = 5          # paper positions are checked every 5 minutes (every 1m candle in between counts)
BACKOFF = [0.0]              # no request before this epoch s: Binance said 429 / 418 (Retry-After)
MAX_SPREAD_PCT = 0.06        # best bid/ask spread
MIN_LISTED_DAYS = 14         # fresh listings: thin history, wild moves
ABNORMAL_24H_PCT = 60        # |24h change| above this: reported, not traded (owner 2026-12-05: 25 -> 60)
MAX_POSITIONS = 1            # owner 2026-11-28: one position at any balance (2 slots backtested worse); margin per entry = available x FUND_PCT / free slots
TWO_POSITIONS_FROM = Decimal("100")  # below this wallet balance (USDT) the bot holds only 1 position
DAILY_LOSS_PCT = float(os.environ.get("DAILY_LOSS_PCT", "40"))  # no new entries after losing this % of the day
LISTED = {}                  # symbol -> listing time (ms), filled by symbol_rules()
LEARNER_MOM = []  # [momentum Learner] once run() starts, for /learn
LEARNER_SHORT = []  # [short engine learning records] once run() starts, for /learn
TRADE_LIST = []              # latest trading universe, so the learner thread skips coins the trader records
JOURNAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trades.csv")
# the learner thread paper-trades nearly every crypto coin (still no stocks/gold, no non-Latin names); never entered
LEARN_TOP, LEARN_MIN_VOLUME = 1000, 1  # every coin (1 USDT: 0 would fall back to MIN_QUOTE_VOLUME)
# owner's choice (2026-11-27): coins under MIN_QUOTE_VOLUME trade only while their volume spikes. The learner thread
# (every coin each 5m) spots the spike; the coin then joins the trading list until HOT_MINUTES after the spike ends.
HOT = {}                     # symbol -> epoch s its spike stops counting
HOT_VOLUME_X, HOT_MINUTES = 3, 60  # last hour's volume vs the average hour of the day before
GOLD_TOKENS = {"PAXGUSDT", "XAUTUSDT"}  # crypto tokens that track gold: too calm for this strategy
OURS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ours.txt")  # the bot's own open position
LOSSES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "losses.txt")  # loss times, for the pause
KEEP_GOING_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "keep_going.txt")  # '계속' until (epoch s)
MUTE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mute.json")  # {"all" / "watch": until}
HALT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "halt.txt")  # owner's '정지': no new entries
# Account protection the AI improvement system can never change (owner 2026-11-30, AUTONOMY_PLAN.md): root-owned,
# read-only. A setting above it, or the file missing on a live account, stops new entries.
POLICY_FILE = os.environ.get("RISK_POLICY_FILE", "/etc/coinbot/risk_policy.json")
REPLY = threading.local()  # .on in the Telegram listener thread: answers to the owner's commands are never muted
EXIT_NOW = threading.Event()  # set by the /exit Telegram command, acted on by the trading loop within ~10s
ADOPT = []  # manual positions the owner handed over by Telegram; the trading loop (the only writer of ours) takes them
RELEASE = []  # bot positions the owner took back as manual (Telegram '수동'); the trading loop lets them go
LAST_SCAN = {"t": 0, "rows": []}  # latest trading scan: [(symbol, wait reason or "ENTRY")], for /watch
VOLUME_24H = {}  # symbol -> 24h USDT volume from the latest ticker call, for the learner
TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")  # alerts are off until both are set in .env
TG_CHAT = os.environ.get("TELEGRAM_CHAT_ID", "")
HEARTBEAT_HOUR_KST = 9  # daily "still alive" alert; silence means the server or bot is down
WATCH_REPEAT = 4 * 3600  # announce the same near-entry coin again only after 4 hours
HOLD_POLL_SECONDS =int(os.environ.get("HOLD_POLL_SECONDS", "10"))  # while the bot holds a position
NEWS_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"  # free weekly economic calendar
NEWS_BEFORE_MIN, NEWS_AFTER_MIN, NEWS_REFRESH = 30, 60, 6 * 3600
DRY_RUN = os.environ.get("DRY_RUN", "1") != "0"
TIMEFRAMES = {"4h": 300, "1h": 300, "15m": 150, "5m": 100, "1m": 31}  # 15m: 96 for wick_spikes + ATR warm-up
BREAKEVEN_AT, BREAKEVEN_LOCK = Decimal("1"), Decimal("0.15")  # at +1% move the stop to entry +0.15% (covers fees)
TRAIL_PCT = Decimal("1")         # strong trend: a trailing stop 1% behind the best price replaces the take-profit
TAKE_EARLY_AT = Decimal("0.5")   # up this much and the 5m push fades -> take the profit now
API_PAUSE = 300  # seconds without new entries after an API / loop error (owner's spec 2026-11-28)
# this many losing trades within 24h -> no new entries for PAUSE_HOURS; 0 = off (owner 2026-12-02: "3번 손절 제한 풀어줘")
PAUSE_LOSSES, PAUSE_HOURS = int(os.environ.get("PAUSE_LOSSES", "0")), 12

log = logging.getLogger("bot")


# ---------- exchange ----------
def api(method, path, params=None, signed=False, base=BASE):
    if time.time() < BACKOFF[0]:  # after a 429 / 418 every request waits; hammering on gets the IP banned
        raise RuntimeError(f"{method} {path}: Binance rate-limit pause, {BACKOFF[0] - time.time():.0f}s left")
    params = dict(params or {})
    if signed:
        params.update(timestamp=int(time.time() * 1000), recvWindow=5000)
    query = urlencode(params)
    if signed:
        query += "&signature=" + hmac.new(SECRET.encode(), query.encode(), hashlib.sha256).hexdigest()
    req = Request(f"{base}{path}?{query}", method=method, headers={"X-MBX-APIKEY": KEY})
    try:
        with urlopen(req, timeout=10) as r:
            USED_WEIGHT[0] = int(r.headers.get("X-MBX-USED-WEIGHT-1M") or 0)
            return json.load(r)
    except HTTPError as e:
        if e.code in (418, 429):
            BACKOFF[0] = time.time() + int(e.headers.get("Retry-After") or 60)
            log.warning("Binance %s: pausing all requests for %.0fs", e.code, BACKOFF[0] - time.time())
        raise RuntimeError(f"{method} {path} -> {e.code} {e.read().decode()}") from None


def write(method, path, params):
    """Order-changing calls go through here so DRY_RUN can stop them."""
    if DRY_RUN:
        log.info("DRY_RUN %s %s %s", method, path, params)
        return {"avgPrice": "0"}
    return api(method, path, params, signed=True)


def floor_step(value, step):
    """Round down to the exchange's step (lot size or tick size) and format for the API."""
    v, s = Decimal(str(value)), Decimal(step)
    return format(((v // s) * s).normalize(), "f")


def symbol_rules():
    """{symbol: (qty step, price tick, min notional)} for trading USDT perpetuals on crypto coins only
    (no stock, gold/oil or index contracts). Both trading and the learner pick coins from this."""
    rules = {}
    for s in api("GET", "/fapi/v1/exchangeInfo")["symbols"]:
        if (s["contractType"] == "PERPETUAL" and s["quoteAsset"] == "USDT" and s["status"] == "TRADING"
                and s.get("underlyingType") == "COIN" and s["symbol"] not in GOLD_TOKENS):
            f = {x["filterType"]: x for x in s["filters"]}
            rules[s["symbol"]] = (f["MARKET_LOT_SIZE"]["stepSize"], f["PRICE_FILTER"]["tickSize"],
                                  Decimal(f["MIN_NOTIONAL"]["notional"]))
            LISTED[s["symbol"]] = s.get("onboardDate", 0)
    return rules


def universe(rules, btc_atr_pct, tickers=None, spread=None):
    """Coins to trade: crypto USDT perpetuals ranked by 24h quote volume, up to 100-200 of them by market mood (busy
    BTC -> fewer, most liquid), skipping wide spreads, thin volume, listings under 14 days and abnormal
    movers (|24h| > ABNORMAL_24H_PCT). BTC and ETH always come first. Returns (coins, abnormal coins)."""
    n = UNIVERSE_BUSY if btc_atr_pct >= 1.2 else UNIVERSE_QUIET if btc_atr_pct < 0.5 else UNIVERSE_NORMAL
    tickers = tickers if tickers is not None else api("GET", "/fapi/v1/ticker/24hr")
    VOLUME_24H.update((t["symbol"], float(t["quoteVolume"])) for t in tickers)
    spread = spread if spread is not None else market.spreads()
    now, picked, abnormal = time.time() * 1000, [], []
    ok = [t for t in tickers if t["symbol"] in rules and t["symbol"].isascii()
          and (float(t["quoteVolume"]) >= MIN_QUOTE_VOLUME or HOT.get(t["symbol"], 0) > time.time())
          and spread.get(t["symbol"], 99) <= MAX_SPREAD_PCT
          and now - LISTED.get(t["symbol"], 0) >= MIN_LISTED_DAYS * 86_400_000]
    for t in sorted(ok, key=lambda t: -float(t["quoteVolume"])):
        if abs(float(t["priceChangePercent"])) > ABNORMAL_24H_PCT:
            abnormal.append(t["symbol"])
        elif len(picked) < n:
            picked.append(t["symbol"])
    # owner's request: also the biggest 24h gainers and losers, big movers included (the 1m spike guard still applies)
    by_move = sorted(ok, key=lambda t: float(t["priceChangePercent"]))
    movers = [t["symbol"] for t in reversed(by_move) if float(t["priceChangePercent"]) > 0][:UNIVERSE_MOVERS] + \
             [t["symbol"] for t in by_move if float(t["priceChangePercent"]) < 0][:UNIVERSE_MOVERS]
    picked += [s for s in movers if s not in picked]
    abnormal = [s for s in abnormal if s not in picked]
    return [s for s in MAJORS if s in picked] + [s for s in picked if s not in MAJORS], abnormal


def volume_spike(k):
    """Last hour's volume (12 closed 5m candles) is HOT_VOLUME_X+ times the average hour of the 24 before."""
    day = [float(r[5]) for r in k["1h"][-25:-1]]
    return len(day) == 24 and sum(float(r[5]) for r in k["5m"][-12:]) >= HOT_VOLUME_X * sum(day) / 24 > 0


def candidates(rules, top=None, min_volume=None):
    """BTC and ETH first, then the biggest 24h gainers (long ideas) and losers (short ideas) with enough volume."""
    top, min_volume = top or TOP_MOVERS, min_volume or MIN_QUOTE_VOLUME
    tickers = api("GET", "/fapi/v1/ticker/24hr")
    VOLUME_24H.update((t["symbol"], float(t["quoteVolume"])) for t in tickers)
    # isascii: skip non-Latin (e.g. Chinese-named) meme coins, too wild for this strategy
    liquid = sorted((t for t in tickers if t["symbol"] in rules and t["symbol"] not in MAJORS
                     and t["symbol"].isascii() and float(t["quoteVolume"]) >= min_volume), key=lambda t: float(t["priceChangePercent"]))
    gainers = [t["symbol"] for t in reversed(liquid) if float(t["priceChangePercent"]) > 0][:top]
    losers = [t["symbol"] for t in liquid if float(t["priceChangePercent"]) < 0][:top]
    return [s for s in MAJORS if s in rules] + gainers + losers


_KCACHE = {}  # (symbol, tf) -> closed candles; trading coins only (the learner's ~360 coins would use too much RAM)
TF_MS = {"4h": 14_400_000, "1h": 3_600_000, "15m": 900_000, "5m": 300_000, "3m": 180_000, "1m": 60_000}


def closed(symbol, tf, cache=True):
    """Closed candles of one timeframe. With cache, refetched only once a newer candle has closed."""
    rows = _KCACHE.get((symbol, tf)) if cache else None
    if not rows or rows[-1][6] + TF_MS[tf] < time.time() * 1000:
        rows = api("GET", "/fapi/v1/klines", {"symbol": symbol, "interval": tf,
                                              "limit": TIMEFRAMES.get(tf, 150)})[:-1]  # forming
        if cache:
            _KCACHE[(symbol, tf)] = rows
    return rows


ENGINE_LIMIT = 300  # Supertrend engine history: the ATR seed has faded after this, so live = the backtest's series


def engine_rows(symbol, tf):
    """Closed candles for the Supertrend engines (their own, longer cache; the other strategies keep theirs)."""
    rows = _KCACHE.get((symbol, tf, "engine"))
    if not rows or rows[-1][6] + TF_MS[tf] < time.time() * 1000:
        rows = api("GET", "/fapi/v1/klines", {"symbol": symbol, "interval": tf, "limit": ENGINE_LIMIT})[:-1]
        _KCACHE[(symbol, tf, "engine")] = rows
    return rows


WARN_TAGS = {"Monitoring"}  # owner 2026-11-29: Binance's high-volatility / high-risk tag; "Seed" coins stay tradable
WARN_URL = "https://www.binance.com/bapi/asset/v2/public/asset-service/product/get-products?includeEtf=true"
WARNED = {"at": 0.0, "assets": {}}  # base asset -> its WARN_TAGS; refreshed every 6h, the last list kept on failure


def binance_warning(symbol, now=None):
    """Binance's risk tags on the coin (from its spot listing; futures-only coins carry none). The website's public
    product list is not an official API: a failed refresh keeps the last list and retries in 10 minutes."""
    now = now or time.time()
    if now - WARNED["at"] > 6 * 3600:
        WARNED["at"] = now
        try:
            with urlopen(Request(WARN_URL, headers={"User-Agent": "Mozilla/5.0"}), timeout=15) as r:
                rows = json.load(r)["data"]
            assets = {}
            for x in rows:
                tags = WARN_TAGS.intersection(x.get("tags") or [])
                if tags:
                    assets.setdefault(x["b"], set()).update(tags)
            WARNED["assets"] = assets
        except Exception as e:
            WARNED["at"] = now - 6 * 3600 + 600
            log.warning("Binance risk tags not refreshed: %s", e)
    b = symbol[:-4] if symbol.endswith("USDT") else symbol
    names = [b] + [b[len(p):] for p in ("1000000", "1000", "1M") if b.startswith(p) and len(b) > len(p)]
    return sorted(set().union(*(WARNED["assets"].get(n, set()) for n in names)))


SCAN_WEIGHT_CAP = 2000  # the trading scan waits for the next minute above this instead of running into a 429


def weight_room():
    """Near Binance's 2400/min weight (restart with empty caches, many candles closing at once): sleep to the next
    minute, when the counter resets, rather than take a 429 (error alert + 5 minutes without entries)."""
    if USED_WEIGHT[0] > SCAN_WEIGHT_CAP:
        log.info("Binance weight %s/2400: scan waits for the next minute", USED_WEIGHT[0])
        time.sleep(61 - time.time() % 60)
        USED_WEIGHT[0] = 0


LONG_ROWS = {}  # symbol -> compact closed 15m candles for tv_engine (its VIDYA needs ~1500 of them)


def long_rows(symbol):
    """tv_engine's history: refetched once a newer 15m candle has closed (limit 1500 costs weight 10)."""
    rows = LONG_ROWS.get(symbol)
    if not rows or rows[-1][6] + TF_MS["15m"] < time.time() * 1000:
        raw = api("GET", "/fapi/v1/klines", {"symbol": symbol, "interval": "15m", "limit": tv_engine.ROWS})[:-1]  # 1500 = Binance max
        if len(LONG_ROWS) > 150:  # the scanned coins change over the day; drop the old ones
            LONG_ROWS.clear()
        rows = LONG_ROWS[symbol] = [(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]),
                                     int(r[6])) for r in raw]
    return rows


def klines(symbol, cache=True):
    """Closed candles for every timeframe; scanning every minute mostly costs the 1m and 5m requests."""
    return {tf: closed(symbol, tf, cache) for tf in TIMEFRAMES}


BTC_LEAD_PCT, BTC_LEAD_1H_PCT, BTC_CORR_MIN = 1.0, 1.0, 0.3


def btc_against(side, btc1m, alt1m, btc5m=None):
    """Owner 2026-12-05: BTC leads. When its last closed 1m candle moved BTC_LEAD_PCT%+, or its last hour (12 closed
    5m candles) BTC_LEAD_1H_PCT%+, no entry goes against it (up -> no short, down -> no long), unless the coin
    barely follows BTC: correlation of their 1m returns over the last hour under BTC_CORR_MIN. The 1h rule: 12 days of
    records, trades against a 1%+ BTC hour averaged -0.12% (learning, 3,600) and -2.27% (paper, 173) vs +0.13% /
    -0.12% otherwise. alt1m: the coin's closed 1m candles, or a function returning them (fetched only when BTC
    moved). -> why not, or ''."""
    if not btc1m:
        return ""
    mv = (float(btc1m[-1][4]) / float(btc1m[-1][1]) - 1) * 100
    mv1h = (float(btc5m[-1][4]) / float(btc5m[-13][4]) - 1) * 100 if btc5m and len(btc5m) >= 13 else 0.0
    against = lambda m, lim: abs(m) >= lim and (m > 0) != (side == "LONG")
    if not (against(mv, BTC_LEAD_PCT) or against(mv1h, BTC_LEAD_1H_PCT)):
        return ""
    mv, span = (mv, "1분봉") if against(mv, BTC_LEAD_PCT) else (mv1h, "1시간")
    alt = alt1m() if callable(alt1m) else alt1m
    b, a = ({int(r[0]): float(r[4]) for r in rows[-61:]} for rows in (btc1m, alt or []))
    ts = sorted(set(a) & set(b))
    ra = [a[y] / a[x] - 1 for x, y in zip(ts, ts[1:])]
    rb = [b[y] / b[x] - 1 for x, y in zip(ts, ts[1:])]
    try:
        corr = statistics.correlation(ra, rb) if len(ra) >= 20 else 1.0
    except statistics.StatisticsError:  # a flat series: no evidence it ignores BTC
        corr = 1.0
    if corr < BTC_CORR_MIN:
        return ""
    return f"BTC {span} {mv:+.1f}%: 반대 방향 진입 안 함 (BTC 연동 {corr:.2f})"


SPIKE_1M_PCT = 6.0  # owner 2026-11-28: no live entry on a coin with any 1m candle ranging this much in the last 24h
_SPIKE = {}  # (symbol, candle open ms, minutes) -> largest 1m range % inside that closed candle


def spike_1m(symbol, k, now_ms=None):
    """Largest 1m candle range, (high - low) / open %, in the last 24h. A 1m candle can't range more over its own
    open than the candle around it does over that candle's low, so 1m candles are fetched (once, cached) only inside
    closed 1h candles (older) or 5m candles (since the last 1h close) reaching SPIKE_1M_PCT; k["1m"] covers the rest."""
    now_ms = now_ms or time.time() * 1000
    for key in [x for x in _SPIKE if x[1] < now_ms - 90_000_000]:
        del _SPIKE[key]
    pct = lambda r: (float(r[2]) - float(r[3])) / float(r[1]) * 100
    best = max((pct(r) for r in k["1m"]), default=0.0)
    hour_end = k["1h"][-1][6] if k["1h"] else 0
    wide = [(r, 60) for r in k["1h"] if r[0] >= now_ms - 86_400_000] + [(r, 5) for r in k["5m"] if r[0] > hour_end]
    for r, n in wide:
        if (float(r[2]) - float(r[3])) / float(r[3]) * 100 < SPIKE_1M_PCT:
            continue
        key = (symbol, r[0], n)
        if key not in _SPIKE:
            try:
                rows = api("GET", "/fapi/v1/klines", {"symbol": symbol, "interval": "1m", "startTime": r[0], "limit": n})
                _SPIKE[key] = max((pct(x) for x in rows), default=0.0)
            except Exception:  # unknown: count the candle's own range (skip the coin), retry on the next scan
                best = max(best, (float(r[2]) - float(r[3])) / float(r[3]) * 100)
                continue
        best = max(best, _SPIKE[key])
    return best


def st_exit_due(rows, o, now_ms):
    """A live engine position: its Supertrend turned against it on a candle that closed after the entry."""
    x = o["st_exit"]
    tf_ms = TF_MS[x["tf"]]
    cands = stx.clean(rows, tf_ms, now_ms)
    st = stx.series(cands, x["period"], x["mult"])
    return bool(cands) and cands[-1][0] + tf_ms > o["opened"] + 60_000 and supertrend_engine.exit_now(cands, st, o["side"])


def slow_profit_due(o, gain_pct, now_ms):
    """Owner's rule: a trade in profit (at least slow_profit_pct price %) that is still open after slow_profit_min
    minutes is closed. Set per strategy in engine_config/<name>.json (None = off)."""
    name = o.get("engine") or {"pullback": "pullback", "구름 4h": "cloud"}.get(o.get("strategy")) or (
        "short_engine" if str(o.get("strategy", "")).startswith("숏 ") else None)  # trades opened before the tag
    if name not in engines.MODES:
        return False
    cfg = engines.config(name)
    return bool(cfg.get("slow_profit_min")) and now_ms - (o["opened"] + 60_000) >= cfg["slow_profit_min"] * 60_000         and gain_pct >= cfg["slow_profit_pct"]


def market_context(k, btc_move1h, sig):
    """The situation at an engine signal, kept with the trade so later research can ask which conditions paid
    (owner's request: keep learning better conditions). Moves are raw %, not signed by side."""
    h1, m5 = k.get("1h") or [], k.get("5m") or []
    px_ = float(k["1m"][-1][4])
    day = h1[-24:]
    lo, hi = (min(float(r[3]) for r in day), max(float(r[2]) for r in day)) if day else (None, None)
    return {"btc_move1h": None if btc_move1h is None else round(btc_move1h, 3),
            "move24h": round((px_ / float(h1[-24][4]) - 1) * 100, 3) if len(h1) >= 24 else None,
            "move1h": round((px_ / float(m5[-12][4]) - 1) * 100, 3) if len(m5) >= 12 else None,
            "range_pos": round((px_ - lo) / (hi - lo), 3) if day and hi > lo else None,
            "atr_pct": round(sig["atr"] / sig["close"] * 100, 4), "hour_kst": time.gmtime(time.time() + 9 * 3600).tm_hour}


def context_ok(cfg, side, btc_move1h, move24h):
    """Optional market-context filters of an engine (signed the trade's way, %): btc_move1h_min = BTC's last hour at
    least this much, move24h_max = the coin's last 24h at most this much (research_st3m.py)."""
    s = 1 if side == "LONG" else -1
    if cfg.get("btc_move1h_min") is not None and (btc_move1h is None or s * btc_move1h <= cfg["btc_move1h_min"]):
        return False
    if cfg.get("move24h_max") is not None and (move24h is None or s * move24h > cfg["move24h_max"]):
        return False
    return True


def trail_hit(o, mark):
    """ATR trailing stop kept by the bot (the exchange stop stays at the first stop): moves the best price, True once
    the mark price is trail away from it."""
    s = 1 if o["side"] == "LONG" else -1
    o["best"] = max(o["best"], mark) if s > 0 else min(o["best"], mark)
    return s * (mark - (o["best"] - s * o["trail"])) <= 0


def trend_turned(rows15, o):
    """Owner's request (2026-11-28): stop holding once the trend turns. research_hold.py: for the short engine a 15m
    close back through EMA20 against the trade -> exit kept the 30-day total (+13.6% vs +12.5%), PF 1.30 -> 1.45 and
    max drawdown 23.5% -> 13.9%; on the pullback breakout it (and every sideways exit) lost in both periods, so only
    trades entered with trend_exit use it. Only 15m candles that closed after the entry count."""
    return int(rows15[-1][6]) > o["opened"] + 60_000 and strategy.fading(rows15, o["side"])


def account():
    """(available USDT, {symbol: position amount}) for open positions."""
    if DRY_RUN and not KEY:
        return Decimal("1000"), {}
    usdt = next(b for b in api("GET", "/fapi/v2/balance", signed=True) if b["asset"] == "USDT")
    positions = {r["symbol"]: Decimal(r["positionAmt"]) for r in api("GET", "/fapi/v2/positionRisk", signed=True)
                 if Decimal(r["positionAmt"]) != 0}
    return Decimal(usdt["availableBalance"]), positions


def wallet_text():
    """USDT futures wallet balance for alerts; never raises so an alert cannot block cleanup."""
    try:
        usdt = next(b for b in api("GET", "/fapi/v2/balance", signed=True) if b["asset"] == "USDT")
        return f"잔고 {Decimal(usdt['balance']):.2f} USDT (사용 가능 {Decimal(usdt['availableBalance']):.2f})"
    except Exception as e:
        log.warning("balance for alert: %s", e)
        return "잔고 확인 실패"


def cancel_exit_orders(symbol):
    try:
        write("DELETE", "/fapi/v1/algoOpenOrders", {"symbol": symbol})
    except RuntimeError as e:
        log.warning("cancel algo orders on %s: %s", symbol, e)


# ---------- trading ----------
_max_lev = {}


def max_leverage(symbol):
    """Binance's top leverage for this coin at small size (some alts stop below 15x); cached per run."""
    if symbol not in _max_lev:
        b = api("GET", "/fapi/v1/leverageBracket", {"symbol": symbol}, signed=True)
        _max_lev[symbol] = int((b[0] if isinstance(b, list) else b)["brackets"][0]["initialLeverage"])
    return _max_lev[symbol]


def safety_stop_pct(leverage):
    """Last-resort stop: as wide as possible but always before liquidation (~100/leverage % minus maintenance
    margin), so 60% of that distance: 15x -> 4%, 30x -> 2%. The trend-break exit is meant to close trades first."""
    return min(Decimal("6"), (Decimal(SAFETY_STOP_SHARE) * 100 / leverage).quantize(Decimal("0.01")))


def stop_for(structure_pct, leverage):
    """Price % stop from the chart: just beyond the pullback low the entry relied on (strategy.trigger), but never
    past the safety stop (60% of the way to liquidation: 15x -> 4%, 30x -> 2%)."""
    return min(Decimal(str(structure_pct)), safety_stop_pct(leverage))


def wallet_usdt():
    """USDT futures wallet balance (a fixed 1000 in key-less dry runs)."""
    if not KEY:
        return Decimal(1000)
    return Decimal(next(b for b in api("GET", "/fapi/v2/balance", signed=True) if b["asset"] == "USDT")["balance"])


def max_positions(wallet):
    """1 position while the wallet is small (all-in on one trade), MAX_POSITIONS once it reaches TWO_POSITIONS_FROM."""
    return MAX_POSITIONS if wallet >= TWO_POSITIONS_FROM else 1


def leverage_for(balance, symbol=""):
    """15x (BTC / ETH 30x) at any balance: owner's choice 2026-11-28, no drop to LEVERAGE above BOOST_BELOW."""
    return MAJOR_BOOST_LEVERAGE if symbol in MAJORS else BOOST_LEVERAGE


def exit_prices(side, entry, tick, take_profit_pct, stop_pct=None):
    """Stop-loss and take-profit trigger prices, as % price moves from entry (take-profit None: no take-profit)."""
    e = Decimal(str(entry))
    sl = Decimal(str(stop_pct if stop_pct is not None else STOP_LOSS_PCT)) / 100
    tp = None if take_profit_pct is None else Decimal(str(take_profit_pct)) / 100
    s = 1 if side == "LONG" else -1
    return floor_step(e * (1 - s * sl), tick), None if tp is None else floor_step(e * (1 + s * tp), tick)


def uncertain(e):
    """True when an order call failed without telling whether the order exists (timeout, network, 5xx)."""
    if isinstance(e, RuntimeError):
        code = str(e).split("-> ", 1)[-1][:3]
        return code.isdigit() and int(code) >= 500
    return isinstance(e, OSError)  # URLError, socket timeout, connection reset


def order_by_client_id(symbol, cid):
    """The order with this client id, or None when Binance has no such order."""
    try:
        return api("GET", "/fapi/v1/order", {"symbol": symbol, "origClientOrderId": cid}, signed=True)
    except RuntimeError as e:
        if "-2013" in str(e):  # order does not exist
            return None
        raise


def stop_confirmed(symbol):
    """True when Binance lists a stop for the symbol, False when it does not, None when the check itself failed."""
    if DRY_RUN:
        return True
    try:
        orders = api("GET", "/fapi/v1/openAlgoOrders", {"symbol": symbol}, signed=True)
    except Exception as e:
        log.warning("%s stop check failed: %s", symbol, e)
        return None
    return any((o.get("orderType") or o.get("type")) == "STOP_MARKET" for o in orders)


HEARTBEAT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "heartbeat.txt")  # ops/watchdog.py
STALE_DATA_MS = 15 * 60_000  # BTC's last closed 5m candle older than this: market data is late, no entries
GUARD_SECONDS, ORPHAN_SECONDS = 300, 900


PROTECTIVE = ("STOP_MARKET", "STOP", "TRAILING_STOP_MARKET")  # any of these on the exchange protects a position
_GUARD_NOTED = {}


def guard_exits(symbol, o, amt, mark, tick):
    """Phase 5 (owner's feature 4), every GUARD_SECONDS while the bot holds a position: the exchange must still hold a
    protective order (a stop, or a trailing stop the owner set in the app). The bot's own ATR trailing lives in the
    bot (trail_hit) and the exchange stop stays at the first stop as the backstop when the bot or the server is down.
    None left (cancelled by hand, by the exchange, or lost) -> the recorded stop is placed again, or the position is
    closed when the price is already past it or the stop cannot be placed. Duplicate exit orders are only reported:
    they may be the owner's. -> Telegram text or ''."""
    if DRY_RUN:
        return ""
    orders = api("GET", "/fapi/v1/openAlgoOrders", {"symbol": symbol}, signed=True)
    kind = lambda x: x.get("orderType") or x.get("type")
    dup = sorted(t for t in {kind(x) for x in orders} if sum(kind(x) == t for x in orders) > 1)
    note = ""
    if dup and _GUARD_NOTED.get(symbol) != dup:
        _GUARD_NOTED[symbol] = dup
        note = f"ℹ️ {symbol}: 같은 종류 청산 주문이 여러 개 있어요 ({', '.join(EXIT_NAMES.get(t, t) for t in dup)}). 그대로 뒀어요."
    if any(kind(x) in PROTECTIVE for x in orders):
        return note
    s = 1 if amt > 0 else -1
    stop = float(o.get("stop") or 0)
    if not stop or s * (float(mark) - stop) <= 0:
        close_market(symbol, amt, "거래소 손절 주문이 사라졌고 가격이 이미 손절가를 지남")
        return ""
    write("POST", "/fapi/v1/algoOrder", {"algoType": "CONDITIONAL", "symbol": symbol, "side": "SELL" if s > 0 else "BUY",
                                         "type": "STOP_MARKET", "triggerPrice": floor_step(stop, tick),
                                         "closePosition": "true", "workingType": "MARK_PRICE"})
    if stop_confirmed(symbol) is False:
        close_market(symbol, amt, "거래소 손절 주문을 다시 걸 수 없음 (손절 없이 보유하지 않음)")
        return ""
    return f"🛡 {symbol}: 거래소에 손절 주문이 하나도 없어서 처음 손절가 {px(stop)}에 다시 걸었어요"


def clean_orphans(positions):
    """Stop / take-profit orders left on coins with no position at all (a later position would be closed by them):
    cancelled after the position is checked again. -> cancelled symbols."""
    if DRY_RUN:
        return []
    done = []
    for sym in sorted({x["symbol"] for x in api("GET", "/fapi/v1/openAlgoOrders", signed=True)} - set(positions)):
        if position_info(sym)[0] == 0:
            cancel_exit_orders(sym)
            done.append(sym)
    return done


def stale_data(rows5, now_ms):
    """True when the last closed 5m candle is older than STALE_DATA_MS (exchange data feed late / broken)."""
    return not rows5 or now_ms - int(rows5[-1][6]) > STALE_DATA_MS


def policy():
    try:
        return json.load(open(POLICY_FILE, encoding="utf-8"))
    except (OSError, ValueError):
        return None


def policy_violation(p):
    """'' when every money setting is within the locked policy p, else why not (p None: file missing / broken)."""
    if p is None:
        return "보호 정책 파일 없음" if KEY else ""
    checks = [("레버리지", max(LEVERAGE, BOOST_LEVERAGE), p.get("max_leverage")),
              ("BTC·ETH 레버리지", MAJOR_BOOST_LEVERAGE, p.get("max_major_leverage")),
              ("포지션 수", MAX_POSITIONS, p.get("max_positions")), ("증거금 비율", FUND_PCT, p.get("max_fund_pct")),
              ("일일 손실 한도", DAILY_LOSS_PCT, p.get("max_daily_loss_pct"))]
    bad = [f"{n} {v} > {lim}" for n, v, lim in checks if lim is None or float(v) > float(lim)]
    return "보호 정책 위반: " + ", ".join(bad) if bad else ""


def open_position(symbol, side, price, qty, rule, take_profit_pct, leverage, stop_pct=None, label=""):
    step, tick, min_notional = rule
    p = policy()
    cap = p and p.get("max_major_leverage" if symbol in MAJORS else "max_leverage")
    if KEY and (cap is None or leverage > cap):  # last guard at the order itself
        log.error("%s order refused: leverage %s over the locked policy %s", symbol, leverage, cap)
        return False
    if Decimal(qty) * Decimal(str(price)) < min_notional:
        log.error("%s order too small: %s (min notional %s USDT)", symbol, qty, min_notional)
        return False
    cancel_exit_orders(symbol)  # a stale closePosition order from an earlier trade would close the new one
    try:  # isolated margin: with two positions, one going wrong cannot eat the other's margin
        write("POST", "/fapi/v1/marginType", {"symbol": symbol, "marginType": "ISOLATED"})
    except RuntimeError as e:
        if "-4046" not in str(e):  # -4046: already isolated
            log.warning("%s isolated margin not set: %s", symbol, e)
    write("POST", "/fapi/v1/leverage", {"symbol": symbol, "leverage": leverage})
    entry_side, exit_side = ("BUY", "SELL") if side == "LONG" else ("SELL", "BUY")
    cid = f"bot{int(time.time() * 1000)}"  # lets an unclear result be looked up instead of ordering again
    try:
        res = write("POST", "/fapi/v1/order", {"symbol": symbol, "side": entry_side, "type": "MARKET",
                                               "quantity": qty, "newOrderRespType": "RESULT", "newClientOrderId": cid})
    except Exception as e:
        if not uncertain(e):
            raise  # rejected: no order exists
        log.warning("%s entry result unclear (%s): looking the order up", symbol, e)
        res = order_by_client_id(symbol, cid)
        if not res or res.get("status") != "FILLED":
            raise RuntimeError(f"{symbol} entry unclear, order {res and res.get('status')}: not retried") from e
    log.info("order %s %s %s: status %s, filled %s @ %s", cid, entry_side, symbol, res.get("status"),
             res.get("executedQty"), res.get("avgPrice"))
    entry = Decimal(res.get("avgPrice") or "0") or Decimal(str(price))
    stop, take = exit_prices(side, entry, tick, take_profit_pct, stop_pct)
    log.info("opened %s %s %s @ %s x%s, stop %s, take %s (price -%s%% / +%s%%)",
             side, qty, symbol, entry, leverage, stop, take, stop_pct or STOP_LOSS_PCT, take_profit_pct)
    try:
        place_exits(symbol, side, stop, take)
        if stop_confirmed(symbol) is False:  # placed but not listed: treat as no stop
            raise RuntimeError(f"{symbol} stop order not found on the exchange")
    except Exception:
        # never hold a position without a stop: close it right away
        log.exception("stop orders failed, closing position")
        write("POST", "/fapi/v1/order", {"symbol": symbol, "side": exit_side, "type": "MARKET",
                                         "quantity": qty, "reduceOnly": "true"})
        raise
    notify(f"🟢 진입 {side} {symbol}{f' [{label}]' if label else ''}, 레버리지 {leverage}배\n"
           f"가격 {entry}, 수량 {qty}\n손절 {stop} / 익절 {take if take is not None else '없음 (전략 청산)'}")
    return True


def place_exits(symbol, side, stop, take):
    """The exchange stop and take-profit for the whole position (closePosition, mark price)."""
    # Since 2025-12-09 stop/take-profit orders must use the Algo Order API (old endpoint returns -4120).
    for order_type, trigger in (("STOP_MARKET", stop), ("TAKE_PROFIT_MARKET", take)):
        if trigger is None:  # no take-profit: the strategy exits by itself
            continue
        write("POST", "/fapi/v1/algoOrder", {"algoType": "CONDITIONAL", "symbol": symbol,
                                             "side": "SELL" if side == "LONG" else "BUY", "type": order_type,
                                             "triggerPrice": trigger, "closePosition": "true",
                                             "workingType": "MARK_PRICE"})


ADOPT_STOP_ATR, ADOPT_SWING_BARS = 1.5, 8


def adopt_plan(side, price, rows15, liq=None):
    """Exits for a manual position handed to the bot (owner's request 2026-11-28), set from the current price the way
    the short engine sets its own (research_short_stops.py: stop >= 1.5 x 15m ATR, take-profit 2 x the stop):
    stop just beyond the last 2 hours' swing, at least 1.5 x 15m ATR and 0.3%, never past 60% of the way to
    liquidation. Returns (stop %, take-profit %) from price."""
    _, h, l, c, _ = strategy.ohlcv(rows15)
    s = 1 if side == "LONG" else -1
    swing = min(l[-ADOPT_SWING_BARS:]) if s > 0 else max(h[-ADOPT_SWING_BARS:])
    a = atr(h, l, c)
    stop = max(s * (price - swing) / price * 100 + 0.1 * a / price * 100, ADOPT_STOP_ATR * a / price * 100, 0.3)
    if liq:
        stop = min(stop, float(SAFETY_STOP_SHARE) * abs(price - liq) / price * 100)
    stop = round(stop, 3)
    return stop, round(short_engine.TP_R * stop, 3)


ADOPT_CMDS = ("/adopt", "넘겨", "넘기기", "인계")          # manual -> bot
RELEASE_CMDS = ("/manual", "수동", "수동으로", "돌려줘")    # bot -> manual


def position_request(text, cmds, held, kind):
    """Telegram '<command> [coin]' ('넘겨 btc', '/manual $SOL', '수동') -> (symbol or None, reply). held: the open
    positions the command can apply to; kind: '수동' or '봇' for the replies. No coin: the only one there is."""
    words = text.split()
    if not words or words[0].lower() not in cmds:
        return None, ""
    if not held:
        return None, f"넘길 {kind} 포지션이 없어요."
    if len(words) == 1:
        if len(held) == 1:
            return held[0], ""
        return None, f"{kind} 포지션이 여러 개예요. 코인을 같이 보내 주세요 (예: {words[0]} " \
                     f"{held[0].replace('USDT', '')}): " + ", ".join(held)
    sym = words[1].upper().lstrip("$#")
    sym = sym if sym.endswith("USDT") else sym + "USDT"
    if sym not in held:
        return None, f"{sym} {kind} 포지션이 없어요. 지금 {kind} 포지션: {', '.join(held)}"
    return sym, ""


MODE_KO = {"live": "실거래", "paper": "모의매매", "off": "꺼짐"}


def engine_command(text, now_ms=None):
    """Telegram '엔진': every strategy's switch and the new engines' paper results. '엔진 supertrend off|paper' switches
    one; 'live' needs '확인' after it (real orders only on the owner's explicit word)."""
    w = text.split()
    if len(w) >= 3:
        name, new = w[1].lower(), w[2].lower()
        if name not in engines.MODES:
            return f"없는 엔진이에요: {name} (있는 것: {', '.join(engines.MODES)})"
        if new == "live" and name in engines.NEW and (len(w) < 4 or w[3] != "확인"):
            return f"실거래로 바꾸려면 '엔진 {name} live 확인' 이라고 보내 주세요. 실제 주문이 나가요."
        try:
            engines.set_mode(name, new)
        except ValueError as e:
            return str(e)
        return f"✅ {name}: {MODE_KO.get(new, new)}"
    lines = ["⚙️ 전략 스위치 (바꾸기: 엔진 이름 live/paper/off)"]
    for name, label in list({**engines.EXISTING, **engines.NEW}.items()):
        lines.append(f"  {name} ({label}): {MODE_KO[engines.mode(name)]}")
    here = os.path.dirname(os.path.abspath(__file__))
    for name, label in list(engines.NEW.items()):
        lines.append(paper.PaperBook(os.path.join(here, f"paper_{name}.json")).report(f"📒 {label} 모의 성적", now_ms))
    return "\n".join(lines)


ANALYZE_CMDS = ("/analyze", "분석")
HELP_CMDS = ("/help", "/start", "도움", "도움말", "명령어")
HELP_TEXT = """📖 명령어 (한글이나 / 영어 둘 다 돼요)

📊 보기
• 상황 (/status) - 지금 포지션, 걸린 손절·익절, 포지션별 차트
• 오늘 (/today) - 오늘(한국 날짜) 손익, 수동 거래 포함
• 코인 (/watch) - 들어가기 직전인 코인들
• 다음 (/next) - 지금 포지션이 끝나면 바로 들어갈 코인
• 분석 SOL (/analyze sol) - 코인 하나 지표 요약 + 추세 점수 + 판단 + 차트
• 학습 (/learn) - 모의로 배우는 전략들 성적
• 엔진 (/engines) - 전략별 켜짐/모의/꺼짐 + 모의 성적
• 리포트 (/ai) - AI 일일 분석 최신본
• 자동조정 (/auto) - AI가 바꾼 설정 보기, '자동조정 off|on', '자동조정 되돌려 전략'
• 승인 b1 / 거절 b1 - AI가 만든 전략 후보를 모의매매로 추가하거나 버리기

⚙️ 바꾸기
• 엔진 combo_a paper|off - 전략 모드 바꾸기
• 엔진 combo_a live 확인 - 실거래로 켜기 (실제 주문 나감)
• 계속 (/continue) - 손절 횟수로 쉬기를 오늘 자정까지 끄기 (지금은 규칙 자체가 꺼져 있음)
• 제한 (/limit) - '계속'을 취소하고 다시 쉬기
• 정지 (/halt) - 신규 진입 멈추기 (지금 포지션은 그대로 관리)
• 재개 (/resume) - '정지' 풀기

🤝 포지션 넘기기
• 넘겨 BTC (/adopt btc) - 내가 잡은 포지션을 봇이 관리 (손절·익절 새로 걸어요)
• 수동 BTC (/manual btc) - 봇 포지션을 내가 직접 관리
  (포지션이 하나면 코인 이름은 빼도 돼요)

🚪 탈출 (/exit) - 봇 포지션을 지금 시장가로 청산 (손절 횟수에 안 들어가요)

❓ 도움 (/help) - 이 목록"""
LEAN_AT = 3  # |points| at which '분석' calls a side (research_lean.py)


def lean_score(t15, t1h, adx, rsi, btc1h, combo_sides=()):
    """'분석' long/short points (owner 2026-11-29): + long, - short. -> (points, ["reason +2", ...])."""
    parts = [("1시간 추세", 2 * t1h), ("15분 추세", t15), ("ADX 강한 추세", t1h if adx >= 25 else 0),
             ("RSI 과열" if rsi >= 75 else "RSI 과매도", -1 if rsi >= 75 else 1 if rsi <= 25 else 0),
             ("BTC 1시간", 1 if btc1h >= 0.3 else -1 if btc1h <= -0.3 else 0)]
    parts += [("조합 엔진 신호", 2 if s == "LONG" else -2) for s in combo_sides]
    parts = [(w, p) for w, p in parts if p]
    return sum(p for _, p in parts), [f"{w} {p:+d}" for w, p in parts]


def analysis_text(symbol, rows15, rows1h, btc15, price, chg24, pos, scan_why, now_ms):
    """Telegram '분석 SOL' (owner 2026-11-29): where a coin stands by the numbers the bot trades on - no buy/sell call.
    rows15 / rows1h / btc15: closed klines (>= 250 15m rows); pos: its positionRisk row if held; scan_why: its reason
    in the latest trading scan or None."""
    cands = stx.clean(rows15, TF_MS["15m"], now_ms)
    o, h, l, c, v = ([float(x[k]) for x in cands] for k in (1, 2, 3, 4, 5))
    a, r, adx = combo_engine._atr(h, l, c)[-1], combo_engine._rsi(c)[-1], combo_engine._adx(h, l, c)[-1]
    e20, e50 = combo_engine._ema(c, 20)[-1], combo_engine._ema(c, 50)[-1]
    word = {1: "상승", -1: "하락", 0: "애매"}
    t15 = 1 if c[-1] > e50 and e20 > e50 else -1 if c[-1] < e50 and e20 < e50 else 0
    t1h = combo_engine.trend_1h(rows1h, int(cands[-1][0]) + TF_MS["15m"] - 1)
    vol = v[-1] / (sum(v[-21:-1]) / 20)
    lo, hi = min(l[-96:]), max(h[-96:])
    bc = [float(x[4]) for x in btc15]
    rsi_word = " (과열)" if r >= 70 else " (과매도)" if r <= 30 else ""
    lines = [f"🔎 {symbol} 분석 · 현재가 {px(price)}",
             f"24시간 {chg24:+.2f}% · 24h 범위에서 위치 {(price - lo) / max(hi - lo, 1e-12):.0%} (0% 저점, 100% 고점)",
             f"추세: 15분봉 {word[t15]} · 1시간봉 {word[t1h]} (EMA20/50 기준) · ADX {adx:.0f}"
             + (" (추세 강함)" if adx >= 30 else " (추세 약함)" if adx < 20 else ""),
             f"RSI(15분) {r:.0f}{rsi_word} · 변동성 15분 ATR {a / c[-1] * 100:.2f}%",
             f"마지막 15분봉 거래량: 평소의 {vol:.1f}배",
             f"BTC: 1시간 {(bc[-1] / bc[-5] - 1) * 100:+.2f}% · 24시간 {(bc[-1] / bc[-97] - 1) * 100:+.2f}%"]
    sigs = combo_engine.signals(cands, rows1h, stx.clean(btc15, TF_MS["15m"], now_ms))
    lines.append("조합 엔진(모의): " + (", ".join(f"{n} {'롱' if s['side'] == 'LONG' else '숏'} 신호" for n, s in sigs.items())
                                    or "마지막 15분봉 기준 신호 없음"))
    lines.append(f"실거래 검사: {'진입 신호' if scan_why.startswith('ENTRY') else scan_why}" if scan_why
                 else "실거래 검사: 지금 봇이 보는 코인 목록에 없음")
    pts, why = lean_score(t15, t1h, adx, r, (bc[-1] / bc[-5] - 1) * 100, [s["side"] for s in sigs.values()])
    lean = "롱 쪽" if pts >= LEAN_AT else "숏 쪽" if pts <= -LEAN_AT else "중립"
    lines.append(f"📊 추세 점수 {pts:+d} ({lean}): " + (", ".join(why) or "기울어진 게 없음"))
    # the verdict comes only from signals that passed backtests; the points alone lost money (research_lean.py)
    live = scan_why.split(":")[0] if scan_why and scan_why.startswith("ENTRY") else ""
    sides = {s["side"] for s in sigs.values()} | ({"SHORT" if "SHORT" in live else "LONG"} if live else set())
    lines.append("🧭 판단: " + ("관망. 검증된 봇 전략에서 지금 신호가 없어요." if not sides
                               else "관망. 검증된 신호가 롱과 숏으로 엇갈려요." if len(sides) > 1
                               else f"{'롱' if 'LONG' in sides else '숏'}. 검증된 봇 전략에서 신호가 떴어요."))
    if pos and Decimal(pos["positionAmt"]) != 0:
        side = "LONG" if Decimal(pos["positionAmt"]) > 0 else "SHORT"
        entry, lev, liq = float(pos["entryPrice"]), int(pos["leverage"]), float(pos.get("liquidationPrice") or 0)
        move = (price / entry - 1) * 100 * (1 if side == "LONG" else -1)
        stop_pct, tp_pct = adopt_plan(side, price, rows15, liq or None)
        sgn = -1 if side == "LONG" else 1
        lines += [f"📌 보유 중: {'롱' if side == 'LONG' else '숏'} {lev}배 · 진입 {px(entry)} · 가격 {move:+.2f}% "
                  f"(증거금 {move * lev:+.1f}%)",
                  (f"청산가 {px(liq)}까지 {abs(price - liq) / price * 100:.1f}%" if liq else "청산가 정보 없음")
                  + f" · 봇이 넘겨받으면 손절 {px(price * (1 + sgn * stop_pct / 100))} ({stop_pct:.2f}%), "
                    f"익절 {px(price * (1 - sgn * tp_pct / 100))} ({tp_pct:.2f}%)"]
    lines.append("※ 추세 점수는 참고용이에요. 과거 데이터에서 점수대로 매매하면 손해였어요.")
    return "\n".join(lines)


def coin_analysis(text, now_ms):
    """'분석 SOL' -> (reply, (png, caption) or None). Fetches its candles without caching (any coin can be asked)."""
    w = text.split()
    if len(w) < 2:
        return f"코인을 같이 보내 주세요 (예: {w[0]} SOL)", None
    sym = w[1].upper().lstrip("$#")
    sym = sym if sym.endswith("USDT") else sym + "USDT"
    try:
        t24 = api("GET", "/fapi/v1/ticker/24hr", {"symbol": sym})
    except Exception:
        return f"바이낸스 선물에 {sym}이 없어요.", None
    kl = lambda s, tf: api("GET", "/fapi/v1/klines", {"symbol": s, "interval": tf, "limit": 300})[:-1]
    rows15, rows1h = kl(sym, "15m"), kl(sym, "1h")
    if len(rows15) < 250:
        return f"{sym}는 상장한 지 얼마 안 돼서 15분봉이 {len(rows15)}개뿐이에요 (250개 필요).", None
    price = float(t24["lastPrice"])
    pos = next((r for r in api("GET", "/fapi/v2/positionRisk", {"symbol": sym}, signed=True)
                if Decimal(r["positionAmt"]) != 0), None) if KEY else None
    why = next((y for s, y in LAST_SCAN["rows"] if s == sym), None)
    reply = analysis_text(sym, rows15, rows1h, engine_rows("BTCUSDT", "15m"), price, float(t24["priceChangePercent"]),
                          pos, why, now_ms)
    if pos:
        orders = api("GET", "/fapi/v1/openAlgoOrders", {"symbol": sym}, signed=True)
        return reply, position_chart(pos, load_ours().get(sym), orders, now_ms)
    cands = stx.clean(rows15, TF_MS["15m"], now_ms)
    png = chart.render(cands[-80:], [(price, (240, 185, 11), "P")], stx.series(cands, 10, 3.0)[-80:])
    return reply, (png, f"{sym} 15분봉 · P 현재가 · 초록/빨강 선 Supertrend(10,3)")


def adopt(symbol, rules):
    """Take over the owner's open position: the bot's own stop / take-profit replace any the owner set (Binance allows
    one closePosition stop / take-profit per side). Returns the record for ours. If the new orders fail, the owner's
    position is left as it is (not closed) and the error is raised for the alert."""
    r = next(x for x in api("GET", "/fapi/v2/positionRisk", {"symbol": symbol}, signed=True)
             if Decimal(x["positionAmt"]) != 0)
    side = "LONG" if Decimal(r["positionAmt"]) > 0 else "SHORT"
    mark, entry, liq = Decimal(r["markPrice"]), Decimal(r["entryPrice"]), float(r.get("liquidationPrice") or 0)
    rows15 = api("GET", "/fapi/v1/klines", {"symbol": symbol, "interval": "15m", "limit": 100})[:-1]
    stop_pct, tp_pct = adopt_plan(side, float(mark), rows15, liq or None)
    stop, take = exit_prices(side, mark, rules[symbol][1], tp_pct, stop_pct)
    cancel_exit_orders(symbol)
    place_exits(symbol, side, stop, take)
    if stop_confirmed(symbol) is False:
        raise RuntimeError(f"{symbol} stop order not found on the exchange after placing it")
    log.info("adopted %s %s @ %s (mark %s), stop %s, take %s", side, symbol, entry, mark, stop, take)
    return {"opened": int(time.time() * 1000) - 60_000, "lev": int(r["leverage"]), "side": side,
            "strategy": "수동→봇 인계", "hold_min": MAX_HOLD_HOURS * 60, "entry": str(entry), "take": float(take),
            "stop": float(stop), "mark": str(mark), "stop_pct": stop_pct, "tp_pct": tp_pct}


def position_info(symbol):
    r = api("GET", "/fapi/v2/positionRisk", {"symbol": symbol}, signed=True)[0]
    return Decimal(r["positionAmt"]), Decimal(r["entryPrice"]), Decimal(r["markPrice"])


def breakeven_price(side, entry, tick):
    lock = BREAKEVEN_LOCK / 100
    return floor_step(Decimal(str(entry)) * (1 + lock if side == "LONG" else 1 - lock), tick)


def notify(text):
    """Telegram message to the owner's phone. Never raises: a failed alert must not stop trading."""
    if not (TG_TOKEN and TG_CHAT) or silenced(text):
        return
    try:
        urlopen(Request(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                        data=urlencode({"chat_id": TG_CHAT, "text": text}).encode()), timeout=10).close()
    except Exception as e:
        log.warning("telegram alert failed: %s", e)


def mutes():
    try:
        with open(MUTE_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def muted(kind, now=None):
    return (now or time.time()) < mutes().get(kind, 0)


def silenced(text):
    """알림끄기 holds back everything the bot sends on its own, except ⚠️ warnings (real money is at stake)."""
    return not getattr(REPLY, "on", False) and not text.startswith("⚠️") and muted("all")


MUTE_CMDS = {"알림끄기": ("all", True), "/mute": ("all", True), "알림켜기": ("all", False), "/unmute": ("all", False),
             "후보끄기": ("watch", True), "/watchoff": ("watch", True),
             "후보켜기": ("watch", False), "/watchon": ("watch", False)}
FOREVER = 1e12


def mute_until(arg, now):
    """Empty -> until switched on again, 30분 / 3시간 / 2일 (or m / h / d) from now, 23:00 -> next such Korea time.
    None when not understood."""
    if not arg:
        return FOREVER
    for unit, seconds in (("시간", 3600), ("분", 60), ("일", 86400), ("h", 3600), ("m", 60), ("d", 86400)):
        if arg.endswith(unit):
            n = arg[:-len(unit)]
            return now + int(n) * seconds if n.isdecimal() and 0 < int(n) <= 10_000 else None
    try:
        h, m = map(int, arg.split(":"))
    except ValueError:
        return None
    if not (0 <= h < 24 and 0 <= m < 60):
        return None
    at = kst_midnight_after(now) - 86400 + h * 3600 + m * 60
    return at if at > now else at + 86400


def mute_command(text, now):
    """Telegram 알림끄기 / 알림켜기 / 후보끄기 / 후보켜기 [time]. Returns the reply, or None for any other message."""
    words = text.replace("알림 ", "알림", 1).replace("후보 ", "후보", 1).split()
    if not words or words[0].lower() not in MUTE_CMDS:
        return None
    kind, off = MUTE_CMDS[words[0].lower()]
    name = "봇 알림" if kind == "all" else "진입 후보 알림"
    state = mutes()
    if off:
        until = mute_until("".join(words[1:]), now)
        if until is None:
            return "시간을 못 알아들었어요. 예: 알림끄기 30분 / 3시간 / 2일 / 23:00 (비우면 다시 켤 때까지)"
        state[kind] = until
    else:
        state.pop(kind, None)
        if kind == "all":
            state.pop("watch", None)  # 알림켜기 turns everything back on
    with open(MUTE_FILE, "w") as f:
        json.dump(state, f)
    if not off:
        still = " (봇 알림 전체는 아직 꺼져 있어요: 알림켜기)" if now < state.get("all", 0) else ""
        return f"🔔 {name}을 다시 켰어요.{still}"
    when = ("다시 켤 때까지" if until == FOREVER
            else time.strftime("%m-%d %H:%M", time.gmtime(until + 9 * 3600)) + "(한국시간)까지")
    return (f"🔕 {name}을 {when} 꺼요. 다시 켜기: {'알림켜기' if kind == 'all' else '후보켜기'}"
            + ("\n⚠️ 경고는 계속 보내요. 매매는 그대로 하고, 명령에는 답해요." if kind == "all" else ""))


def notify_photo(png, caption):
    """Telegram photo to the owner (multipart upload). Never raises."""
    if not (TG_TOKEN and TG_CHAT) or silenced(caption):
        return
    b = f"coinbot{int(time.time() * 1000)}"
    part = lambda name, value: f"--{b}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode()
    body = (part("chat_id", TG_CHAT) + part("caption", caption[:1000])
            + f"--{b}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"chart.png\"\r\n"
              f"Content-Type: image/png\r\n\r\n".encode() + png + f"\r\n--{b}--\r\n".encode())
    try:
        urlopen(Request(f"https://api.telegram.org/bot{TG_TOKEN}/sendPhoto", data=body,
                        headers={"Content-Type": f"multipart/form-data; boundary={b}"}), timeout=20).close()
    except Exception as e:
        log.warning("telegram photo failed: %s", e)


def position_chart(r, o, orders, now_ms):
    """(PNG, caption) for /status: the last 80 five-minute candles with Supertrend(10,3), the entry, the exchange's
    stop / take-profit, the mark price and (bot trades) the entry time. r: a positionRisk row; o: ours record or None."""
    sym, amt = r["symbol"], Decimal(r["positionAmt"])
    entry, mark, lev = float(r["entryPrice"]), float(r["markPrice"]), int(r["leverage"])
    cands = stx.clean(engine_rows(sym, "5m"), TF_MS["5m"], now_ms)
    st = stx.series(cands, 10, 3.0)
    trig = {(x.get("orderType") or x.get("type")): float(x.get("triggerPrice") or 0) for x in orders}
    levels = [(trig.get("STOP_MARKET"), chart.DOWN, "S"), (trig.get("TAKE_PROFIT_MARKET"), chart.UP, "T"),
              (entry, (230, 230, 230), "E"), (mark, (240, 185, 11), "P")]
    png = chart.render(cands[-80:], levels, st[-80:], entry_t=o["opened"] + 60_000 if o else None)
    move = (mark / entry - 1) * 100 * (1 if amt > 0 else -1)
    cap = (f"{'🟢' if move >= 0 else '🔴'} {'롱' if amt > 0 else '숏'} {sym} · {lev}배 · 가격 {move:+.2f}% "
           f"(증거금 {move * lev:+.1f}%)\n5분봉 · E 진입 S 손절 T 익절 P 현재가 · 초록/빨강 선 Supertrend(10,3)"
           + (" · 점선 = 진입 시각" if o else ""))
    return png, cap


def tg(method, params, timeout=15):
    with urlopen(Request(f"https://api.telegram.org/bot{TG_TOKEN}/{method}",
                         data=urlencode(params).encode()), timeout=timeout) as r:
        return json.load(r)["result"]


def summarize_income(rows):
    """Binance income rows -> (realized PnL, fees, funding, {symbol: realized PnL})."""
    tot, by = {}, {}
    for r in rows:
        v = Decimal(r["income"])
        tot[r["incomeType"]] = tot.get(r["incomeType"], Decimal(0)) + v
        if r["incomeType"] == "REALIZED_PNL":
            by[r["symbol"]] = by.get(r["symbol"], Decimal(0)) + v
    return tot.get("REALIZED_PNL", Decimal(0)), tot.get("COMMISSION", Decimal(0)), tot.get("FUNDING_FEE", Decimal(0)), by


def today_report():
    """Today's (KST) account-wide results, manual trades included, for the /today command."""
    now = time.time()
    since = int((now + 9 * 3600) // 86400 * 86400 - 9 * 3600)
    rows = api("GET", "/fapi/v1/income", {"startTime": since * 1000, "limit": 1000}, signed=True)
    pnl, fee, funding, by = summarize_income(rows)
    lines = [f"📊 오늘 거래 ({time.strftime('%m-%d', time.gmtime(now + 9 * 3600))} 0시부터, 수동 매매 포함)",
             f"실현 손익 {pnl:+.2f} / 수수료 {fee:+.2f} / 펀딩비 {funding:+.2f}",
             f"순손익 {pnl + fee + funding:+.2f} USDT"]
    if by:
        lines.append(f"코인별 (이익 {sum(v > 0 for v in by.values())}개 / 손실 {sum(v < 0 for v in by.values())}개):")
        lines += [f"  {'💰' if v > 0 else '🔴'} {s} {v:+.2f}" for s, v in sorted(by.items(), key=lambda x: x[1])]
    else:
        lines.append("오늘 청산된 거래 없음")
    _, positions = account()
    lines.append("보유 포지션: " + (", ".join(f"{s} {a}" for s, a in positions.items()) or "없음"))
    lines.append(wallet_text())
    return "\n".join(lines)


AI_OUTBOX = os.environ.get("AI_OUTBOX", "/srv/coinai/outbox")  # the AI system's reports (it has no Telegram token)
OUTBOX_SENT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outbox_sent.json")


def send_ai_reports():
    """Telegram the AI system's new report-*.txt files once each (AUTONOMY_PLAN.md phase 2)."""
    if not os.path.isdir(AI_OUTBOX):
        return
    try:
        sent = set(json.load(open(OUTBOX_SENT)))
    except (OSError, ValueError):
        sent = set()
    for name in sorted(os.listdir(AI_OUTBOX)):
        if name.startswith("report-") and name.endswith(".txt") and name not in sent:
            notify(open(os.path.join(AI_OUTBOX, name), encoding="utf-8").read()[:3900])
            sent.add(name)
            json.dump(sorted(sent)[-200:], open(OUTBOX_SENT, "w"))


def latest_ai_report():
    names = sorted(n for n in os.listdir(AI_OUTBOX) if n.startswith("report-")) if os.path.isdir(AI_OUTBOX) else []
    return open(os.path.join(AI_OUTBOX, names[-1]), encoding="utf-8").read()[:3900] if names else "AI 보고서가 아직 없어요."


def btc_signal_loop():
    """Own thread: BTC trend-start alerts (btc_signal.py), 3 minutes after each 1h close. Telegram only."""
    while True:
        time.sleep(300 - time.time() % 300 + 180)  # every 5 minutes: AI reports; BTC signals once an hour
        try:
            send_ai_reports()
            ai_apply.process(notify)  # the AI's bounded setting changes (phase 3)
            ai_approve.pending(notify)  # new AI strategy candidates for the owner (phase 4)
        except Exception:
            log.exception("ai reports")
        if time.gmtime().tm_min >= 5:
            continue
        try:
            text = btc_signal.check()
            if text:
                log.info("btc signal: %s", text.splitlines()[0])
                notify(text)
        except Exception:
            log.exception("btc signal")


def learn_loop(learner, rules):
    """Own thread: settles paper trades and paper-trades the wide coin list (~170 coins) every 5m, 20s after the
    trading scan, so the trading loop never waits on it. These coins are never entered."""
    while True:
        time.sleep(300 - time.time() % 300 + 23)  # every 5m candle, after the trading scan
        try:
            learner.update(klines5)
            for lm in LEARNER_MOM + LEARNER_SHORT:  # momentum / short learning records settle on the same rhythm
                lm.update(klines5)
            trade = set(TRADE_LIST)
            wide = candidates(rules, LEARN_TOP, LEARN_MIN_VOLUME)
            pause = 200 / max(len(wide), 1)  # spread the scan over ~200s: ~8 request weight per coin
            for symbol in wide:
                if symbol in trade:
                    continue  # the trading loop already records these
                time.sleep(pause)  # Binance allows 2400 weight/min per IP; this keeps the learner near 1000
                if USED_WEIGHT[0] > LEARN_WEIGHT_CAP:  # the ~150-coin trading scan is busy this minute
                    time.sleep(61 - time.time() % 60)
                try:  # one odd coin (too new, delisting) must not stop the rest
                    k = klines(symbol, cache=False)
                    if VOLUME_24H.get(symbol, 0) < MIN_QUOTE_VOLUME and volume_spike(k):
                        if HOT.get(symbol, 0) < time.time():
                            log.info("%s thin coin volume spike: on the trading list for %s min", symbol, HOT_MINUTES)
                        HOT[symbol] = time.time() + HOT_MINUTES * 60
                    k["alt"] = symbol not in MAJORS  # same rule as trading
                    feats = {}
                    side, _ = signal(k, feats)
                except Exception:
                    continue
                if feats:
                    feats["vol24m"] = round(VOLUME_24H.get(symbol, 0) / 1e6)
                    learner.add(symbol, feats, k["5m"][-1][4], int(time.time() * 1000), bool(side))
            learner.save()
        except Exception as e:
            log.warning("learning thread: %s", e)


def klines5(symbol, start_ms):
    return api("GET", "/fapi/v1/klines", {"symbol": symbol, "interval": "5m", "startTime": start_ms, "limit": 300})


def telegram_listener(learner):
    """Answers /today (오늘) and /learn (학습) from the owner's chat. Long-polls Telegram in its own thread."""
    offset = None
    REPLY.on = True
    try:
        tg("setMyCommands", {"commands": json.dumps([{"command": "today", "description": "오늘 손익과 잔고"},
                                                     {"command": "learn", "description": "가상 매매 학습 결과"},
                                                     {"command": "status", "description": "지금 포지션 상황"},
                                                     {"command": "watch", "description": "지금 보고 있는 코인"},
                                                     {"command": "mute", "description": "봇 알림 끄기 (예: /mute 3h, 2d)"},
                                                     {"command": "unmute", "description": "알림 모두 다시 켜기"},
                                                     {"command": "watchoff", "description": "진입 후보 알림 끄기"},
                                                     {"command": "watchon", "description": "진입 후보 알림 켜기"},
                                                     {"command": "next", "description": "지금 포지션 끝나면 다음 진입 종목"},
                                                     {"command": "continue", "description": "연속 손절로 멈춘 봇 오늘 자정까지 계속"},
                                                     {"command": "limit", "description": "'계속' 취소, 연속 손절 제한 다시 켜기"},
                                                     {"command": "adopt", "description": "수동 포지션을 봇에게 넘기기 (예: /adopt BTC)"},
                                                     {"command": "manual", "description": "봇 포지션을 수동으로 돌리기 (예: /manual BTC)"},
                                                     {"command": "engines", "description": "전략별 켜기/끄기·모의매매 성적"},
                                                     {"command": "exit", "description": "봇 포지션 즉시 시장가 청산"}])})
        old = tg("getUpdates", {"timeout": 0})
        offset = old[-1]["update_id"] + 1 if old else None  # ignore messages sent while the bot was down
    except Exception as e:
        log.warning("telegram listener setup: %s", e)
    while True:
        try:
            for u in tg("getUpdates", {"timeout": 50, **({"offset": offset} if offset else {})}, timeout=60):
                offset = u["update_id"] + 1
                m = u.get("message") or {}
                text = (m.get("text") or "").strip()
                if str(m.get("chat", {}).get("id")) != TG_CHAT:
                    continue
                try:
                    if text.lower() in HELP_CMDS:
                        notify(HELP_TEXT)
                    elif text in ("/today", "오늘"):
                        notify(today_report())
                    elif text in ("/learn", "학습"):
                        notify(learn_report(list(learner.rows)))
                        if LEARNER_MOM:
                            notify(report_by_strategy(list(LEARNER_MOM[0].rows)))
                        if LEARNER_SHORT:
                            notify(short_engine.report(list(LEARNER_SHORT[0].rows)))
                    elif text in ("/status", "상황"):
                        risk = api("GET", "/fapi/v2/positionRisk", signed=True)
                        orders_fn = lambda s: api("GET", "/fapi/v1/openAlgoOrders", {"symbol": s}, signed=True)
                        ours_now = load_ours()
                        notify(status_report(LAST_SCAN, ours_now, risk, orders_fn, wallet_text()))
                        for r in risk:  # owner's request: a small chart per open position
                            if Decimal(r["positionAmt"]) != 0:
                                try:
                                    notify_photo(*position_chart(r, ours_now.get(r["symbol"]), orders_fn(r["symbol"]),
                                                                 time.time() * 1000))
                                except Exception as e:
                                    log.warning("chart %s: %s", r["symbol"], e)
                    elif (reply := mute_command(text, time.time())) is not None:
                        notify(reply)
                    elif text in ("/watch", "코인"):
                        notify(watch_report(LAST_SCAN))
                    elif text in ("/next", "다음"):
                        notify(next_report(LAST_SCAN, load_ours()))
                    elif text in ("/continue", "계속"):
                        notify(keep_going(time.time()))
                    elif text in ("/limit", "제한"):
                        notify(stop_going(time.time()))
                    elif text in ("/ai", "ai", "AI", "리포트"):
                        notify(latest_ai_report())
                    elif len(text.split()) == 2 and text.split()[0] in ("승인", "거절", "/approve", "/reject"):
                        notify(ai_approve.decide(text.split()[1], text.split()[0] in ("승인", "/approve")))
                    elif (text.split() or [""])[0].lower() in ("/auto", "자동조정"):
                        notify(ai_apply.command(text.split()))
                    elif text in ("/halt", "정지"):
                        open(HALT_FILE, "w").write(str(int(time.time())))
                        notify("⛔ 신규 진입을 멈췄어요. 지금 포지션은 손절·익절대로 관리돼요. 풀려면 '재개'.")
                    elif text in ("/resume", "재개"):
                        if os.path.exists(HALT_FILE):
                            os.remove(HALT_FILE)
                        notify("▶️ 신규 진입을 다시 시작해요.")
                    elif (text.split() or [""])[0].lower() in ("/engines", "엔진"):
                        notify(engine_command(text))
                    elif (text.split() or [""])[0].lower() in ANALYZE_CMDS:
                        reply, pic = coin_analysis(text, time.time() * 1000)
                        notify(reply)
                        if pic:
                            notify_photo(*pic)
                    elif (text.split() or [""])[0].lower() in ADOPT_CMDS + RELEASE_CMDS:
                        ours_now = load_ours()
                        live = [r["symbol"] for r in api("GET", "/fapi/v2/positionRisk", signed=True)
                                if Decimal(r["positionAmt"]) != 0]
                        if text.split()[0].lower() in ADOPT_CMDS:
                            sym, reply = position_request(text, ADOPT_CMDS, [s for s in live if s not in ours_now], "수동")
                            if sym:
                                ADOPT.append(sym)
                                reply = f"🤝 {sym} 넘겨받는 중이에요. 1분 안에 봇이 손절·익절을 새로 걸고 알려 드릴게요."
                        else:
                            sym, reply = position_request(text, RELEASE_CMDS, [s for s in live if s in ours_now], "봇")
                            if sym:
                                RELEASE.append(sym)
                                reply = f"🖐 {sym} 수동으로 돌리는 중이에요. 1분 안에 알려 드릴게요."
                        notify(reply)
                    elif text in ("/exit", "탈출"):
                        ours_now = load_ours()
                        if ours_now:
                            EXIT_NOW.set()
                            notify(f"🚪 {', '.join(ours_now)} 탈출 요청 받음. 10초 안에 시장가로 청산해요.")
                        else:
                            notify("봇이 들고 있는 포지션이 없어요. (수동 포지션은 건드리지 않아요)")
                except Exception as e:
                    notify(f"⚠️ 내역을 가져오지 못했어요: {e}")
        except Exception as e:
            log.warning("telegram listener: %s", e)
            time.sleep(10)


def close_market(symbol, amt, why, tag="bot"):
    """tag "man": the owner's /exit, which never counts toward the loss pause (closed_by_owner)."""
    log.info("%s closing %s: %s", symbol, amt, why)
    notify(f"⚪ {symbol} 청산: {why}")
    write("POST", "/fapi/v1/order", {"symbol": symbol, "side": "SELL" if amt > 0 else "BUY", "type": "MARKET",
                                     "quantity": str(abs(amt)), "reduceOnly": "true",
                                     "newClientOrderId": f"{tag}{int(time.time() * 1000)}"})


def closed_by_owner(symbol, since_ms):
    """True when the order that closed the position was the owner's: placed in the Binance app/web (any id but the
    bot's "bot..." and the exchange stop / take-profit's "aos_...") or the Telegram /exit ("man..."). Owner's rule
    2026-11-29: those closes never count toward the loss pause. Unknown (API error) -> False, counted as before."""
    try:
        rows = [o for o in api("GET", "/fapi/v1/allOrders", {"symbol": symbol, "startTime": since_ms}, signed=True)
                if o.get("status") == "FILLED"]
    except Exception as e:
        log.warning("%s closing order unknown: %s", symbol, e)
        return False
    if not rows:
        return False
    cid = max(rows, key=lambda o: o.get("updateTime") or o.get("time") or 0).get("clientOrderId", "")
    return not cid.startswith(("bot", "aos_"))


def protect(symbol, amt, entry, tick, strong):
    """Stop to break-even; in a strong trend the fixed take-profit becomes a trailing stop."""
    side, exit_side = ("LONG", "SELL") if amt > 0 else ("SHORT", "BUY")
    order = {"algoType": "CONDITIONAL", "symbol": symbol, "side": exit_side, "workingType": "MARK_PRICE"}
    cancel_exit_orders(symbol)
    try:
        stop = breakeven_price(side, entry, tick)
        write("POST", "/fapi/v1/algoOrder", {**order, "type": "STOP_MARKET", "triggerPrice": stop,
                                             "closePosition": "true"})
        if strong:  # trailing orders cannot use closePosition, so they carry the size
            write("POST", "/fapi/v1/algoOrder", {**order, "type": "TRAILING_STOP_MARKET", "quantity": str(abs(amt)),
                                                 "reduceOnly": "true", "callbackRate": str(TRAIL_PCT)})
        else:
            take = exit_prices(side, entry, tick, TAKE_PROFIT_PCT)[1]
            write("POST", "/fapi/v1/algoOrder", {**order, "type": "TAKE_PROFIT_MARKET", "triggerPrice": take,
                                                 "closePosition": "true"})
        log.info("%s stop moved to break-even %s, %s", symbol, stop,
                 f"trailing {TRAIL_PCT}% replaces take-profit" if strong else "take-profit kept")
        notify(f"🛡 {symbol} 손절을 본전 {stop}으로 올림" + (f", 추적 손절 {TRAIL_PCT}%로 전환" if strong else ""))
    except Exception:
        log.exception("%s could not re-place exit orders", symbol)
        close_market(symbol, amt, "no protective orders")  # never hold a position without a stop
        raise


def next_sleep(now, holding):
    """Holding: check every HOLD_POLL_SECONDS. Flat: wake 3s after the next 5m candle closes, when signals change."""
    return HOLD_POLL_SECONDS if holding else 60 - now % 60 + 2


def fetch_news():
    """This week's USD high-impact events (CPI, PPI, FOMC, payrolls, PCE, GDP...) as [(epoch s, title)],
    plus US holiday dates ("YYYY-MM-DD", New York time) when the stock market is shut."""
    with urlopen(Request(NEWS_URL, headers={"User-Agent": "Mozilla/5.0"}), timeout=15) as r:
        data = [e for e in json.load(r) if e.get("country") == "USD"]
    events = [(datetime.fromisoformat(e["date"]).timestamp(), e["title"]) for e in data if e.get("impact") == "High"]
    return events, {e["date"][:10] for e in data if e.get("impact") == "Holiday"}


def et_offset(now):
    """New York UTC offset in hours: -4 in daylight saving (2nd Sunday of March to 1st Sunday of November), else -5."""
    y = time.gmtime(now).tm_year

    def sunday(month, nth):
        first = datetime(y, month, 1, tzinfo=timezone.utc)
        return first + timedelta(days=(6 - first.weekday()) % 7 + 7 * (nth - 1))

    start, end = sunday(3, 2) + timedelta(hours=7), sunday(11, 1) + timedelta(hours=6)  # 2am local
    return -4 if start.timestamp() <= now < end.timestamp() else -5


# owner's choice (2026-11-27): always skip the 15 min before the 09:30 NY open. After it, entries start at 09:35 when
# BTC's first 5 minutes swung no more than OPEN_CALM_X times its normal 5-minute swing (the 2 hours before the open),
# else at 09:40 (OPEN_WAIT_MIN after the open). Not backtested: the owner's rule.
OPEN_CALM_X, OPEN_WAIT_MIN = 2.0, 10


def market_block(now, holidays, open_ratio=None):
    """Name of the US stock market open/close window we skip (crypto often jumps then), else ''.
    open_ratio: BTC's first-5-minute swing vs normal (btc_open_ratio); None = unknown, so 09:35-09:40 stays shut."""
    et = datetime.fromtimestamp(now, timezone(timedelta(hours=et_offset(now))))
    if et.weekday() >= 5 or et.strftime("%Y-%m-%d") in holidays:
        return ""
    m = et.hour * 60 + et.minute
    if 9 * 60 + 15 <= m < 9 * 60 + 35:
        return "US stock market open (09:30 NY)"
    if 9 * 60 + 35 <= m < 9 * 60 + 30 + OPEN_WAIT_MIN and (open_ratio is None or open_ratio > OPEN_CALM_X):
        return "US stock market open (09:30 NY)" + (
            f", BTC first 5 min {open_ratio:.1f}x its normal swing: waiting till 09:40" if open_ratio is not None else "")
    if 15 * 60 + 45 <= m < 16 * 60 + 15:
        return "US stock market close (16:00 NY)"
    return ""


def open_ratio(rows, open_ms):
    """BTC 1m rows -> high-low of the 5 minutes from open_ms over the average 5-minute high-low of the 2 hours
    before it; None without enough candles."""
    span = lambda rs: max(float(r[2]) for r in rs) - min(float(r[3]) for r in rs)
    pre = [r for r in rows if open_ms - 120 * 60_000 <= int(r[0]) < open_ms]
    first = [r for r in rows if open_ms <= int(r[0]) < open_ms + 5 * 60_000]
    if len(first) < 5 or len(pre) < 60:
        return None
    normal = sum(span(pre[i:i + 5]) for i in range(0, len(pre) - 4, 5)) / (len(pre) // 5)
    return span(first) / normal if normal else None


def btc_open_ratio(now, holidays):
    """open_ratio for today's 09:30 NY open, only from 09:35 to the end of the open window on trading days, else
    None (no API call). An API error also gives None (stay shut till 09:40)."""
    et = datetime.fromtimestamp(now, timezone(timedelta(hours=et_offset(now))))
    m = et.hour * 60 + et.minute
    if et.weekday() >= 5 or et.strftime("%Y-%m-%d") in holidays or not 9 * 60 + 35 <= m < 9 * 60 + 30 + OPEN_WAIT_MIN:
        return None
    open_ms = int(et.replace(hour=9, minute=30, second=0, microsecond=0).timestamp() * 1000)
    try:
        return open_ratio(api("GET", "/fapi/v1/klines", {"symbol": "BTCUSDT", "interval": "1m", "limit": 130,
                                                        "startTime": open_ms - 120 * 60_000}), open_ms)
    except Exception as e:
        log.warning("BTC swing after the US open: %s", e)
        return None


def news_block(events, now):
    """Title of an event within NEWS_BEFORE_MIN before / NEWS_AFTER_MIN after now, else ''."""
    for t, title in events:
        if t - NEWS_BEFORE_MIN * 60 <= now <= t + NEWS_AFTER_MIN * 60:
            return title
    return ""


def heartbeat_due(now, last_day):
    """KST date string when the daily 09:00 KST alive alert is due and not yet sent that day, else ''."""
    kst = time.gmtime(now + 9 * 3600)
    day = time.strftime("%Y-%m-%d", kst)
    return day if kst.tm_hour >= HEARTBEAT_HOUR_KST and day != last_day else ""


def watch_report(scan):
    """Telegram /watch, owner's choice: only coins about to be entered in the latest scan - entry signals, longs
    waiting on the last check only (near_entry), shorts whose setup passed every rule but is a few points short."""
    if not scan["rows"]:
        return "아직 검사 기록이 없어요. 1분 뒤에 다시 보내 주세요."
    go, last, short = [], [], []
    for sym, why in scan["rows"]:
        name, side = sym.replace("USDT", ""), "숏" if "SHORT" in why.split(":")[0] else "롱"
        if why.startswith("ENTRY"):
            go.append(f"🟢 {side} {name}: 진입 신호")
        elif why.startswith("NEAR SHORT"):
            short.append(f"🟠 숏 {name}: 조건 통과, 점수만 부족 ({why.split()[-1]}/{short_engine.ENTER_SCORE}점)")
        elif near_entry(why):
            last.append(f"🟡 {side} {name}: {near_entry(why)}")
    head = (f"👀 들어가기 직전인 코인 (한국시간 {time.strftime('%H:%M', time.gmtime(scan['t'] + 9 * 3600))} 검사, "
            f"{len({s for s, _ in scan['rows']})}개 중)")
    note = [f"⏸ 지금 신규 진입 쉬는 중: {scan['block']}"] if scan.get("block") else []
    return "\n".join([head] + (go + last + short or ["지금은 없어요."]) + note)


def next_report(scan, ours):
    """Telegram /next: coins passing every entry rule in the latest 1-minute scan, i.e. what the bot would enter as
    soon as the current position ends (take-profit or stop), or that there is none."""
    if not scan["rows"]:
        return "아직 검사 기록이 없어요. 1분 뒤에 다시 보내 주세요."
    picks = [f"{'롱' if 'LONG' in why else '숏'} {sym}" for sym, why in scan["rows"]
             if why.startswith("ENTRY") and sym not in ours]
    when = time.strftime("%H:%M", time.gmtime(scan["t"] + 9 * 3600))
    if not picks:
        return f"⏭ 지금은 다음에 바로 들어갈 종목이 없어요. (한국시간 {when} 검사, 대기 상황은 /watch)"
    note = f"\n단, 지금은 '{scan['block']}' 때문에 신규 진입을 쉬는 중이에요." if scan.get("block") else ""
    return (f"⏭ 지금 포지션이 끝나면 바로 들어갈 종목 {len(picks)}개 (한국시간 {when} 검사):\n" + "\n".join(picks)
            + "\n신호는 1분마다 바뀌어서, 실제로 끝나는 순간에 조건이 그대로면 들어가요." + note)


EXIT_NAMES = {"STOP_MARKET": "손절", "TAKE_PROFIT_MARKET": "익절", "TRAILING_STOP_MARKET": "추적"}


def px(x):
    """Price for messages: 6 significant digits, no trailing zeros (9.47629106 -> 9.47629, 2.0010000 -> 2.001)."""
    d = Decimal(str(x))
    return "0" if not d else format(d.quantize(Decimal(1).scaleb(d.adjusted() - 5)).normalize(), "f")


def held(sec):
    """Holding time in Korean: 7분, 2시간 53분, 1일 3시간 5분."""
    m = int(sec) // 60
    d, h = m // 1440, m % 1440 // 60
    return " ".join(([f"{d}일"] if d else []) + ([f"{h}시간"] if h or d else []) + [f"{m % 60}분"])


def entry_notional(symbol, since_ms, side):
    """USDT value of the fills that opened the bot's position (for the % on margin); None when unknown."""
    if DRY_RUN or side not in ("LONG", "SHORT"):
        return None
    try:
        rows = api("GET", "/fapi/v1/userTrades", {"symbol": symbol, "startTime": since_ms, "limit": 1000}, signed=True)
        return sum((Decimal(r["quoteQty"]) for r in rows if r["side"] == ("BUY" if side == "LONG" else "SELL")),
                   Decimal(0)) or None
    except Exception as e:
        log.warning("%s entry fills: %s", symbol, e)
        return None


def close_text(sym, o, pnl, notional, now, wallet):
    """Telegram alert when a bot position ends: how long it was held, the PnL and the % on margin (and price)."""
    lev = int(o["lev"]) if str(o.get("lev", "")).isdigit() else 0  # old text-format records hold "?"
    head = " ".join(x for x in (f"{'🔴' if pnl < 0 else '💰'} {sym} 종료 ·",
                                {"LONG": "롱", "SHORT": "숏"}.get(o.get("side"), ""), f"{lev}배" if lev else "") if x)
    lines = [head, f"보유  {held(now - o['opened'] / 1000 - 60)}",  # "opened" is stored 60 s before the entry
             f"손익  {pnl:+.2f} USDT (수수료 제외)"]
    if notional and lev:
        roe = pnl * lev / notional * 100
        lines.append(f"수익  {roe:+.1f}% (증거금 기준), 가격 {roe / lev:+.2f}%")
    return "\n".join(lines + [f"💰 {wallet}"])


def status_report(scan, ours, risk, orders_fn, wallet):
    """Telegram /status: one block per open position (live PnL, the stop/take orders really on the exchange, so a
    stop moved to break-even shows as it is), then the wallet and any pause on new entries. Every line starts with
    a two-letter label so the values line up. risk = /fapi/v2/positionRisk rows."""
    blocks = []
    for r in risk:
        amt = Decimal(r["positionAmt"])
        if amt == 0:
            continue
        sym, entry, mark, lev = r["symbol"], Decimal(r["entryPrice"]), Decimal(r["markPrice"]), int(r["leverage"])
        move = (mark / entry - 1) * 100 * (1 if amt > 0 else -1)
        b = [f"{'🟢' if move >= 0 else '🔴'} {'롱' if amt > 0 else '숏'} {sym} · {lev}배",
             f"손익  {Decimal(r['unRealizedProfit']):+.2f} USDT ({move * lev:+.1f}%)",
             f"진입  {px(entry)}", f"현재  {px(mark)} (가격 {move:+.2f}%)"]
        b += [f"{EXIT_NAMES.get(t, t)}  " + (f"{o.get('callbackRate')}% 되돌리면 청산" if t == "TRAILING_STOP_MARKET"
                                              else px(o.get("triggerPrice") or 0))
              for o in orders_fn(sym) for t in [o.get("orderType") or o.get("type")]] or ["⚠️ 거래소에 손절·익절 주문 없음"]
        o = ours.get(sym)
        if o:
            at = o["opened"] / 1000 + 60  # "opened" is stored 60 s before the entry (income-query margin)
            b += [f"전략  {o.get('strategy', '봇')}",
                  f"시각  {time.strftime('%m-%d %H:%M', time.gmtime(at + 9 * 3600))} 진입 (한국시간)",
                  f"보유  {held(time.time() - at)}"]
        else:
            b.append("전략  수동 포지션 (봇이 건드리지 않음)")
        blocks.append("\n".join(b))
    head = f"📍 지금 포지션 {len(blocks)}개" if blocks else "📍 지금 포지션 없음, 진입 조건 기다리는 중"
    tail = [f"💰 {wallet}"] + ([f"⏸ 지금 신규 진입 쉬는 중: {scan['block']}"] if scan.get("block") else [])
    return f"\n{'─' * 16}\n".join([head] + blocks + ["\n".join(tail)])  # owner's choice: no coin list, /watch has it


WATCH_LIST_MIN = 5  # owner 2026-11-30 (was 10): more near-entry coins than this in one scan -> one list message


def send_watch(lines, noted, now=None):
    """Near-entry alerts of one scan ("SYMBOL side: note"): one message each, or one list above WATCH_LIST_MIN."""
    if muted("watch") or muted("all"):
        return  # not noted: a coin still near entry is announced once alerts are back on
    for line in lines:
        noted[line.split()[0]] = now or time.time()
    if len(lines) > WATCH_LIST_MIN:
        notify((f"👀 진입 후보 {len(lines)}개\n" + "\n".join(lines))[:4000])  # Telegram caps a message at 4096
    else:
        for line in lines:
            notify(f"👀 진입 후보 {line}")


def near_entry(why):
    """Korean note when a coin passed the 4H/1H trend and 15M pullback checks and waits only on the last ones."""
    if " 5m" in why:  # leading space: "15m" must not match
        return "5분봉 돌파만 기다리는 중"
    if "15m RSI" in why:
        return "15분봉 RSI가 내려오기만 기다리는 중"
    return ""


def pullback_exits(info, tp, cfg):
    """(info, take-profit %) with the pullback's tunable exits (ai_apply.py): absent settings change nothing."""
    if cfg.get("tp_atr") and "tp_pct" in info:
        tp = Decimal(str(round(info["tp_pct"] * cfg["tp_atr"] / strategy.TP_ATR, 3)))
    if cfg.get("hold_hours"):
        info = {**info, "hold_min": int(cfg["hold_hours"] * 60)}
    return info, tp


def record_exits(learner, symbol, side, label, stop_pct, atr_pct, price, lev):
    """Learning (owner's choice 2026-11-28): every signal that meets the live entry rules, entered or not, is paper-
    settled twice with the bot's stop - take-profit +1.5% and 3 x 15m ATR - so /learn keeps comparing the two."""
    sl = float(stop_for(stop_pct, lev))
    for name, tp in (("익절 +1.5%", 1.5), ("익절 ATR 3배", round(strategy.TP_ATR * atr_pct, 3))):
        learner.add(symbol, {"side": side, "strategy": f"{label} / {name}", "tp": tp, "sl": sl, "hours": 24},
                    price, int(time.time() * 1000), True)


def kst_midnight_after(now):
    """Epoch s of the next 00:00 Korea time."""
    return (now + 9 * 3600) // 86400 * 86400 + 86400 - 9 * 3600


def keep_going_until():
    """Until when (epoch s) the owner's Telegram '계속' switches the loss pause off; 0 when not set."""
    try:
        return float(open(KEEP_GOING_FILE).read())
    except (OSError, ValueError):
        return 0.0


def entries_paused(losses, now):
    """paused_until, unless the owner said '계속' today (owner's choice 2026-11-28)."""
    return 0 if now < keep_going_until() else paused_until(losses, now)


def keep_going(now):
    """Telegram '계속': no loss pause until the next Korea midnight. Returns the reply."""
    losses = [float(x) for x in open(LOSSES_FILE).read().split()] if os.path.exists(LOSSES_FILE) else []
    was = paused_until(losses, now)
    with open(KEEP_GOING_FILE, "w") as f:
        f.write(str(kst_midnight_after(now)))
    return (("▶️ 멈춤 풀었어요. " if was else "▶️ ") + f"오늘({time.strftime('%m-%d', time.gmtime(now + 9 * 3600))}) "
            f"한국시간 자정까지는 손절 횟수와 상관없이 계속 진입해요. (하루 손실 {DAILY_LOSS_PCT:g}% 한도는 그대로)\n"
            "다시 제한하려면 '제한'이라고 보내세요.")


def stop_going(now):
    """Telegram '제한' (owner's request 2026-11-28): undo '계속', so the loss pause rule applies again right away."""
    was = now < keep_going_until()
    if os.path.exists(KEEP_GOING_FILE):
        os.remove(KEEP_GOING_FILE)
    if not PAUSE_LOSSES:
        return f"손절 횟수로 쉬는 규칙은 꺼져 있어요. 하루 손실 {DAILY_LOSS_PCT:g}% 한도만 적용돼요."
    losses = [float(x) for x in open(LOSSES_FILE).read().split()] if os.path.exists(LOSSES_FILE) else []
    resume = paused_until(losses, now)
    head = "⏹ '계속'을 취소했어요. " if was else "'계속'이 켜져 있지 않았어요. 연속 손절 제한은 그대로 적용 중이에요. "
    if resume:
        return head + f"지금 24시간 안에 손절 {PAUSE_LOSSES}번 이상이라 한국시간 " \
                      f"{time.strftime('%m-%d %H:%M', time.gmtime(resume + 9 * 3600))}까지 신규 진입 쉬어요."
    return head + f"24시간 안에 손절 {PAUSE_LOSSES}번이 되면 {PAUSE_HOURS}시간 동안 신규 진입을 쉬어요."


def pause_text(resume):
    return (f"⏸ 24시간 안에 손절 {PAUSE_LOSSES}번, 한국시간 "
            f"{time.strftime('%m-%d %H:%M', time.gmtime(resume + 9 * 3600))}까지 신규 진입 쉼\n"
            "계속 돌리려면 텔레그램에 '계속'이라고 보내세요 (오늘 자정까지 손절 횟수와 상관없이 진입)")


def paused_until(losses, now):
    """Loss times (epoch s) -> time new entries may resume, or 0 when trading is allowed."""
    recent = [t for t in losses if t > now - 86400]
    if PAUSE_LOSSES and len(recent) >= PAUSE_LOSSES and now < recent[-1] + PAUSE_HOURS * 3600:
        return recent[-1] + PAUSE_HOURS * 3600
    return 0


def realized_pnl(symbol, since_ms):
    """Realized PnL on symbol since the bot opened it (fees not included)."""
    if DRY_RUN:
        return Decimal(0)
    rows = api("GET", "/fapi/v1/income", {"symbol": symbol, "incomeType": "REALIZED_PNL", "startTime": since_ms},
               signed=True)
    return sum((Decimal(r["income"]) for r in rows), Decimal(0))


def trade_costs(symbol, since_ms, side):
    """Fills of one closed trade (userTrades + funding income since it opened): average entry / exit fill, quantity,
    commission and funding in USDT. For the AI analysis only (slippage = fill vs the signal price)."""
    if DRY_RUN:
        return {}
    fills = api("GET", "/fapi/v1/userTrades", {"symbol": symbol, "startTime": since_ms, "limit": 1000}, signed=True)
    opening = "BUY" if side == "LONG" else "SELL"
    avg = lambda rows: (sum(float(r["price"]) * float(r["qty"]) for r in rows) / sum(float(r["qty"]) for r in rows)
                        if rows else None)
    ins, outs = [r for r in fills if r["side"] == opening], [r for r in fills if r["side"] != opening]
    funding = api("GET", "/fapi/v1/income", {"symbol": symbol, "incomeType": "FUNDING_FEE", "startTime": since_ms},
                  signed=True)
    return {"fill_entry": avg(ins), "fill_exit": avg(outs), "qty": sum(float(r["qty"]) for r in ins),
            "fee_usdt": -sum(float(r["commission"]) for r in fills if r.get("commissionAsset") == "USDT"),
            "funding_usdt": sum(float(r["income"]) for r in funding)}


def load_ours():
    """The bot's own open positions {symbol: {opened, lev, side, entry, stop, take}} from disk (survives restarts).
    Reads the older one-position text format too."""
    if not os.path.exists(OURS_FILE):
        return {}
    raw = open(OURS_FILE).read().strip()
    if not raw:
        return {}
    if raw.startswith("{"):
        return json.loads(raw)
    p = raw.split()
    return {p[0]: {"opened": int(p[1]) if len(p) > 1 else int(time.time() * 1000) - 7 * 86400_000,
                   "lev": p[3] if len(p) > 3 else "?"}}


def journal(row):
    """Append one finished live trade to trades.csv."""
    new = not os.path.exists(JOURNAL)
    with open(JOURNAL, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["symbol", "strategy", "side", "lev", "opened_utc", "closed_utc", "hold_min", "entry", "stop",
                                "take", "pnl_usdt"])
        if new:
            w.writeheader()
        w.writerow(row)


def run():
    if not DRY_RUN and (not KEY or not SECRET):
        raise SystemExit("set BINANCE_API_KEY and BINANCE_API_SECRET")
    log.info("start lev=%sx (BTC/ETH %sx) fund=%s%% SL=-%s%% TP=+%s%% up to %s positions dry_run=%s",
             BOOST_LEVERAGE, MAJOR_BOOST_LEVERAGE, FUND_PCT, STOP_LOSS_PCT, TAKE_PROFIT_PCT, MAX_POSITIONS, DRY_RUN)
    rules = symbol_rules()
    # the bot's own positions, kept on disk so a restart still manages them; manual positions are never touched
    here = os.path.dirname(os.path.abspath(__file__))
    losses_file = LOSSES_FILE
    EXIT_NOW.clear()  # an /exit sent before this start must not close a later trade
    ours = load_ours()
    losses = [float(x) for x in open(losses_file).read().split()] if os.path.exists(losses_file) else []
    last_entry = None  # (symbol, 5m candle time) so one breakout candle is traded once
    cloud_done = set()  # (symbol, 4h candle time) entered by the cloud strategy, so a quick stop is not re-entered
    guard_at, orphan_at, stale_noted = {}, 0.0, False  # phase 5 checks
    news, holidays, news_at = [], set(), 0.0
    error_note_at, day, day_start, day_pnl = 0.0, "", None, Decimal(0)
    coins, abnormal, picked_at = [], [], 0.0
    learner, last_scan = Learner(os.path.join(here, "learn.json")), 0
    learner_mom = Learner(os.path.join(here, "learn_mom.json"))  # momentum strategies learn on their own
    LEARNER_MOM[:] = [learner_mom]
    learner_short = Learner(os.path.join(here, "learn_short.json"))  # every short setup, by case, for learning
    LEARNER_SHORT[:] = [learner_short]
    threading.Thread(target=learn_loop, args=(learner, rules), daemon=True).start()
    if TG_TOKEN and TG_CHAT:
        threading.Thread(target=telegram_listener, args=(learner,), daemon=True).start()
        threading.Thread(target=btc_signal_loop, daemon=True).start()
    hb_day = heartbeat_due(time.time(), "")  # the start alert already covers today
    watch_noted = {}  # symbol -> last "near entry" alert time, so each coin is announced once per WATCH_REPEAT
    notify(f"▶️ 봇 시작 (실주문: {'아니오' if DRY_RUN else '예'}, 익절 눌림 ATR {strategy.TP_ATR:g}배 / 숏 손절폭 {short_engine.TP_R:g}배 / 구름 4h ATR 3배, 손절 차트·ATR 기준, "
           f"최대 {MAX_POSITIONS}개 보유)" + (f", 보유 중: {', '.join(ours)}" if ours else ""))

    def save():
        with open(OURS_FILE, "w") as f:
            json.dump(ours, f)

    api_error_at = 0.0
    try:  # the bot places one-way orders (no positionSide): in hedge mode it must not open anything
        hedge = bool(KEY) and bool(api("GET", "/fapi/v1/positionSide/dual", signed=True).get("dualSidePosition"))
    except Exception as e:
        log.warning("position mode check failed: %s", e)
        hedge = False
    if hedge:
        notify("⚠️ 계좌가 헤지 모드예요. 봇은 단일 포지션 모드 전용이라 신규 진입을 하지 않아요.")
    btc_ctx = {}
    ai_approve.sync()  # owner-approved AI strategies: paper engines like the others (phase 4)
    books = {name: paper.PaperBook(os.path.join(here, f"paper_{name}.json"), engines.config(name)["cost_pct"])
             for name in engines.NEW}

    def manage_paper(now_ms):
        """Paper positions of the new engines, each checked every PAPER_CHECK_MIN minutes (all 1m candles since the
        last check, and a Supertrend turn on any candle closed since then), only while Binance weight leaves room."""
        for name, book in books.items():
            for sym in list(book.open_pos):
                p = book.open_pos[sym]
                if now_ms - p.get("seen", 0) < PAPER_CHECK_MIN * 60_000 or USED_WEIGHT[0] > ENGINE_WEIGHT_CAP:
                    continue
                p["seen"] = now_ms
                try:
                    bars = [(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4])) for r in closed(sym, "1m")]
                    exit_at = None
                    if p.get("flip_exit"):
                        tf_ms = TF_MS[p["tf"]]
                        cands = stx.clean(engine_rows(sym, p["tf"]), tf_ms, now_ms)
                        st = stx.series(cands, p["period"], p["mult"])
                        for j in range(1, len(cands)):  # the first turn against it since the last check
                            ct = cands[j][0] + tf_ms
                            if ct > p["t"] and ct > p.get("flip_checked", 0) and                                     supertrend_engine.exit_now(cands, st, p["side"], j):
                                exit_at = (ct, cands[j][4])  # the next candle's open ~ this close
                                p["exit_reason"] = "Supertrend 반대 전환"
                                break
                        if cands:
                            p["flip_checked"] = cands[-1][0] + tf_ms
                    slow = engines.config(name).get("slow_profit_min")
                    s_ = 1 if p["side"] == "LONG" else -1
                    if slow and not exit_at and now_ms - p["t"] >= slow * 60_000 and bars and                             s_ * (bars[-1][4] / p["px"] - 1) * 100 >= engines.config(name)["slow_profit_pct"]:
                        exit_at = (bars[-1][0] + 60_000, bars[-1][4])
                        p["exit_reason"] = "수익 중 오래 걸려 정리"
                    if p.get("until") and not exit_at and now_ms >= p["until"]:
                        exit_at = (p["until"], bars[-1][4])
                        p["exit_reason"] = "보유 시간 한도"
                    rec = book.update(sym, bars, exit_at)
                    if rec:
                        log.info("PAPER %s close %s %s @ %g (%s) net %+.2f%%", name, rec["side"], sym, rec["exit_px"],
                                 rec["why"], rec["net"])
                except Exception:
                    log.exception("paper %s %s", name, sym)

    def new_engines(symbol, k, slot_busy, cfgs, now_ms):
        """The new engines (SUPERTREND 5m / 3m, LONG_HUNTER) on one coin, one entry per signal (trend).
        Paper: each engine keeps its own record, so it only skips a coin its own book holds.
        Live: no coin the bot already holds, nothing when live engines disagree, the first live engine wins.
        Returns True when a live order was placed."""
        if USED_WEIGHT[0] > ENGINE_WEIGHT_CAP:  # the new engines give way first when Binance weight runs high
            return False
        sigs = []
        for name in engines.NEW:
            cfg, book = cfgs[name], books[name]
            if cfg["mode"] == "off" or cfg["timeframe"] not in TF_MS:
                continue
            done = book.trends.get(symbol, {})
            st_engine = name.startswith("supertrend")
            try:
                if name.startswith("ai_"):  # signals computed by the AI user's runner; no AI code runs here
                    sig = ai_approve.signal(name, symbol, now_ms)
                    if sig and sig["trend"] in done:
                        sig = None
                    if sig:
                        sig["ctx"] = market_context(k, btc_ctx.get("move1h"), sig)
                        sigs.append((name, cfg, sig))
                    continue
                if name in tv_engine.NAMES:
                    sig = tv_engine.scan(name, symbol, stx.clean(long_rows(symbol), TF_MS["15m"], now_ms))
                    if sig and sig["trend"] in done:
                        sig = None
                    if sig:
                        sig["ctx"] = market_context(k, btc_ctx.get("move1h"), sig)
                        sigs.append((name, cfg, sig))
                    continue
                if name in (dip_engine.NAME, ml_engine.NAME):  # 1h engines on the bot's 300 closed 1h candles
                    mod = dip_engine if name == dip_engine.NAME else ml_engine
                    sig = mod.signal(closed(symbol, "1h"), closed("BTCUSDT", "1h"), now_ms)
                    if sig and sig["trend"] in done:
                        sig = None
                    if sig:
                        sig["ctx"] = market_context(k, btc_ctx.get("move1h"), sig)
                        sigs.append((name, cfg, sig))
                    continue
                if name in combo_engine.NAMES:
                    rows = engine_rows(symbol, "15m")
                    sig = combo_engine.scan(name, symbol, stx.clean(rows, TF_MS["15m"], now_ms), k["1h"],
                                            stx.clean(engine_rows("BTCUSDT", "15m"), TF_MS["15m"], now_ms))
                    if sig and sig["trend"] in done:
                        sig = None
                    if sig:
                        sig["ctx"] = market_context(k, btc_ctx.get("move1h"), sig)
                        sigs.append((name, cfg, sig))
                    continue
                rows = (engine_rows(symbol, cfg["timeframe"]) if st_engine  # same history as its backtest
                        else k.get(cfg["timeframe"]) or closed(symbol, cfg["timeframe"]))  # LONG_HUNTER: 149 candles
                if st_engine:
                    sig, _, _ = supertrend_engine.scan(symbol, rows, cfg, done, now_ms)
                else:
                    cands = stx.clean(rows, TF_MS[cfg["timeframe"]], now_ms)
                    st = stx.series(cands, cfg["atr_period"], cfg["multiplier"])
                    sig = None if not cands or str(cands[-1][0]) in done else long_hunter.evaluate(
                        cands, st, cfg, book_bid=lambda: (lambda a: None if a is None else 1 - a)(market.ask_share(symbol)),
                        oi_chg=lambda: market.oi_change(symbol))[0]
                    if sig:
                        sig["trend"] = str(sig["signal_t"])
            except Exception:
                log.exception("%s engine %s", name, symbol)
                continue
            if sig:
                sig["ctx"] = market_context(k, btc_ctx.get("move1h"), sig)
                if not context_ok(cfg, sig["side"], sig["ctx"]["btc_move1h"], sig["ctx"]["move24h"]):
                    sig = None
            if sig:
                sigs.append((name, cfg, sig))
        live_sides = {s["side"] for _, c, s in sigs if c["mode"] == "live"}
        entered = False
        for name, cfg, sig in sigs:
            if cfg["mode"] == "paper" and (symbol in books[name].open_pos
                                           or len(books[name].open_pos) >= cfg.get("max_paper_open", 30)):
                continue  # each paper position costs requests: at most max_paper_open at once
            if cfg["mode"] == "paper" and cfg.get("btc_rule", True) and btc_against(sig["side"], closed("BTCUSDT", "1m"), k["1m"], closed("BTCUSDT", "5m")):
                continue  # paper follows the live rule (live entries check it in enter)
            if cfg["mode"] == "live":
                if len(live_sides) > 1:
                    log.info("%s live engines disagree (%s): no entry", symbol, ", ".join(
                        f"{n} {s['side']}" for n, c, s in sigs if c["mode"] == "live"))
                    continue
                if entered or symbol in ours:
                    continue  # no duplicate or opposite live position on one coin
            tf_ms = TF_MS[cfg["timeframe"]]
            nxt = [float(r[1]) for r in k["1m"] if int(r[0]) >= sig["signal_t"] + tf_ms]
            price = nxt[0] if nxt else sig["close"]  # the open after the confirmed candle (its close if not in yet)
            lv = supertrend_engine.levels(sig["side"], price, sig["atr"], cfg)
            if lv is None:
                log.info("%s %s %s: stop beyond %s%%, skipped", name, sig["side"], symbol, cfg["max_stop_pct"])
                continue
            stop, take, trail = lv
            flip_exit = name.startswith("supertrend") or cfg.get("exit_on_flip")
            tag = {"engine": name, "tf": cfg["timeframe"], "period": cfg["atr_period"], "mult": cfg["multiplier"],
                   "flip_exit": bool(flip_exit), "entry_type": sig["entry_type"], "reason": sig["reason"]}
            traded = books[name].trends.setdefault(symbol, {})
            for old in list(traded)[:-50]:  # only recent trends matter
                traded.pop(old)
            if cfg["mode"] == "paper":
                traded[sig["trend"]] = True
                books[name].open(symbol, sig["side"], price, int(now_ms), stop, take, trail,
                                 {**tag, "ctx": sig["ctx"], "until": int(now_ms) + int(cfg.get("hold_hours", 48) * 3600_000)})
                log.info("PAPER %s open %s %s @ %g stop %g take %s trail %s (%s)", name, sig["side"], symbol, price,
                         stop, take, trail, sig["reason"])
                continue
            if slot_busy:
                log.info("%s %s %s: no live entry (%s)", name, sig["side"], symbol, slot_busy)
                continue
            info = {"strategy": f"{engines.NEW[name]} {sig['entry_type']}", "engine": name,
                    "stop_pct": abs(stop / price - 1) * 100, "max_notional": cfg["max_notional_usdt"],
                    "st_exit": tag if flip_exit else None, "trail": trail, "hold_min": int(cfg.get("hold_hours", 48) * 60),
                    "ctx": sig["ctx"]}
            tp = None if take is None else Decimal(str(round(abs(take / price - 1) * 100, 3)))
            if enter(symbol, sig["side"], info, tp, k["1m"][-1][4]):
                traded[sig["trend"]] = True
                books[name].save()
                entered = True
        return entered

    def enter(symbol, side, info, tp, price):
        """Market entry with the exchange stop / take-profit, sized like every bot trade (longs and the short engine)."""
        nonlocal available, can_enter
        eng = info.get("engine")
        rule = engines.config(eng).get("btc_rule", True) if eng in engines.MODES else True  # per engine (owner 2026-12-05)
        why = ai_apply.regime_blocked(eng, side) or (
            btc_against(side, closed("BTCUSDT", "1m"), lambda: closed(symbol, "1m"), closed("BTCUSDT", "5m")) if rule else "")
        if why:
            log.info("%s %s %s: %s", symbol, info.get("engine"), side, why)
            return False
        lev = leverage_for(available, symbol)
        if KEY:
            lev = min(lev, max_leverage(symbol))
        share = FUND_PCT / 100 / (slots - len(ours))  # split what is free over the free slots
        qty = floor_step(available * share * lev / Decimal(price), rules[symbol][0])
        if info.get("max_notional"):  # an engine's own cap on the position value (USDT)
            qty = min(qty, floor_step(Decimal(str(info["max_notional"])) / Decimal(price), rules[symbol][0]), key=Decimal)
        stop_pct = stop_for(info["stop_pct"], lev)  # chart invalidation point, capped before liquidation
        if not open_position(symbol, side, price, qty, rules[symbol], tp, lev, stop_pct, info["strategy"]):
            return False
        s = 1 if side == "LONG" else -1
        ours[symbol] = {"opened": int(time.time() * 1000) - 60_000, "lev": lev, "side": side,
                        "strategy": info["strategy"], "hold_min": info.get("hold_min", MAX_HOLD_HOURS * 60),
                        "entry": price, "take": None if tp is None else round(float(price) * (1 + s * float(tp) / 100), 8),
                        "stop": round(float(price) * (1 - s * float(stop_pct) / 100), 8),
                        "trend_exit": bool(info.get("trend_exit")), "st_exit": info.get("st_exit"),
                        "engine": info.get("engine"), "ctx": info.get("ctx"),
                        "trail": info.get("trail"), "best": float(price)}
        save()
        available, _ = account()
        can_enter = len(ours) < slots
        return True

    while True:
        try:
            with open(HEARTBEAT_FILE, "w") as fh:  # the watchdog restarts the bot when this stops moving
                fh.write(str(int(time.time())))
            available, positions = account()
            if time.time() - orphan_at > ORPHAN_SECONDS:
                orphan_at = time.time()
                try:
                    gone = clean_orphans(positions)
                    if gone:
                        notify(f"🧹 포지션 없는 코인에 남은 손절·익절 주문을 취소했어요: {', '.join(gone)}")
                except Exception:
                    log.exception("orphan exit orders")
            today = time.strftime("%Y-%m-%d", time.gmtime())
            if today != day:  # daily loss limit counts from the wallet balance at the first loop of the UTC day
                day, day_pnl = today, Decimal(0)
                try:
                    day_start = Decimal(next(b for b in api("GET", "/fapi/v2/balance", signed=True)
                                             if b["asset"] == "USDT")["balance"]) if KEY else Decimal(1000)
                except Exception:
                    day_start = None
            exit_all = EXIT_NOW.is_set()
            EXIT_NOW.clear()
            while RELEASE:  # bot positions the owner takes back: forget them, leave the exchange orders as they are
                sym = RELEASE.pop(0)
                o = ours.pop(sym, None)
                if o:
                    save()
                    notify(f"🖐 {sym} 이제 수동 포지션이에요. 봇이 건 손절 {px(o.get('stop', 0))} / 익절 "
                           f"{px(o.get('take', 0))} 주문은 거래소에 그대로 두었어요 (바꾸거나 취소는 직접 해 주세요).\n"
                           "봇은 이 포지션을 건드리지 않고, 수동 포지션이 있는 동안은 신규 진입을 쉬어요.\n"
                           f"다시 맡기려면 '넘겨 {sym.replace('USDT', '')}'")
            while ADOPT:  # manual positions the owner handed over on Telegram
                sym = ADOPT.pop(0)
                if sym not in positions or sym in ours:
                    continue
                try:
                    ours[sym] = adopt(sym, rules)
                    save()
                    o = ours[sym]
                    notify(f"🤝 {sym} {'롱' if o['side'] == 'LONG' else '숏'} 봇이 넘겨받았어요 ({o['lev']}배)\n"
                           f"진입 {px(o['entry'])}, 현재 {px(o['mark'])}\n"
                           f"손절 {px(o['stop'])} (현재가에서 {o['stop_pct']:g}%) / 익절 {px(o['take'])} ({o['tp_pct']:g}%)\n"
                           f"손절: 최근 2시간 고·저점 너머, 15분봉 ATR 1.5배 이상 / 익절: 손절 폭의 {short_engine.TP_R:g}배\n"
                           f"이제 손절·익절, 보유 {MAX_HOLD_HOURS}시간 한도, /exit로 봇이 관리해요.")
                except Exception as e:
                    ours.pop(sym, None)
                    save()
                    log.exception("adopt %s", sym)
                    notify(f"⚠️ {sym} 넘겨받기 실패: {type(e).__name__}: {str(e)[:200]}\n"
                           "포지션은 그대로 두었어요. 거래소에 손절이 걸려 있는지 직접 확인해 주세요.")
            for sym in list(ours):
                o = ours[sym]
                if sym in positions:
                    amt, entry, mark = position_info(sym)
                    gain = (mark / entry - 1) * 100 * (1 if amt > 0 else -1)
                    if amt != 0 and time.time() - guard_at.get(sym, 0) > GUARD_SECONDS:
                        guard_at[sym] = time.time()
                        try:
                            note = guard_exits(sym, o, amt, mark, rules[sym][1])
                            if note:
                                notify(note)
                        except Exception:
                            log.exception("%s exit order check", sym)
                    # exits: the exchange take-profit / stop orders, /exit, and the MAX_HOLD_HOURS limit
                    if exit_all:
                        close_market(sym, amt, f"사용자 탈출 요청 (현재 {gain:+.2f}%)", "man")
                    elif o.get("trend_exit") and trend_turned(closed(sym, "15m"), o):
                        close_market(sym, amt, f"추세 꺾임: 15분봉이 EMA20 반대쪽에서 마감 (현재 {gain:+.2f}%)")
                    elif o.get("st_exit") and st_exit_due(engine_rows(sym, o["st_exit"]["tf"]), o, time.time() * 1000):
                        close_market(sym, amt, f"Supertrend 반대 전환 확정 (현재 {gain:+.2f}%)")
                    elif slow_profit_due(o, float(gain), time.time() * 1000):
                        close_market(sym, amt, f"수익 중인데 오래 걸려 정리 ({held(time.time() - o['opened'] / 1000 - 60)}, "
                                               f"현재 {gain:+.2f}%)")
                    elif o.get("trail") and trail_hit(o, float(mark)):
                        close_market(sym, amt, f"ATR 추적 손절 (최고 {px(o['best'])}, 현재 {gain:+.2f}%)")
                    elif time.time() * 1000 - o["opened"] > o.get("hold_min", MAX_HOLD_HOURS * 60) * 60_000:
                        close_market(sym, amt, f"보유 시간 한도 {o.get('hold_min', MAX_HOLD_HOURS * 60)}분 "
                                               f"(현재 {gain:+.2f}%)")
                    continue
                # gone (stop, take-profit, /exit, time limit): clear its leftover exit orders and book it
                cancel_exit_orders(sym)
                pnl = realized_pnl(sym, o["opened"])
                day_pnl += pnl
                log.info("%s closed, realized PnL %s USDT", sym, pnl)
                notify(close_text(sym, o, pnl, entry_notional(sym, o["opened"], o.get("side")), time.time(),
                                  wallet_text()))
                journal({"symbol": sym, "strategy": o.get("strategy", "pullback"), "side": o.get("side", ""), "lev": o.get("lev", ""),
                         "opened_utc": time.strftime("%m-%d %H:%M", time.gmtime(o["opened"] / 1000)),
                         "closed_utc": time.strftime("%m-%d %H:%M", time.gmtime()),
                         "hold_min": round((time.time() * 1000 - o["opened"]) / 60000), "entry": o.get("entry", ""),
                         "stop": o.get("stop", ""), "take": o.get("take", ""), "pnl_usdt": f"{pnl:.4f}"})
                if o.get("ctx"):  # engine trades: the conditions at entry with the result, for later research
                    with open(os.path.join(here, "trades_ctx.jsonl"), "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"symbol": sym, "engine": o.get("engine"), "side": o.get("side"),
                                             "opened": o["opened"] + 60_000, "closed": int(time.time() * 1000),
                                             "entry": o.get("entry"), "pnl_usdt": float(pnl), "ctx": o["ctx"]},
                                            ensure_ascii=False) + "\n")
                try:  # every live trade with its real fills, fees and funding, for the AI analysis (ai_data.py)
                    full = {"symbol": sym, "opened": o["opened"] + 60_000, "closed": int(time.time() * 1000),
                            "pnl_usdt": float(pnl), **{k: o.get(k) for k in ("strategy", "engine", "side", "lev",
                                                                              "entry", "stop", "take", "ctx")},
                            **trade_costs(sym, o["opened"], o.get("side"))}
                    with open(os.path.join(here, "trades_full.jsonl"), "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(full, ensure_ascii=False, default=str) + "\n")
                except Exception:
                    log.exception("%s trade record", sym)
                if pnl < 0 and closed_by_owner(sym, o["opened"]):
                    log.info("%s closed by the owner: not counted toward the loss pause", sym)
                    notify(f"ℹ️ {sym} 직접 청산이라 손절 횟수에 넣지 않았어요.")
                elif pnl < 0:
                    losses = [t for t in losses if t > time.time() - 86400] + [time.time()]
                    with open(losses_file, "w") as f:
                        f.write("\n".join(str(t) for t in losses))
                    resume = entries_paused(losses, time.time())
                    if resume:
                        notify(pause_text(resume))
                del ours[sym]
                save()
            if time.time() - news_at > NEWS_REFRESH:
                try:
                    cache = os.path.join(here, "news.json")  # restarts reuse it: the calendar site rate-limits
                    if os.path.exists(cache) and time.time() - os.path.getmtime(cache) < NEWS_REFRESH:
                        c = json.load(open(cache))
                        news, holidays, news_at = [tuple(e) for e in c["news"]], set(c["holidays"]), c["at"]
                    else:
                        (news, holidays), news_at = fetch_news(), time.time()
                        json.dump({"news": news, "holidays": sorted(holidays), "at": news_at}, open(cache, "w"))
                    log.info("loaded %s US high-impact events, holidays %s", len(news), sorted(holidays))
                except Exception as e:  # keep the old list and retry in 30 minutes
                    news_at = time.time() - NEWS_REFRESH + 1800
                    log.warning("economic calendar unavailable: %s", e)
            hb = heartbeat_due(time.time(), hb_day)
            if hb:
                hb_day = hb
                recent = len([t for t in losses if t > time.time() - 86400])
                notify(f"✅ 봇 정상 작동 중 ({hb})\n{wallet_text()}\n"
                       f"보유 포지션: {', '.join(ours) or '없음'} / 최근 24시간 손실 {recent}번")
            manual = [s for s in positions if s not in ours]
            resume = entries_paused(losses, time.time())
            event = news_block(news, time.time()) or market_block(time.time(), holidays,
                                                                  btc_open_ratio(time.time(), holidays))
            daily_stop = day_start is not None and day_pnl < -day_start * Decimal(str(DAILY_LOSS_PCT)) / 100
            block = ("주인이 정지함 ('재개'로 풀기)" if os.path.exists(HALT_FILE) else
                     policy_violation(policy()) if policy_violation(policy()) else
                     "헤지 모드 계좌 (봇은 단일 포지션 모드 전용)" if hedge else
                     "API 오류 직후 (5분 신규 진입 중지)" if time.time() - api_error_at < API_PAUSE else
                     "수동 포지션 보유 중" if manual else "연속 손실로 쉬는 중" if resume else event
                     or ("일일 손실 한도" if daily_stop else ""))
            if int(time.time() // 60) != last_scan:  # once per 1m candle, also while holding or paused
                last_scan = int(time.time() // 60)
                if block:
                    log.info("no new entries: %s", block)
                btc1h = api("GET", "/fapi/v1/klines", {"symbol": "BTCUSDT", "interval": "1h", "limit": 300})[:-1]
                btc5 = api("GET", "/fapi/v1/klines", {"symbol": "BTCUSDT", "interval": "5m", "limit": 4})[:-1]
                btc_move = (float(btc5[-1][4]) / float(btc5[0][1]) - 1) * 100  # last 15 minutes
                b = [[float(x) for x in r[2:5]] for r in btc1h[-30:]]
                btc_atr = atr([x[0] for x in b], [x[1] for x in b], [x[2] for x in b]) / b[-1][2] * 100
                if not coins or time.time() - picked_at > 300:  # the coin list moves slowly: refresh every 5 minutes
                    coins, abnormal = universe(rules, btc_atr)
                    picked_at = time.time()
                TRADE_LIST[:] = coins  # owner's choice (2026-11-28): no pause on a fast BTC 15-minute move
                slots = max_positions(wallet_usdt())  # MAX_POSITIONS (1)
                late = stale_data(btc5, time.time() * 1000)
                if late != stale_noted:
                    stale_noted = late
                    notify("⚠️ 거래소 시세가 15분 넘게 갱신되지 않아 신규 진입을 멈췄어요." if late
                           else "✅ 거래소 시세가 다시 들어와서 신규 진입을 재개해요.")
                if late:
                    block = block or "시세 데이터 지연"
                can_enter = not block and len(ours) < slots
                scan_rows = [(s, f"abnormal: 24h move over {ABNORMAL_24H_PCT}%") for s in abnormal]
                LAST_SCAN.update(t=time.time(), rows=scan_rows, block=block)  # filled as the scan goes, for /watch
                modes = {k: engines.mode(k) for k in engines.EXISTING}  # per-strategy switches, read every scan
                for name in ai_approve.sync():  # approved on Telegram since the last scan
                    books[name] = paper.PaperBook(os.path.join(here, f"paper_{name}.json"), engines.config(name)["cost_pct"])
                cfgs = {k: engines.config(k) for k in engines.NEW}
                try:  # BTC's last hour on closed 3m candles, for engines with context filters (same as research_st3m)
                    b3 = stx.clean(engine_rows("BTCUSDT", "3m"), TF_MS["3m"], time.time() * 1000)
                    btc_ctx["move1h"] = (b3[-1][4] / b3[-21][4] - 1) * 100
                except Exception:
                    btc_ctx["move1h"] = None
                try:
                    manage_paper(time.time() * 1000)
                except Exception:
                    log.exception("paper books")
                watch_new = []  # this scan's near-entry alerts, sent together after the scan
                for symbol in coins:
                    weight_room()
                    k = klines(symbol)
                    if symbol in HOT and volume_spike(k):  # still spiking: keep it (the learner skips listed coins)
                        HOT[symbol] = time.time() + HOT_MINUTES * 60
                    k["mid_candle"] = True  # a 1m close through the 5m level triggers
                    k["btc1h"] = btc1h  # trade only with BTC's 1h trend
                    k["alt"] = symbol not in MAJORS  # altcoins enter without the 15m RSI/MFI timing check
                    feats = {}
                    side, info = signal(k, feats)
                    wicks = strategy.wick_spikes(k["15m"])  # long-wick coins: no entry either way, still learned
                    spike = spike_1m(symbol, k)
                    warn = binance_warning(symbol)
                    avoid = (f"1m candle moved {spike:.1f}% in 24h" if spike >= SPIKE_1M_PCT else
                             f"Binance risk tag {'/'.join(warn)}" if warn else "")  # live entries skip these coins
                    wicky = avoid or (f"long wicks: {wicks} 15m wicks of 1+ ATR in 24h" if wicks > strategy.WICK_SPIKES_MAX else "")
                    if wicky:  # shown as the reason even without a signal, so /watch lists every excluded coin
                        side, info = None, f"{side or info.split(':')[0]}: {wicky}"
                    # owner's request: raise the win rate. research_pattern.py: of the Pattern Atlas, divergence and own
                    # signals only EMA 9/21/50 stacked the trade's way on 5m and 15m held up (90 days: win rate up,
                    # drawdown down, same total with ~half the trades). Checked for near entries too, for /watch.
                    want = side or (info.split(":")[0] if near_entry(info) else "")
                    if want and not all(strategy.ema_stack(k[tf], want == "LONG") for tf in ("5m", "15m")):
                        side, info = None, f"{want}: EMA 9/21/50 not stacked on 5m+15m"
                    # owner's idea (2026-11-30): Supertrend. On its own it lost in every test (research_external.py);
                    # as a filter, 1h Supertrend(10,3) the trade's way: older 136 days -8.6% -> +8.9%, recent 90 days
                    # +46.6% -> +42.7%, max drawdown lower in both; trades against it lost 26.8% (older period)
                    elif want and strategy.supertrend(*strategy.ohlcv(k["1h"])[1:4]) != (1 if want == "LONG" else -1):
                        side, info = None, f"{want}: 1h Supertrend against"
                    if side:
                        info = {**info, "strategy": "pullback", "engine": "pullback"}
                        record_exits(learner_mom, symbol, side, "눌림 돌파", info["stop_pct"], info["atr_pct"],
                                     k["1m"][-1][4], leverage_for(available, symbol))
                    # momentum chasing is paper-traded only: its 30-day backtest lost money after fees
                    for m in momentum.signals(k, btc_move):
                        if (m["strategy"], m["side"]) in momentum.RETIRED:
                            continue
                        learner_mom.add(symbol, {"side": m["side"], "strategy": m["strategy"], "tp": m["tp_pct"],
                                                 "sl": m["stop_pct"], "hours": m["hold_min"] / 60},
                                        k["1m"][-1][4], int(time.time() * 1000), True)
                    for r in momentum.rally(k):  # paper only: a quiet coin's first 4%+ rally (owner's idea)
                        if (r["strategy"], r["side"]) in momentum.RETIRED:
                            continue
                        learner_mom.add(symbol, r, k["1m"][-1][4], int(time.time() * 1000), True)
                    # short-only engine (short_engine.py): real shorts through the same entry, exits and limits
                    busy = block or wicky or ("이미 보유" if symbol in ours else "" if len(ours) < slots else "포지션 자리 없음")
                    try:  # an analysis error must never stop this scan
                        short = short_engine.evaluate(symbol, k, btc_move,
                                                      float(safety_stop_pct(leverage_for(available, symbol))), busy,
                                                      market.oi_change, learner=learner_short,
                                                      book_fn=market.ask_share)
                    except Exception:
                        log.exception("short engine %s", symbol)
                        short = None
                    # 1h Supertrend must point down too (2026-11-30, 30 days x 40 coins: 51 -> 33 shorts, total +22.0%
                    # -> +21.3%, PF 1.49 -> 1.84, max drawdown 23.5% -> 13.2%; shorts against it made +0.7% in 18)
                    if short and strategy.supertrend(*strategy.ohlcv(k["1h"])[1:4]) != -1:
                        log.info("%s short skipped: 1h Supertrend up", symbol)
                        short = None
                    if short and not wicky:
                        scan_rows.append((symbol, "ENTRY SHORT"))  # /next shows it while a slot is taken
                        record_exits(learner_mom, symbol, "SHORT", "숏 엔진", short["stop_pct"], short["atr_pct"],
                                     k["1m"][-1][4], leverage_for(available, symbol))
                        if not busy and modes["short_engine"] == "live" and enter(
                                symbol, "SHORT", {**short, "trend_exit": True, "engine": "short_engine"}, Decimal(str(short["tp_pct"])), k["1m"][-1][4]):
                            short_engine.entered(symbol, short)
                            continue
                    elif not wicky and short_engine.STATE.get(symbol, {}).get("near", 0) >= short_engine.NEAR_SCORE:
                        scan_rows.append((symbol, f"NEAR SHORT {short_engine.STATE[symbol]['near']}"))  # for /watch
                    # 4h cloud + Bollinger + ADX + ATR (cloud.py, owner's idea): its own ATR stop, take-profit, 96h limit
                    sig = None if wicky else cloud.signal(k["4h"], k["1m"][-1][4], time.time() * 1000)
                    if sig:
                        scan_rows.append((symbol, f"ENTRY {sig['side']}"))
                        key = (symbol, k["4h"][-1][0])
                        if not busy and key not in cloud_done and modes["cloud"] == "live" and enter(
                                symbol, sig["side"], {**sig, "engine": "cloud"}, Decimal(str(sig["tp_pct"])), k["1m"][-1][4]):
                            cloud_done.add(key)
                            continue
                    # LONG_HUNTER / SUPERTREND engines (owner's specs 2026-11-28): paper unless switched to live
                    slot_busy = block or avoid or ("이미 보유" if symbol in ours else "" if len(ours) < slots else "포지션 자리 없음")
                    try:  # a fault in the new engines must never stop the existing strategies' scan
                        if new_engines(symbol, k, slot_busy, cfgs, time.time() * 1000):
                            continue
                    except Exception:
                        log.exception("new engines %s", symbol)
                    scan_rows.append((symbol, info if not side else f"ENTRY {side}"))
                    if feats:
                        feats["vol24m"] = round(VOLUME_24H.get(symbol, 0) / 1e6)  # million USDT
                        feats["wicks"] = wicks
                        learner.add(symbol, feats, k["1m"][-1][4], int(time.time() * 1000), bool(side))
                    if not side:
                        log.info("%s wait: %s", symbol, info)
                        note = near_entry(info)
                        if can_enter and note and time.time() - watch_noted.get(symbol, 0) > WATCH_REPEAT:
                            watch_new.append(f"{symbol} {info.split(':')[0]}: {note}")
                        continue
                    if not can_enter or symbol in ours or modes["pullback"] != "live":
                        continue
                    key = (symbol, k["1m"][-1][0])
                    if key == last_entry:
                        continue
                    last_entry = key
                    tp = Decimal(str(info["tp_pct"])) if "tp_pct" in info else \
                        TAKE_PROFIT_PCT_STRONG if info["adx"] >= STRONG_ADX else TAKE_PROFIT_PCT
                    info, tp = pullback_exits(info, tp, engines.config("pullback"))
                    enter(symbol, side, info, tp, k["1m"][-1][4])
                send_watch(watch_new, watch_noted)
        except Exception as e:
            log.exception("loop error")
            api_error_at = time.time()  # owner's spec: no new entries for API_PAUSE after an API / loop error
            if time.time() - error_note_at > 1800:  # at most one error alert per 30 minutes
                error_note_at = time.time()
                notify(f"⚠️ 봇 오류: {type(e).__name__}: {str(e)[:300]}")
        time.sleep(next_sleep(time.time(), bool(ours)))


def check():
    """Read-only: confirms keys, account settings and key safety. Sends no orders."""
    if not KEY or not SECRET:
        raise SystemExit("BINANCE_API_KEY / BINANCE_API_SECRET not set (.env)")
    drift = api("GET", "/fapi/v1/time")["serverTime"] - int(time.time() * 1000)
    print(f"clock drift vs Binance: {drift} ms", "" if abs(drift) < 1000 else "<- fix PC/server clock")
    try:
        r = api("GET", "/sapi/v1/account/apiRestrictions", signed=True, base=SPOT_BASE)
        print("futures enabled:", r.get("enableFutures"), "| withdrawals enabled:", r.get("enableWithdrawals"),
              "| IP restricted:", r.get("ipRestrict"))
        if r.get("enableWithdrawals"):
            print("WARNING: turn OFF withdrawals on this key")
        if not r.get("enableFutures"):
            print("WARNING: turn ON futures on this key")
        if not r.get("ipRestrict"):
            print("WARNING: restrict this key to your server IP")
    except RuntimeError as e:
        print("key permissions: could not read:", e)
    dual = api("GET", "/fapi/v1/positionSide/dual", signed=True)["dualSidePosition"]
    print("position mode:", "HEDGE <- switch to One-way" if dual else "One-way (ok)")
    available, positions = account()
    print("available USDT:", available)
    print("open positions:", positions or "none")
    print("open stop/take-profit orders:", len(api("GET", "/fapi/v1/openAlgoOrders", signed=True)))
    print("bot would use", (available * FUND_PCT / 100).quantize(Decimal("0.01")), "USDT margin x",
          leverage_for(available))


def test_trade(symbol, side):
    """Smallest allowed position with stop/take-profit, then closes it. Proves the order path end to end."""
    rule = symbol_rules()[symbol]
    step, _, min_notional = rule
    price = Decimal(api("GET", "/fapi/v1/ticker/price", {"symbol": symbol})["price"])
    qty = format(Decimal(floor_step(min_notional * Decimal("1.1") / price, step)) + Decimal(step), "f")
    log.info("test %s %s qty %s (~%s USDT notional) dry_run=%s", side, symbol, qty, (Decimal(qty) * price).quantize(1), DRY_RUN)
    if not open_position(symbol, side, price, qty, rule, TAKE_PROFIT_PCT, LEVERAGE):
        return
    if not DRY_RUN:
        orders = [o for o in api("GET", "/fapi/v1/openAlgoOrders", {"symbol": symbol}, signed=True)]
        log.info("exchange shows %d stop/take-profit orders: %s", len(orders),
                 [(o.get("orderType") or o.get("type"), o.get("triggerPrice")) for o in orders])
        time.sleep(5)
    write("POST", "/fapi/v1/order", {"symbol": symbol, "side": "SELL" if side == "LONG" else "BUY",
                                     "type": "MARKET", "quantity": qty, "reduceOnly": "true"})
    cancel_exit_orders(symbol)
    log.info("test closed")


def telegram():
    """Setup helper: lists chat ids that messaged the bot, or sends a test alert once TELEGRAM_CHAT_ID is set."""
    if not TG_TOKEN:
        raise SystemExit("add TELEGRAM_BOT_TOKEN=... to .env first")
    if not TG_CHAT:
        with urlopen(f"https://api.telegram.org/bot{TG_TOKEN}/getUpdates", timeout=10) as r:
            chats = {(u["message"]["chat"]["id"], u["message"]["chat"].get("first_name", ""))
                     for u in json.load(r)["result"] if "message" in u}
        print("chat ids:", chats or "none yet - send any message to your bot in Telegram, then run this again")
        return
    notify("✅ 텔레그램 알림 연결 완료")
    print("test alert sent")


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cmd = sys.argv[1:] or ["run"]
    if cmd[0] == "check":
        check()
    elif cmd[0] == "test" and len(cmd) == 3 and cmd[2].upper() in ("LONG", "SHORT"):
        test_trade(cmd[1].upper(), cmd[2].upper())
    elif cmd[0] == "run":
        run()
    elif cmd[0] == "telegram":
        telegram()
    else:
        raise SystemExit("usage: python bot.py [run | check | telegram | test SYMBOL LONG|SHORT]")
