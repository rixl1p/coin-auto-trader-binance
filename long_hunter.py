"""LONG_HUNTER_ENGINE (owner's spec 2026-11-28): longs from a weighted score of EMA 9/20, RSI, MACD, VWAP, CVD,
volume, relative volume, order book, open interest and Supertrend, on closed candles of one timeframe.
- No single condition is required: each one met adds its weight; enter at enter_score (of 100) or more.
- Entry types (at least one must fit): Supertrend turning up, a pullback to EMA 20 in an uptrend, a Supertrend
  support test that bounced, a trend resuming with volume. Uptrend = Supertrend +1 (EMA 9 > 20 when
  use_supertrend is off, for the with / without comparison).
- No chasing: not more than chase_atr x ATR above the Supertrend line (EMA 20 without it), RSI under rsi_max.
- Exits like the Supertrend engine: stop stop_atr x ATR, ATR trailing stop, optional take-profit, Supertrend turning
  down (exit_on_flip). Order book and OI are live-only (fetched only when they could decide the entry); backtests
  leave them out and rescale. Defaults are starting values, not tested optima."""
import engines
import supertrend as stx
from indicators import ema, rsi

NAME = "long_hunter"
DEFAULTS = {"mode": "paper", "timeframe": "15m", "atr_period": 10, "multiplier": 3.0, "use_supertrend": True,
            "weights": {"supertrend": 20, "ema": 10, "rsi": 10, "macd": 10, "vwap": 10, "cvd": 10, "volume": 10,
                        "rel_volume": 5, "orderbook": 10, "oi": 5},
            "enter_score": 60, "rel_volume_min": 1.5, "orderbook_bid_min": 0.55, "chase_atr": 3.0, "rsi_max": 75,
            "entry_types": ["supertrend_flip", "pullback", "supertrend_retest", "volume_resume"],
            "stop_atr": 2.0, "trail_atr": 2.0, "tp_r": None, "exit_on_flip": True, "max_stop_pct": 4.0,
            "slow_profit_min": None, "slow_profit_pct": 0.3,
            "max_notional_usdt": 50, "cost_pct": 0.14, "max_paper_open": 30}
engines.register(NAME, DEFAULTS)
LIVE_ONLY = ("orderbook", "oi")


def features(cands, st, cfg):
    """Everything but the order book and OI, from closed candles: {name: bool} plus numbers the entry types use."""
    c = [x[4] for x in cands]
    h, l, o, v, tb = ([x[k] for x in cands] for k in (2, 3, 1, 5, 6))
    e9, e20 = ema(c, 9), ema(c, 20)
    m = [a - b if a is not None and b is not None else None for a, b in zip(ema(c, 12), ema(c, 26))]
    sig_line = ema([x for x in m if x is not None], 9)
    hist = [a - b for a, b in zip([x for x in m if x is not None][-2:], sig_line[-2:])] if len(sig_line) >= 2 else [0, 0]
    r_now, r_prev = rsi(c), rsi(c[:-1])
    day = cands[-1][0] // 86_400_000
    tpv = [((x[2] + x[3] + x[4]) / 3 * x[5], x[5]) for x in cands if x[0] // 86_400_000 == day]
    vwap = sum(a for a, _ in tpv) / max(sum(b for _, b in tpv), 1e-12)
    avg_v = sum(v[-21:-1]) / 20
    atr, line, d = st[-1]
    up = d == 1 if cfg["use_supertrend"] else e9[-1] > e20[-1]
    f = {"supertrend": d == 1 and c[-1] > line, "ema": e9[-1] > e20[-1], "rsi": r_now > r_prev and 50 <= r_now <= 70,
         "macd": hist[-1] > 0 and hist[-1] > hist[-2], "vwap": c[-1] > vwap,
         "cvd": sum(2 * b - a for a, b in zip(v[-6:], tb[-6:])) > 0, "volume": v[-1] > avg_v,
         "rel_volume": avg_v > 0 and v[-1] / avg_v >= cfg["rel_volume_min"]}
    return f, {"up": up, "atr": atr, "line": line, "e9": e9[-1], "e20": e20[-1], "rsi": r_now, "rel": v[-1] / avg_v if avg_v else 0}


def entry_type(cands, st, cfg, x):
    """The first entry type (in the configured order) the last closed candle fits, or None."""
    _, o, h, l, c, _, _ = cands[-1]
    dirs = [s[2] for s in st[-4:]]
    held = all(d == 1 for d in dirs[-3:]) if cfg["use_supertrend"] else x["up"]
    for kind in cfg["entry_types"]:
        if kind == "supertrend_flip" and cfg["use_supertrend"] and stx.flip(cands, st) == "LONG":
            return kind
        if kind == "pullback" and held and min(q[3] for q in cands[-3:]) <= x["e20"] + 0.2 * x["atr"] \
                and c > x["e9"] and c > o:
            return kind
        if kind == "supertrend_retest" and cfg["use_supertrend"] and held and l <= x["line"] + 0.25 * x["atr"] \
                and c > x["line"] and c > o:
            return kind
        if kind == "volume_resume" and held and c > max(q[2] for q in cands[-4:-1]) and x["rel"] >= cfg["rel_volume_min"]:
            return kind
    return None


def evaluate(cands, st, cfg, book_bid=None, oi_chg=None):
    """Score and entry for the last closed candle. book_bid / oi_chg: callables (fetched only when they could decide
    it; None in backtests, where their weights drop out). Returns (signal dict or None, score, reason)."""
    if len(cands) < 60 or st[-1][2] is None:
        return None, 0, "데이터 부족"
    f, x = features(cands, st, cfg)
    w = {k: v for k, v in cfg["weights"].items() if cfg["use_supertrend"] or k != "supertrend"}
    if book_bid is None:
        w = {k: v for k, v in w.items() if k not in LIVE_ONLY}
    total = sum(w.values()) or 1
    kind = entry_type(cands, st, cfg, x)
    if not kind:
        return None, 0, "진입 유형 없음"
    ref = x["line"] if cfg["use_supertrend"] else x["e20"]
    if (cands[-1][4] - ref) / x["atr"] > cfg["chase_atr"] or x["rsi"] > cfg["rsi_max"]:
        return None, 0, "추격 제한 (이미 많이 오름)"
    got = sum(w[k] for k, ok in f.items() if ok and k in w)
    if book_bid is not None and got + sum(w.get(k, 0) for k in LIVE_ONLY) >= cfg["enter_score"] * total / 100:
        bid = book_bid()
        f["orderbook"] = bid is not None and bid >= cfg["orderbook_bid_min"]
        chg = oi_chg()
        f["oi"] = chg is not None and chg > 0
        got = sum(w[k] for k, ok in f.items() if ok and k in w)
    score = round(100 * got / total)
    hits = [k for k, ok in f.items() if ok and k in w]
    if score < cfg["enter_score"]:
        return None, score, f"점수 {score} < {cfg['enter_score']}"
    return ({"side": "LONG", "entry_type": kind, "score": score, "hits": hits, "signal_t": cands[-1][0],
             "close": cands[-1][4], "atr": x["atr"], "line": x["line"],
             "reason": f"{kind}, 점수 {score} ({', '.join(hits)})"}, score, "")
