"""ml_short (owner 2026-12-05: "10x, 1-2% moves, anything goes - just find returns"): a ridge regression on 13
indicators of the last closed 1h candle (research_10x_ml.py -> research_ml_short_fit.py, model in ml_short_model.json).
Short when the predicted net is in the top 3%: in practice a coin with low RSI and low volatility after a 24h rise
while BTC rose - a coin quietly weakening in a rising market. Exit: take 1.5% / stop 2% / 12h (10x: +15% / -20%).
5 years of 1h, 647 coins incl. delisted, trained on 2021-12..2024-06 only: 2024-25 win 64% +0.168% per trade
(one position at a time +278%, max drawdown 39%), 2025-26 win 63% +0.175% (+236%, 31%); held with other exits, on live
and delisted coins, and trained the other way round in time. The shipped model is refitted on all five years.
No owner rules (owner: none for the new algorithms): BTC rule off. Paper first. Pure Python (the server has no numpy)."""
import json
import math
import os

import combo_engine as ce
import engines

NAME, H = "ml_short", 3_600_000
MODEL = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml_short_model.json"), encoding="utf-8"))
EXIT = MODEL["exit"]
# levels(): stop = stop_atr x atr, take = tp_r x stop_atr x atr; atr = stop % of price gives the fixed % exits
engines.register(NAME, {"mode": "paper", "timeframe": "1h", "atr_period": 14, "multiplier": 0, "stop_atr": 1.0,
                        "tp_r": EXIT["take_pct"] / EXIT["stop_pct"], "trail_atr": None, "max_stop_pct": 100.0,
                        "hold_hours": EXIT["hold_hours"], "max_notional_usdt": 50, "cost_pct": 0.14,
                        "max_paper_open": 30, "exit_on_flip": False, "btc_rule": False})


def features(coin_1h, btc_1h):
    """The 13 inputs at the last closed candle, research_10x_ml.coin's formulas; None when history is short."""
    if len(coin_1h) < 250:
        return None
    t = [int(r[0]) for r in coin_1h]
    h, l, c, v = ([float(r[k]) for r in coin_1h] for k in (2, 3, 4, 5))
    b = {int(r[0]): float(r[4]) for r in btc_1h}
    i, ti = len(c) - 1, t[-1]
    if any(ti - k * H not in b for k in (0, 1, 4, 24)):
        return None
    pc = lambda x, k: x[i] / x[i - k] * 100 - 100
    bp = lambda k: b[ti] / b[ti - k * H] * 100 - 100
    xs, ys = [], []
    for j in range(i - 239, i + 1):  # beta from the last 240 1h returns (pandas rolling: pairs present, >= 192)
        u = t[j]
        if t[j - 1] == u - H and u in b and u - H in b:
            ys.append(c[j] / c[j - 1] - 1)
            xs.append(b[u] / b[u - H] - 1)
    if len(xs) < 192:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    var = sum(x * x for x in xs) / len(xs) - mx * mx
    beta = (sum(x * y for x, y in zip(xs, ys)) / len(xs) - mx * my) / var if var else 0.0
    v24 = sum(v[i - 24:i]) / 24
    hr = (ti // H) % 24
    return {"1h": pc(c, 1), "4h": pc(c, 4), "24h": pc(c, 24), "7일": pc(c, 168), "거래량 배수": v[i] / v24 if v24 else 0.0,
            "ATR%": ce._atr(h, l, c)[i] / c[i] * 100, "RSI": ce._rsi(c)[i], "BTC 1h": bp(1), "BTC 4h": bp(4),
            "BTC 24h": bp(24), "베타": beta, "시각 sin": math.sin(hr / 24 * 2 * math.pi),
            "시각 cos": math.cos(hr / 24 * 2 * math.pi)}


def predict(f):
    """Predicted net % of the short (after cost), the ridge model on clipped, standardized inputs."""
    m = MODEL
    z = [(min(max(f[n], lo), hi) - mu) / sd for n, lo, hi, mu, sd in zip(m["feats"], m["lo"], m["hi"], m["mu"], m["sd"])]
    return m["w"][0] + sum(w * x for w, x in zip(m["w"][1:], z))


def signal(coin_1h, btc_1h, now_ms):
    """Short signal on the last closed 1h candle, only in the first 10 minutes after it closed (the research enters at
    the next open)."""
    if not coin_1h or not btc_1h:
        return None
    t = int(coin_1h[-1][0])
    if int(btc_1h[-1][0]) != t or not 0 <= now_ms - (t + H) < 600_000:
        return None
    f = features(coin_1h, btc_1h)
    if f is None or any(x != x for x in f.values()):
        return None
    p = predict(f)
    if p < MODEL["cut"]:
        return None
    c = float(coin_1h[-1][4])
    return {"side": "SHORT", "signal_t": t, "close": c, "atr": c * EXIT["stop_pct"] / 100, "trend": str(t),
            "entry_type": "ML", "reason": f"예상 {p:+.2f}% (RSI {f['RSI']:.0f}, ATR {f['ATR%']:.2f}%, 24h {f['24h']:+.1f}%, "
                                          f"BTC 24h {f['BTC 24h']:+.1f}%)"}
