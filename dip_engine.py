"""btc_dip (owner 2026-12-05, research_btc_dip.py / research_btc_dip2.py): BTC fell 4%+ over the last 4 closed 1h
candles and this alt fell 2%+ less than its beta to BTC says (beta from the last 240 hours of 1h returns) -> long at
the next open, 5% price stop, 12h limit. 5 years of 1h, 195 alts with the delisted ones: one position at a time
+79% / +75% / +30% in 2022-24 / 2024-25 / 2025-26 - but with delisted coins' zero-volume tails removed it is
+21% / +57% / -20%: the latest period loses, so the paper record decides. It buys while BTC is still falling, so the
owner's BTC rule is off for it, paper and live (owner 2026-12-05). Paper only until the owner switches it.
Pure Python (the server has no numpy)."""
import engines

NAME, H = "btc_dip", 3_600_000
BTC_DROP, LAG, WIN, STOP_PCT = 4.0, 2.0, 240, 5.0
# levels() puts the stop at stop_atr x atr: atr = 5% of price with stop_atr 1 gives the fixed 5% stop
engines.register(NAME, {"mode": "paper", "timeframe": "1h", "atr_period": 14, "multiplier": 0, "stop_atr": 1.0,
                        "tp_r": None, "trail_atr": None, "max_stop_pct": 100.0, "hold_hours": 12,
                        "max_notional_usdt": 50, "cost_pct": 0.14, "max_paper_open": 30, "exit_on_flip": False,
                        "btc_rule": False})


def signal(coin_1h, btc_1h, now_ms):
    """coin_1h / btc_1h: closed 1h klines, oldest first. A signal only in the first 10 minutes after the last candle
    closed (the research enters at the next open)."""
    if not coin_1h or not btc_1h:
        return None
    t = int(coin_1h[-1][0])
    if int(btc_1h[-1][0]) != t or not 0 <= now_ms - (t + H) < 600_000:
        return None
    a = {int(r[0]): float(r[4]) for r in coin_1h}
    b = {int(r[0]): float(r[4]) for r in btc_1h}
    if any(t - k * H not in a or t - k * H not in b for k in (0, 4)):
        return None
    xs, ys = [], []
    for k in range(WIN):
        u = t - k * H
        if u in a and u - H in a and u in b and u - H in b:
            xs.append(b[u] / b[u - H] - 1)
            ys.append(a[u] / a[u - H] - 1)
    if len(xs) < WIN * 0.8:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    var = sum((x - mx) ** 2 for x in xs)
    if not var:
        return None
    beta = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var
    b4 = (b[t] / b[t - 4 * H] - 1) * 100
    a4 = (a[t] / a[t - 4 * H] - 1) * 100
    lag = a4 - beta * b4
    if -b4 < BTC_DROP or lag < LAG:
        return None
    c = a[t]
    return {"side": "LONG", "signal_t": t, "close": c, "atr": c * STOP_PCT / 100, "trend": str(t), "entry_type": "BTC 급락",
            "reason": f"BTC 4h {b4:+.1f}%, 알트 {a4:+.1f}% (베타 {beta:.2f}면 {beta * b4:+.1f}%) -> {lag:.1f}%p 덜 빠짐"}
