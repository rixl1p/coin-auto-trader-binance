"""Short-only strategy engine for REAL trades, independent of the long strategies (strategy.py, momentum.py): it hunts
for shorts before or early in a drop, not after one. It runs once per closed 1m candle inside the live bot's scan and
reads the candles the bot already fetched (no extra requests). It only decides; the bot places the short through its
usual path (market order, exchange stop / take-profit, sizing, slots, daily loss limit, loss pause, news blocks).
Timeframes: 1m entry timing, 5m short-term trend, 15m resistance / support (Ichimoku cloud, support), 1h overall trend
and the previous UTC day's pivots. Every state change and every coin's reason for not shorting goes to the log.
Strategies (the trade's label in alerts and trades.csv names the strategy and entry type, so results compare):
 A 일목 구름   15m cloud rejection (rallied into the cloud from below, failed, back under it, Tenkan < Kijun) or a bearish
               Kumo breakout (from above the cloud to below it). Sideways inside the cloud blocks. Thickness and slope
               of the cloud are recorded.
 B 피벗 R2/R3  rejection at the previous day's R2 / R3: wick or red candle at the level, buying fading, CVD falling
               or diverging, back under the level.
 C 조기 붕괴   early signs (RSI/MACD/CVD/volume/lower high/EMA9/VWAP/sell volume/OI/support tests) only register
               PRE_BREAKDOWN; it enters on a support break, a failed retest of it, or a sell surge with a 1m low break.
 D 저항 매물   sellers absorbing at resistance: heavy buying without progress, repeated upper wicks at one price, CVD
               rising while price does not, selling rising near the level. Never the order book alone.
A real short also needs a score of ENTER_SCORE (70, the owner's choice; the spec's "entry review" is 85) or more.
research_short.py, 40 coins x 30 days of 1m candles: no setup ever scored 85; score 70+ was 117 trades, 23% win,
-0.16% a trade after costs, so 70 is a choice, not a tested edge.
A, B and D also need the trigger: a 1m close under the last 5 candles' lows with sell pressure (CVD falling or selling
rising). Every entry: stop at the rejection high / structural invalidation (at least 0.5 ATR15 and 0.3%, at most the
bot's safety stop), take-profit = the live bot's +1.5%, net reward/risk >= 1.5 after fee + slippage, room to the next
support >= 1.5x the stop, and no chasing a coin that already crashed (a failed retest is still allowed).
Score (100): 1m EMA9<EMA20 10, 5m downtrend 10, cloud rejection 10, R2/R3 rejection 15 (both at one zone count once),
RSI bearish divergence 10, CVD falling 15, selling rising 10, ask-heavy book 5, support broken 10, BTC falling 5.
The score is not a probability: only real results (trades.csv) say what works.
Not here (1m candles): the 5/15/30-second checks and the order book (book points, bid exhaustion); those need the
WebSocket feed (realtime.py) and score 0. Size is the bot's usual one, not the spec's 0.25% account risk."""
import logging, time

from indicators import atr, ema, rsi, swings
from learn import _line

TP_PCT = 1.5                   # take-profit the bot uses for these shorts (its usual +1.5%)
COST_PCT = 2 * (0.05 + 0.02)   # taker fee + slippage, both fills
MIN_NET_RR = 1.5
# owner's point (2026-11-28): stops of 0.5 x 15m ATR sat inside normal noise (OP / BIRB / MARSCOIN stopped by one
# spike). research_short_stops.py, score 70+, 30 days / 40 coins: 0.5 ATR + fixed +1.5% -8.4% (26% win, PF 0.75);
# 1.5 ATR + take-profit 2 x stop +15.0% (38% win, PF 1.37, 47 trades). One 30-day period only.
STOP_FLOOR_ATR = 1.5            # the stop sits at least this many 15m ATRs from the entry
TP_R = 2.0                      # None: take profit at TP_PCT; else at TP_R x the stop distance
ENTER_SCORE = 70               # owner's choice (spec: 85+ = entry review, which never happened in 30 days)
NEAR_SCORE = 55                # /watch lists setups that pass every rule but score this much or more (not yet 70)
# owner's request (2026-11-27): more volatile coins. 30-day backtest, score 70+: 24h move < 2% won 16% (-0.27%,
# n 45), 2-4% 24% (-0.20%), 4-8% 37% (+0.11%). Blocked setups are still recorded for learning.
MIN_MOVE24 = 2.0
# Strategies that may enter below ENTER_SCORE. A and B were tried alone on 2026-11-28 and reverted the same day:
# A alone lost 3 of 3 live (scores 10-25, stops 0.5 ATR) and won 26% (-0.11% avg) in the 30-day backtest.
SOLO = ()
# owner's request (2026-11-28, RUNE shorted after the whole drop): skip a short once price is already this many
# 15m ATRs below the last hour's high. research_short.py (30 days, 40 coins): 0-1 ATR -0.04% avg, 3-4 ATR
# -0.22%; score 70+ at 2-3 ATR won 18% (-0.28%). A failed retest is a deliberate late entry and is exempt.
MAX_DROP_ATR = 2.0
COOLDOWN_MIN = 15              # a strategy waits this long before shorting the same coin again
PRE_MIN, BREAK_MIN = 60, 30    # PRE_BREAKDOWN lapses after 60 min; a support break waits 30 min for its retest
EARLY = {"저항 거부 즉시"}      # entries before the drop is confirmed; the rest come after a break
STATE = {}                     # symbol -> {"s": state, "t": since ms, "pre": ms, "support", "broke": (level, ms), "cool"}
OI_CACHE = {}                  # symbol -> (ms, 1h OI % change)
log = logging.getLogger("short")


def cols(rows):
    """REST kline rows -> float columns; tb = taker buy quote volume, qv = quote volume."""
    f = lambda i: [float(r[i]) for r in rows]
    return {"t": [int(r[0]) for r in rows], "o": f(1), "h": f(2), "l": f(3), "c": f(4), "v": f(5), "qv": f(7),
            "tb": f(10)}


def ichimoku(h, l, j):
    """(Tenkan 9, Kijun 26, cloud top, cloud bottom) at bar j; the cloud there was projected 26 bars earlier (span B 52)."""
    mid = lambda n, i: (max(h[i - n + 1:i + 1]) + min(l[i - n + 1:i + 1])) / 2
    a, b = (mid(9, j - 26) + mid(26, j - 26)) / 2, mid(52, j - 26)
    return mid(9, j), mid(26, j), max(a, b), min(a, b)


def pivots(h1):
    """Classic floor pivots from the previous UTC day's high, low and close (1h candles)."""
    day = h1["t"][-1] // 86_400_000
    idx = [i for i, t in enumerate(h1["t"]) if t // 86_400_000 == day - 1]
    H, L, C = max(h1["h"][i] for i in idx), min(h1["l"][i] for i in idx), h1["c"][idx[-1]]
    P = (H + L + C) / 3
    return {"P": P, "R1": 2 * P - L, "R2": P + (H - L), "R3": H + 2 * (P - L), "S1": 2 * P - H, "S2": P - (H - L),
            "S3": L - 2 * (H - P)}


def macd_hist(c):
    m = [a - b for a, b in zip(ema(c, 12)[25:], ema(c, 26)[25:])]
    return [a - b for a, b in zip(m[8:], ema(m, 9)[8:])]


def context(k, btc_move, oi_chg=None):
    """Everything the four strategies and the score read, from closed candles only (no look-ahead)."""
    m1, m5, m15, h1 = (cols(k[tf]) for tf in ("1m", "5m", "15m", "1h"))
    px, a15 = m1["c"][-1], atr(m15["h"], m15["l"], m15["c"])
    sell = [q - b for q, b in zip(m1["qv"], m1["tb"])]  # aggressive sells (quote), from 1m taker volume
    delta = [b - s for b, s in zip(m1["tb"], sell)]      # CVD change per 1m candle
    e9, e20 = ema(m1["c"], 9)[-1], ema(m1["c"], 20)[-1]
    f9, f20 = ema(m5["c"], 9), ema(m5["c"], 20)
    hs = [s for s in swings(m5["h"], m5["l"], 2)[0] if s[0] >= len(m5["c"]) - 40]
    two = hs[-2:] if len(hs) >= 2 else None
    rsi_at = lambda i: rsi(m5["c"][:i + 1], 14)
    hist = macd_hist(m5["c"])
    day = m15["t"][-1] // 86_400_000 * 86_400_000
    today = [i for i, t in enumerate(m15["t"]) if t >= day]
    vv = sum(m15["v"][i] for i in today)
    vwap = sum((m15["h"][i] + m15["l"][i] + m15["c"][i]) / 3 * m15["v"][i] for i in today) / vv if vv else px
    support = min(m15["l"][-13:-1])  # floor of the last 3 hours
    green = lambda a, b: [m5["v"][i] for i in range(a, b) if m5["c"][i] > m5["o"][i]] or [0.0]
    pv = pivots(h1)
    lows15 = [p for _, p in swings(m15["h"], m15["l"], 2)[1]]
    floor24 = min(h1["l"][-24:])
    _, _, top, bot = ichimoku(m15["h"], m15["l"], len(m15["c"]) - 1)
    x = {
        "m1": m1, "m15": m15, "px": px, "a15": a15, "pivots": pv, "support": support, "vwap": vwap,
        "move24": abs(h1["c"][-1] / h1["c"][-25] - 1) * 100,  # last closed 1h vs 24 hours before
        "cloud_top": top, "cloud_bot": bot,
        "e9_down": e9 < e20,
        "down5": f9[-1] < f20[-1] and m5["c"][-1] < f20[-1],
        "cvd_down": sum(delta[-5:]) < 0,
        "sell_up": sum(sell[-3:]) / 3 >= 1.3 * sum(sell[-23:-3]) / 20,
        "sell_surge": sum(sell[-3:]) / 3 >= 2 * sum(sell[-23:-3]) / 20,
        "buy_fading": sum(m1["tb"][-3:]) < sum(m1["tb"][-6:-3]),
        "low_break": px < min(m1["l"][-6:-1]),
        "btc_down": btc_move < 0,
        "rsi_div": bool(two and two[1][1] > two[0][1] and rsi_at(two[1][0]) < rsi_at(two[0][0])),
        "lower_high": bool(two and two[1][1] < two[0][1]),
        "macd_down": hist[-1] < hist[-2] < hist[-3],
        "cvd_vs_price": m1["c"][-1] >= m1["c"][-16] and sum(delta[-15:]) < 0,  # price up or flat, CVD down
        "upvol_down": sum(green(len(m5["c"]) - 6, len(m5["c"]))) < sum(green(len(m5["c"]) - 12, len(m5["c"]) - 6)),
        "ema9_turn": f9[-1] < f9[-2] and f9[-2] >= f9[-3],
        "below_vwap": px < vwap,
        "oi_weak": oi_chg is not None and oi_chg < 0 and h1["c"][-1] > h1["c"][-2],  # rally without new money
        "support_tests": sum(l <= support + 0.25 * a15 for l in m15["l"][-13:-1]) >= 3,
        "crashed": max(m1["h"]) - px > 2.5 * a15 and px < vwap - 2 * a15,
        "hi1h": max(m1["h"][-30:] + m5["h"][-12:]), "hi4h": max(m5["h"][-48:]), "hi24h": max(h1["h"][-24:]),
        "drop30_pct": (max(m1["h"]) / px - 1) * 100,
        # next floor under the price: 15m swing lows, pivot supports, the 24h low
        "next_support": max([p for p in lows15 + [pv["S1"], pv["S2"], pv["S3"], pv["P"], floor24] if p < px * 0.999]
                            or [0.0]),
    }
    x["early_count"] = sum(x[n] for n in ("rsi_div", "macd_down", "cvd_vs_price", "upvol_down", "lower_high",
                                          "ema9_turn", "below_vwap", "sell_up", "oi_weak", "support_tests"))
    x["combo"] = x["cvd_vs_price"] and x["lower_high"] and x["buy_fading"]
    x["near_res"] = (min(abs(x["hi1h"] - lv) for lv in (pv["R2"], pv["R3"], x["hi24h"])) <= 0.5 * a15
                     or 0 <= bot - x["hi1h"] <= 0.5 * a15 or (px < bot <= x["hi1h"]))  # R2/R3, 24h high, cloud
    return x


def ichimoku_setup(x):
    """A: -> (entry type, stop price, extra) or (None, why not)."""
    h, l, c, px, a = x["m15"]["h"], x["m15"]["l"], x["m15"]["c"], x["px"], x["a15"]
    j = len(c) - 1
    cl = {i: ichimoku(h, l, i) for i in range(j - 8, j + 1)}
    tk, kj, top, bot = cl[j]
    mid5 = (cl[j - 5][2] + cl[j - 5][3]) / 2
    x["cloud"] = {"cloud_thick_pct": round((top - bot) / px * 100, 3),
                  "cloud_slope_pct": round(((top + bot) / 2 / mid5 - 1) * 100, 3)}
    if all(cl[i][3] <= c[i] <= cl[i][2] for i in range(j - 3, j + 1)):
        return None, "구름 안 횡보"
    if tk >= kj:
        return None, "전환선이 기준선 위"
    if px >= bot:
        return None, "구름 아래로 내려오지 않음"
    if c[j - 8] > cl[j - 8][2]:  # was above the cloud, now under it
        return ("구름 하향 이탈", max(h[j - 3:]) + 0.1 * a, x["cloud"])
    rallied = any(h[i] >= cl[i][3] for i in range(j - 7, j + 1))
    held = not any(c[i] > cl[i][2] for i in range(j - 7, j + 1))
    if c[j - 8] < cl[j - 8][3] and rallied and held:
        return ("저항 거부 즉시", max(h[j - 7:]) + 0.1 * a, x["cloud"])
    return None, "구름 저항 테스트 없음"


def pivot_setup(x):
    """B: rejection at R2 / R3."""
    m, a, px = x["m15"], x["a15"], x["px"]
    for name in ("R3", "R2"):
        lv = x["pivots"][name]
        bars = [i for i in range(len(m["c"]) - 4, len(m["c"])) if m["h"][i] >= lv - 0.25 * a]
        if not bars:
            continue
        wick = any(m["h"][i] - max(m["o"][i], m["c"][i]) >= 0.5 * (m["h"][i] - m["l"][i]) or m["c"][i] < m["o"][i]
                   for i in bars)
        why = ("윗꼬리/음봉 없음" if not wick else "레벨 아래로 복귀 안 함" if px >= lv
               else "매수 체결 약화 없음" if not x["buy_fading"]
               else "CVD 하락/다이버전스 없음" if not (x["cvd_down"] or x["rsi_div"]) else "")
        if why:
            return None, f"{name} {why}"
        return ("저항 거부 즉시", max(m["h"][i] for i in bars) + 0.1 * a, {"level": name})
    return None, "R2/R3 근처 아님"


def supply_setup(x):
    """D: sellers absorbing buyers at a resistance (cloud bottom, R1-R3, 4h / 24h high)."""
    m1, a, px = x["m1"], x["a15"], x["px"]
    levels = {"구름 하단": x["cloud_bot"], **{n: x["pivots"][n] for n in ("R1", "R2", "R3")}, "4h 고점": x["hi4h"],
              "24h 고점": x["hi24h"]}
    near = [n for n, lv in levels.items() if abs(max(m1["h"][-10:]) - lv) <= 0.5 * a]
    if not near:
        return None, "저항 근처 아님"
    h, l, o, c, qv, tb, v = (m1[k] for k in ("h", "l", "o", "c", "qv", "tb", "v"))
    wicks = [i for i in range(len(c) - 6, len(c)) if h[i] - max(o[i], c[i]) >= 0.4 * (h[i] - l[i] or 1e-12)]
    seen = {
        "매수 많은데 못 오름": sum(tb[-5:]) / (sum(qv[-5:]) or 1) >= 0.55 and sum(v[-5:]) / 5 >= 1.3 * sum(v[-25:-5]) / 20
        and c[-1] - c[-6] <= 0.1 * a,
        "같은 가격 반복 윗꼬리": len(wicks) >= 2 and max(h[i] for i in wicks) - min(h[i] for i in wicks) <= 0.1 * a,
        "CVD 올라도 가격 정체": sum(tb[-6:-1]) * 2 > sum(qv[-6:-1]) and c[-2] <= c[-7],
        "저항에서 매도 증가": x["sell_up"],
    }
    hits = [n for n, ok in seen.items() if ok]
    if len(hits) < 2:
        return None, f"매물 신호 {len(hits)}/4"
    return ("저항 거부 즉시", max(h[-10:]) + 0.1 * a, {"level": near[0], "supply": "+".join(hits)})


def score(x, cloud_rej, pivot_rej):
    """(points, names) per the spec. Cloud and R2/R3 rejection at one zone (within 0.5 ATR15) count once."""
    same = cloud_rej and pivot_rej and min(abs(x["pivots"][n] - c) for n in ("R2", "R3")
                                           for c in (x["cloud_top"], x["cloud_bot"])) <= 0.5 * x["a15"]
    pts = {"1m EMA9<20": 10 * x["e9_down"], "5m 하락 추세": 10 * x["down5"],
           "구름 저항": 10 * (cloud_rej and not same), "R2/R3 거부": 15 * pivot_rej, "RSI 다이버전스": 10 * x["rsi_div"],
           "CVD 하락": 15 * x["cvd_down"], "매도 체결 증가": 10 * x["sell_up"], "매도 호가 우위": 0,  # no book in 1m mode
           "지지선 이탈": 10 * (x["px"] < x["support"]), "BTC 하락": 5 * x["btc_down"]}
    return sum(pts.values()), [n for n, p in pts.items() if p]


def tp_for(stop):
    """Take-profit % for a short with this stop %."""
    return TP_PCT if TP_R is None else round(TP_R * stop, 3)


def plan(x, entry_type, stop_px, max_stop):
    """(stop %, None) when the risk rules allow a short now, else (None, why not)."""
    px = x["px"]
    if x["move24"] < MIN_MOVE24:
        return None, f"변동성 부족: 24시간 {x['move24']:.1f}% < {MIN_MOVE24}%"
    late = (x["hi1h"] - px) / x["a15"]
    if late >= MAX_DROP_ATR and entry_type != "재테스트 실패":
        return None, f"늦음: 1시간 고점에서 이미 ATR {late:.1f}배 하락"
    stop = max((stop_px / px - 1) * 100, STOP_FLOOR_ATR * x["a15"] / px * 100, 0.3)
    if stop > max_stop:
        return None, f"손절 {stop:.2f}%가 청산 안전선 {max_stop}% 밖"
    rr = (tp_for(stop) - COST_PCT) / (stop + COST_PCT)
    if rr < MIN_NET_RR:
        return None, f"순손익비 {rr:.2f} < {MIN_NET_RR}"
    if (px - x["next_support"]) / px * 100 < MIN_NET_RR * stop:
        return None, "다음 지지선이 너무 가까움"
    if x["crashed"] and entry_type != "재테스트 실패":
        return None, "이미 과도하게 하락 (관찰)"
    return round(stop, 3), None


def _to(sym, st, new, why, now):
    if st["s"] != new:
        log.info("SHORT state %s %s -> %s (%s)", sym, st["s"], new, why)
        st["s"], st["t"] = new, now


def scan(sym, k, btc_move, oi_fn=None, now=None):
    """The analysis half of evaluate(), also run by research_short.py so the backtest uses the live rules:
    -> (context, coin state, setups [(strategy, entry type, stop price, extra)], why not per strategy, score,
    score names, now)."""
    now = now or int(time.time() * 1000)
    st = STATE.setdefault(sym, {"s": "IDLE", "t": now, "cool": {}})
    x = context(k, btc_move)
    if oi_fn and x["early_count"] >= 4:  # OI only for real candidates: one request, cached 5 minutes
        if now - OI_CACHE.get(sym, (0, None))[0] > 300_000:
            OI_CACHE[sym] = (now, oi_fn(sym))
        x = context(k, btc_move, OI_CACHE[sym][1])
    px, a = x["px"], x["a15"]
    trig = x["low_break"] and (x["cvd_down"] or x["sell_up"])
    setups, why = [], {}
    # D 저항 매물 retired (owner 2026-11-30 "drop the ones losing lately"): learn_short.json 1,366 records, 30% win
    # and -0.35% in the later half, score 70+ 14% win; supply_setup stays for research_short.py
    for name, fn in (("A 일목 구름", ichimoku_setup), ("B 피벗 R2/R3", pivot_setup)):
        got = fn(x)
        if got[0] is None:
            why[name] = got[1]
        elif not trig and got[0] == "저항 거부 즉시":
            why[name] = "거부 확인, 1분봉 저점 이탈+매도 압력 대기"
            st["rejected"] = now
        else:
            setups.append((name,) + got)
    if x["early_count"] >= 5 or x["combo"]:
        if not st.get("pre"):
            st["pre"], st["support"] = now, x["support"]
    elif st.get("pre") and now - st["pre"] > PRE_MIN * 60_000:
        st["pre"] = None
    if st.get("broke") and now - st["broke"][1] > BREAK_MIN * 60_000:
        st["broke"] = None
    c_name = "C 조기 붕괴"
    if st.get("pre"):
        sup, m1 = st["support"], x["m1"]
        if px < sup - 0.05 * a and m1["c"][-2] >= sup:
            st["broke"] = (sup, now)
            setups.append((c_name, "이탈 직후", sup + 0.5 * a, {"level": "지지선"}))
        elif st.get("broke") and now > st["broke"][1] and m1["h"][-1] >= st["broke"][0] - 0.15 * a and px < st["broke"][0]:
            setups.append((c_name, "재테스트 실패", max(m1["h"][-5:]) + 0.1 * a, {"level": "이탈 지지선"}))
        elif x["sell_surge"] and x["low_break"]:
            setups.append((c_name, "매도 급증+저점 이탈", max(m1["h"][-10:]) + 0.1 * a, {}))
        else:
            why[c_name] = "하락 전조 등록, 지지선 이탈/재테스트 실패/매도 급증 대기"
    else:
        why[c_name] = f"하락 전조 {x['early_count']}/10"
    sc, hits = score(x, any(s[0] == "A 일목 구름" for s in setups), any(s[0] == "B 피벗 R2/R3" for s in setups))
    return x, st, setups, why, sc, hits, now


GATES = (("늦음", "이미 하락 (늦음)"), ("변동성", "변동성 부족"), ("순손익비", "순손익비"), ("지지선", "다음 지지선 가까움"), ("과도", "이미 급락"), ("청산", "손절 너무 넓음"))


def record(sym, learner, x, sc, hits, setup, max_stop, busy, book_fn, now):
    """Learning: every short setup, entered or not, labelled with the cases to compare later (strategy, entry type,
    before / after the drop, score, which risk rule blocked it, BTC, order book, OI). The bot's learner thread settles
    it with the live exits (stop, +1.5%, 24h). Never traded, never announced."""
    name, entry_type, stop_px, extra = setup
    if any(r["sym"] == sym and r.get("strategy") == name and r["res"] is None for r in learner.rows):
        return  # one open record per coin and strategy, like one position
    stop, no = plan(x, entry_type, stop_px, max_stop)
    px = x["px"]
    gate = next((g for key, g in GATES if no and key in no), "점수 미달" if sc < ENTER_SCORE and setup[0] not in SOLO else "통과")
    try:
        ask = book_fn(sym) if book_fn else None  # one order book snapshot: does an ask-heavy book help?
    except Exception:
        ask = None
    oi_t, oi = OI_CACHE.get(sym, (0, None))
    sl = stop or round(max((stop_px / px - 1) * 100, STOP_FLOOR_ATR * x["a15"] / px * 100, 0.3), 3)
    learner.add(sym, {"side": "SHORT", "strategy": name, "tp": tp_for(sl), "hours": 24, "entry_type": entry_type,
                      "sl": sl,
                      "timing": "하락 전" if entry_type in EARLY else "하락 확인 후", "score": sc,
                      "hits": "+".join(hits), "gate": gate, "gate_detail": no or "", "live": gate == "통과" and not busy,
                      "btc_down": x["btc_down"], "ask_share": ask, "oi_chg": oi if now - oi_t < 600_000 else None,
                      "crashed": x["crashed"], "early": x["early_count"], "drop30_pct": round(x["drop30_pct"], 3),
                      "room_pct": round((px - x["next_support"]) / px * 100, 3), **extra}, px, now, gate == "통과")


def evaluate(sym, k, btc_move, max_stop, busy="", oi_fn=None, now=None, learner=None, book_fn=None):
    """One closed 1m candle for one coin: move its short state and return the short to place now
    ({"strategy", "name", "stop_pct", "score", "hits"}) when a setup passes every rule and scores ENTER_SCORE+, else
    None. busy = why the bot cannot open a position now ('' when it can); the short is still returned, for /next.
    The bot calls entered() once the order is in. Logs every state change and why each strategy did not fire.
    With a learner, every setup is also recorded for learning (record())."""
    x, st, setups, why, sc, hits, now = scan(sym, k, btc_move, oi_fn, now)
    a = x["a15"]
    st["near"] = 0  # score of a setup held back only by the score this minute, for /watch
    for setup in setups if learner is not None else ():
        record(sym, learner, x, sc, hits, setup, max_stop, busy, book_fn, now)
    for name, entry_type, stop_px, extra in setups:
        if now < st["cool"].get(name, 0):
            why[name] = "쿨다운"
            continue
        stop, no = plan(x, entry_type, stop_px, max_stop)
        if no:
            why[name] = no
            continue
        if sc < ENTER_SCORE and name not in SOLO:
            why[name] = f"{entry_type} 조건 충족, 점수 {sc} < {ENTER_SCORE}"
            st["near"] = sc
            continue
        ready = {"strategy": f"숏 {name} / {entry_type}", "name": name, "stop_pct": stop, "score": sc,
                 "tp_pct": tp_for(stop),
                 "atr_pct": round(a / x["px"] * 100, 4),  # for the paper 3-ATR take-profit comparison
                 "hits": "+".join(hits), "timing": "하락 전" if entry_type in EARLY else "하락 확인 후", **extra}
        _to(sym, st, "ENTRY_READY", ready["strategy"], now)
        if busy:
            log.info("SHORT %s 진입 조건 충족 (%s점 %s), 주문 안 함: %s", sym, sc, ready["strategy"], busy)
        return ready
    if any(now < t for t in st["cool"].values()):
        _to(sym, st, "COOLDOWN", "진입 후 대기", now)
    elif st.get("broke"):
        retesting = x["m1"]["h"][-1] >= st["broke"][0] - 0.3 * a
        _to(sym, st, "RETEST" if retesting else "BREAKDOWN", "이탈 지지선 " + ("재테스트 중" if retesting else "아래"), now)
    elif now - st.get("rejected", 0) < 120_000:
        _to(sym, st, "RESISTANCE_REJECTION", "저항 거부 확인", now)
    elif st.get("pre"):
        _to(sym, st, "PRE_BREAKDOWN", f"하락 전조 {x['early_count']}/10", now)
    elif x["near_res"]:
        _to(sym, st, "WATCHING", "구름/저항 접근", now)
    else:
        _to(sym, st, "IDLE", "하락 신호 없음", now)
    log.info("SHORT %s [%s] %s점 진입 안 함: %s", sym, st["s"], sc, " | ".join(f"{n[0]} {w}" for n, w in why.items()))
    return None


def report(rows):
    """Telegram /learn: the short learning records split by case. Results use the live exits and a 0.10% fee."""
    done = [r for r in rows if r["res"]]
    head = (f"🔻 숏 학습 (끝난 {len(done)}건, 진행 중 {len(rows) - len(done)}건, 익절 +{TP_PCT}% / 손절 전략별 / 24시간, "
            f"수수료 0.1%, 실거래 기준 {ENTER_SCORE}점)")
    if not done:
        return head + "\n아직 결과가 난 숏 기록이 없어요."
    by = lambda key, val: [r for r in done if r.get(key) == val]
    groups = [("전체", done), ("실거래 조건 통과", by("gate", "통과"))]
    groups += [(n, by("strategy", n)) for n in sorted({r["strategy"] for r in done})]
    groups += [(f"진입 {e}", by("entry_type", e)) for e in sorted({r["entry_type"] for r in done})]
    groups += [(f"{t} 진입", by("timing", t)) for t in ("하락 전", "하락 확인 후")]
    groups += [(f"점수 {lo}~{hi - 1}", [r for r in done if lo <= r["score"] < hi])
               for lo, hi in ((0, 50), (50, 70), (70, 85), (85, 101))]
    groups += [(f"위험 규칙에 막힘: {g}", by("gate", g)) for _, g in GATES]
    groups += [("BTC 15분 하락 중", by("btc_down", True)), ("BTC 하락 아님", by("btc_down", False)),
               ("호가 매도 우위 55%+", [r for r in done if (r.get("ask_share") or 0) >= 0.55]),
               ("호가 매도 55% 미만", [r for r in done if r.get("ask_share") is not None and r["ask_share"] < 0.55]),
               ("OI 1시간 감소", [r for r in done if r.get("oi_chg") is not None and r["oi_chg"] < 0]),
               ("OI 1시간 증가", [r for r in done if r.get("oi_chg") is not None and r["oi_chg"] >= 0])]
    return "\n".join([head] + [_line(n, xs) for n, xs in groups if xs])


def entered(sym, short, now=None):
    """The bot placed this short: the strategy cools down on this coin, the state shows the entry."""
    now = now or int(time.time() * 1000)
    st = STATE[sym]
    st["cool"][short["name"]] = now + COOLDOWN_MIN * 60_000
    _to(sym, st, "SHORT_ENTRY", short["strategy"], now)
    log.info("SHORT entry %s %s stop %.2f%% score %s (%s, %s)", sym, short["strategy"], short["stop_pct"],
             short["score"], short["hits"], short["timing"])
