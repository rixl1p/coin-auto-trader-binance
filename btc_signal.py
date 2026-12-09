"""BTC trend-start alerts (owner 2026-11-30: "a signal that tells when a down / up trend starts"). Telegram only,
never trades. The ten signals that passed research_btc_trend.py (found on BTC 2020-23, held on BTC 2024-25.5,
2025.6-now and ETH): DOWN beat the luck baseline (5 real vs 0-2 shuffled), UP did not (5 vs 3-7) - the alert says so.
Pure Python (the server has no numpy); same formulas as research_btc_trend.py, checked in test_bot.py.
Inputs: Binance 1h / 4h klines (closed, with taker-buy volume), ETH 1h, Coinbase BTC-USD 1h closes, funding, F&G."""
import json
import math
import time
import urllib.request

import combo_engine as ce
import tv_engine as te

H, H4, NAN = 3_600_000, 14_400_000, float("nan")
isnan = math.isnan
# name, side, history line (BTC 2020-23 / 2024-25.5 / 2025.6- : share of events that ran 3% the signal's way before
# 1.5% against; every hour's share was 32/33/24% up and 28/29/30% down)
SIGNALS = [
    ("1h Supertrend 상승 전환 + 24h 매수 우위", 1, "37/46/37%"),
    ("4h 파라볼릭 SAR 상승 전환 + 24h 매수 우위 + 코인베이스 프리미엄 +", 1, "42/36/33%"),
    ("4h 파라볼릭 SAR 상승 전환 + 볼밴 좁음 + 이번 봉 매수 우위", 1, "42/58/34%"),
    ("4h 하이킨아시 양전환 + ETH가 BTC보다 약함 + 4h ADX 23 이하", 1, "40/46/29%"),
    ("거래량 2배 + 24h 고점 돌파 + 24h 매수 우위 + 펀딩 낮음", 1, "41/43/38%"),
    ("4h 하이킨아시 음전환 + 코인베이스 프리미엄 - + 4h RSI 40 이하", -1, "44/33/36%"),
    ("코인베이스 프리미엄 음전환 + 한국 새벽 4~9시 + 7일 상승 2% 이하", -1, "31/60/50%"),
    ("코인베이스 프리미엄 음전환 + 4h 구름 위 아님 + 공포탐욕 52 이하", -1, "34/40/52%"),
    ("코인베이스 프리미엄 음전환 + 공포탐욕 39 이하 + 4h 구름 위 아님", -1, "33/38/50%"),
    ("4h 하이킨아시 음전환 + 코인베이스 프리미엄 - + 일봉 추세 하락", -1, "45/31/33%"),
]


def st_dir(h, l, c, n=10, m=3.0):
    """research_many.supertrend_dir."""
    a = ce._atr(h, l, c, n)
    up = [(hi + lo) / 2 - m * x for hi, lo, x in zip(h, l, a)]
    dn = [(hi + lo) / 2 + m * x for hi, lo, x in zip(h, l, a)]
    fu, fd, d = up[:], dn[:], [0] * len(c)
    for i in range(1, len(c)):
        if isnan(a[i]):
            continue
        fu[i] = max(up[i], fu[i - 1]) if not isnan(fu[i - 1]) and c[i - 1] > fu[i - 1] else up[i]
        fd[i] = min(dn[i], fd[i - 1]) if not isnan(fd[i - 1]) and c[i - 1] < fd[i - 1] else dn[i]
        d[i] = 1 if c[i] > fd[i - 1] else -1 if c[i] < fu[i - 1] else d[i - 1] or 1
    return d


def psar(h, l, start=0.02, inc=0.02, mx=0.2):
    """tv_indicators.psar."""
    d, sar, ep, af, up = [0] * len(h), l[0], h[0], start, True
    for i in range(1, len(h)):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < sar:
                up, sar, ep, af = False, ep, l[i], start
            elif h[i] > ep:
                ep, af = h[i], min(af + inc, mx)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > sar:
                up, sar, ep, af = True, ep, h[i], start
            elif l[i] < ep:
                ep, af = l[i], min(af + inc, mx)
        d[i] = 1 if up else -1
    return d


def heikin(o, h, l, c):
    hc = [(a + b + x + y) / 4 for a, b, x, y in zip(o, h, l, c)]
    ho = [(o[0] + c[0]) / 2]
    for i in range(1, len(c)):
        ho.append((ho[-1] + hc[i - 1]) / 2)
    return [1 if a > b else -1 for a, b in zip(hc, ho)]


def cloud(h, l, c):
    """4h close above (+1) / below (-1) / inside (0) the Ichimoku cloud."""
    mid = lambda n, i: (max(h[i - n + 1:i + 1]) + min(l[i - n + 1:i + 1])) / 2 if i >= n - 1 else NAN
    out = [0] * len(c)
    for i in range(len(c)):
        j = i - 26
        if j < 51:
            continue
        a, b = (mid(9, j) + mid(26, j)) / 2, mid(52, j)
        out[i] = 1 if c[i] > max(a, b) else -1 if c[i] < min(a, b) else 0
    return out


def at(times, vals, t):
    """Last value whose time <= t (NaN before the first); times ascending."""
    lo, hi = 0, len(times)
    while lo < hi:
        mid = (lo + hi) // 2
        if times[mid] <= t:
            lo = mid + 1
        else:
            hi = mid
    return vals[lo - 1] if lo else NAN


def compute(k1, k4, eth, cb, fund, fng, last=None):
    """-> one list of fired signal indexes per 1h candle (the last `last` candles only). k1 / k4 / eth: closed Binance
    klines (rows of 11+ fields), cb: [(open ms, close)], fund: [(time ms, rate)], fng: [(day ms, value)], ascending."""
    t = [int(r[0]) for r in k1]
    o, h, l, c, v, tb = ([float(r[j]) for r in k1] for j in (1, 2, 3, 4, 5, 9))
    t4 = [int(r[0]) for r in k4]
    o4, h4, l4, c4 = ([float(r[j]) for r in k4] for j in (1, 2, 3, 4))
    n = len(c)
    st1, e1200 = st_dir(h, l, c), te.ema(c, 1200)
    ps4, ha4, r4, adx4, cl4 = psar(h4, l4), heikin(o4, h4, l4, c4), ce._rsi(c4), ce._adx(h4, l4, c4), cloud(h4, l4, c4)
    ct = [x[0] for x in cb]
    cbp = [(at(ct, [x[1] for x in cb], ti) / ci - 1) * 100 for ti, ci in zip(t, c)]
    cbp = [0.0 if isnan(x) else x for x in cbp]
    cbp6 = [sum(cbp[max(i - 5, 0):i + 1]) / 6 if i >= 5 else NAN for i in range(n)]
    et, ec = [int(r[0]) for r in eth], [float(r[4]) for r in eth]
    ft, fv = [x[0] for x in fund], [x[1] * 100 for x in fund]
    gt, gv = [x[0] for x in fng], [float(x[1]) for x in fng]
    close4, idx4 = [s + H4 for s in t4], list(range(len(t4)))
    k4_of = {}  # 4h index closed by each 1h candle
    for j, s in enumerate(t4):
        k4_of[s + H4 - H] = j
    out = []
    for i in range(max(n - (last or n), 170), n):
        fired = []
        sv = sum(v[i - 23:i + 1])
        d24 = sum(2 * tb[x] - v[x] for x in range(i - 23, i + 1)) / sv if sv else NAN
        close_t = t[i] + H - 1
        k = k4_of.get(t[i])
        last4 = k if k is not None else at(close4, idx4, t[i] + H)  # last 4h candle closed by this hour
        if st1[i] == 1 and st1[i - 1] != 1 and d24 >= 0.0184:
            fired.append(0)
        if k is not None and k > 0:
            ps_up = ps4[k] == 1 and ps4[k - 1] == -1
            if ps_up and d24 >= 0.0184 and cbp6[i] >= 0.0234:
                fired.append(1)
            m20 = sum(c[i - 19:i + 1]) / 20
            sd = (sum((x - m20) ** 2 for x in c[i - 19:i + 1]) / 20) ** 0.5
            if ps_up and 4 * sd / m20 * 100 <= 3.605 and (2 * tb[i] - v[i]) / max(v[i], 1e-12) >= 0.0628:
                fired.append(2)
            e_now, e_24 = at(et, ec, t[i]), at(et, ec, t[i - 24])
            rel = ((e_now / e_24) / (c[i] / c[i - 24]) - 1) * 100
            if ha4[k] == 1 and ha4[k - 1] == -1 and rel <= -0.4294 and adx4[k] <= 23.0549:
                fired.append(3)
        hi24, hi24p = max(h[i - 24:i]), max(h[i - 25:i - 1])
        if c[i] > hi24 and c[i - 1] <= hi24p and v[i] > 2 * sum(v[i - 24:i]) / 24 and d24 >= 0.0184 \
                and at(ft, fv, close_t) <= 0.0021:
            fired.append(4)
        if k is not None and k > 0 and ha4[k] == -1 and ha4[k - 1] == 1 and cbp6[i] <= -0.0288:
            if r4[k] <= 40.4984:
                fired.append(5)
            if c[i] < e1200[i]:
                fired.append(9)
        if cbp6[i] < 0 <= cbp6[i - 1]:
            fg = at(gt, gv, close_t)
            if (t[i] // H) % 24 >= 19 and (c[i] / c[i - 168] - 1) * 100 <= 2.1406:
                fired.append(6)
            if cl4[last4] <= 0 and fg <= 52:
                fired.append(7)
            if fg <= 39 and cl4[last4] <= 0:
                fired.append(8)
        out.append(sorted(fired))
    return out


def get(url):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "coinbot"}), timeout=15))


def klines(sym, tf, n_req=1):
    """Closed Binance klines, n_req x 1500 (oldest first)."""
    rows, end = [], ""
    for _ in range(n_req):
        part = get(f"https://fapi.binance.com/fapi/v1/klines?symbol={sym}&interval={tf}&limit=1500{end}")
        rows = part + rows
        end = f"&endTime={int(part[0][0]) - 1}"
    now = time.time() * 1000
    return [r for r in rows if int(r[6]) < now]


_SENT = {1: 0, -1: 0}


def check():
    """Fired signals on the last closed 1h candle -> Telegram text, or None. 24h quiet per side after an alert."""
    k1 = klines("BTCUSDT", "1h", 2)
    k4 = klines("BTCUSDT", "4h")
    eth = klines("ETHUSDT", "1h")[-200:]
    cb = sorted((int(r[0]) * 1000, float(r[4])) for r in get("https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=3600"))
    fund = [(int(r["fundingTime"]), float(r["fundingRate"])) for r in get("https://fapi.binance.com/fapi/v1/fundingRate?symbol=BTCUSDT&limit=5")]
    fng = sorted((int(r["timestamp"]) * 1000, int(r["value"])) for r in get("https://api.alternative.me/fng/?limit=3")["data"])
    fired = compute(k1, k4, eth, cb, fund, fng, last=1)[-1]
    t = int(k1[-1][0])
    lines = []
    for s in (-1, 1):
        mine = [SIGNALS[j] for j in fired if SIGNALS[j][1] == s]
        if not mine or t - _SENT[s] < 24 * H:
            continue
        _SENT[s] = t
        lines.append(f"{'📉 BTC 하락' if s < 0 else '📈 BTC 상승'} 추세 시작 신호 ({float(k1[-1][4]):,.0f})")
        lines += [f"• {nm}\n  과거 3% 먼저 간 비율 {hist} (평소 {'28/29/30' if s < 0 else '32/33/24'}%)" for nm, _, hist in mine]
        lines.append("  하락 신호는 과거 검증에서 운보다 나았어요." if s < 0
                     else "  ⚠️ 상승 신호는 과거 검증에서 운과 구분이 안 됐어요. 참고만 하세요.")
    return "\n".join(lines) or None
