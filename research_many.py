"""Owner's request 2026-11-29: build as many long and short algorithms as possible from every indicator / setup the bot,
the research scripts and the Telegram study (tgquant strategies.py / mine.py) know, and keep the ones that hold up.
Signals on closed 15m candles (1h for trend), entry at the next 15m open, settled on the 15m candles after it (stop
first when one candle hits both), 24h limit, 0.14% cost. One trade at a time per coin per strategy. Exits:
  E1 stop 1.5 ATR / take 3 ATR    E2 stop 2 ATR + 2 ATR trailing stop    E3 stop 1 ATR / take 1.5 ATR   (15m ATR14)
Periods: recent 90 days split in two halves, and the older ~100 days (history_cache *_old90.json). A strategy
survives only if the average trade is positive with PF >= 1.1 in all three. Also replayed one position at a time
across all coins (what the live bot can actually take).
Usage: python research_many.py > out.txt   (UTF-8; per-coin results cached in history_cache/many_<tag>.npz)"""
import glob, os, sys
from multiprocessing import Pool

import json
import numpy as np

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache")
COST, HOLD = 0.14, 96
EXITS = {"E1 손절1.5/익절3 ATR": (1.5, 3.0, None), "E2 손절2+추적2 ATR": (2.0, None, 2.0), "E3 손절1/익절1.5 ATR": (1.0, 1.5, None)}


# ---------- indicators (numpy, NaN until warm) ----------
def ema(x, n):
    out, a, v = np.full(len(x), np.nan), 2 / (n + 1), np.nan
    for i, xi in enumerate(x):
        v = xi if np.isnan(v) else v + a * (xi - v)
        out[i] = v if i >= n - 1 else np.nan
    return out


def wilder(x, n):
    out, v = np.full(len(x), np.nan), np.nan
    for i in range(len(x)):
        if i == n:
            v = np.nanmean(x[1:n + 1])
        elif i > n:
            v = (v * (n - 1) + x[i]) / n
        out[i] = v
    return out


def rsi(c, n=14):
    d = np.diff(c, prepend=c[0])
    up, dn = wilder(np.maximum(d, 0), n), wilder(np.maximum(-d, 0), n)
    return 100 - 100 / (1 + up / np.where(dn == 0, 1e-12, dn))


def atr(h, l, c, n=14):
    pc = np.concatenate([[c[0]], c[:-1]])
    return wilder(np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc))), n)


def roll(x, n, fn):
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        w = np.lib.stride_tricks.sliding_window_view(x, n)
        out[n - 1:] = fn(w, axis=1)
    return out


def prev(x, k=1):
    return np.concatenate([np.full(k, np.nan), x[:-k]])


def supertrend_dir(h, l, c, n=10, m=3.0):
    a = atr(h, l, c, n)
    hl2 = (h + l) / 2
    up, dn, d = hl2 - m * a, hl2 + m * a, np.zeros(len(c))
    fu, fd = up.copy(), dn.copy()
    for i in range(1, len(c)):
        if np.isnan(a[i]):
            continue
        fu[i] = max(up[i], fu[i - 1]) if not np.isnan(fu[i - 1]) and c[i - 1] > fu[i - 1] else up[i]
        fd[i] = min(dn[i], fd[i - 1]) if not np.isnan(fd[i - 1]) and c[i - 1] < fd[i - 1] else dn[i]
        d[i] = 1 if c[i] > fd[i - 1] else -1 if c[i] < fu[i - 1] else d[i - 1] or 1
    return d


def adx_di(h, l, c, n=14):
    um, dm = np.diff(h, prepend=h[0]), -np.diff(l, prepend=l[0])
    pdm, mdm = np.where((um > dm) & (um > 0), um, 0.0), np.where((dm > um) & (dm > 0), dm, 0.0)
    a = atr(h, l, c, n)
    pdi, mdi = 100 * wilder(pdm, n) / a, 100 * wilder(mdm, n) / a
    dx = 100 * abs(pdi - mdi) / np.where(pdi + mdi == 0, 1e-12, pdi + mdi)
    return wilder(np.nan_to_num(dx), n), pdi, mdi


# ---------- strategies: name -> fn(x) returning (long bool array, short bool array) ----------
def cross_up(a, b):
    return (a > b) & (prev(a) <= prev(b))


def strategies(x):
    o, h, l, c, v = x["o"], x["h"], x["l"], x["c"], x["v"]
    e9, e21, e50, e100 = x["e9"], x["e21"], x["e50"], x["e100"]
    r, A = x["rsi"], x["atr"]
    bull, bear = c > o, c < o
    body = abs(c - o)
    v20 = roll(prev(v), 20, np.mean)
    hi20, lo20 = roll(prev(h), 20, np.max), roll(prev(l), 20, np.min)
    hi96, lo96 = roll(prev(h), 96, np.max), roll(prev(l), 96, np.min)
    up1h, dn1h = x["up1h"], x["dn1h"]
    S = {}
    # trend pullbacks
    S["EMA 정배열 눌림 (EMA21 터치 후 양봉)"] = ((e9 > e21) & (e21 > e50) & (l <= e21) & (c > e21) & bull,
                                          (e9 < e21) & (e21 < e50) & (h >= e21) & (c < e21) & bear)
    S["1h 상승추세 + 15m RSI 40 회복"] = (up1h & cross_up(r, np.full(len(r), 40.0)),
                                    dn1h & cross_up(np.full(len(r), 60.0), r))
    stoch = (r - roll(r, 14, np.min)) / np.maximum(roll(r, 14, np.max) - roll(r, 14, np.min), 1e-9) * 100
    k = roll(stoch, 3, np.mean)
    S["추세 중 StochRSI 20 상향돌파"] = ((e21 > e50) & (e50 > e100) & cross_up(k, np.full(len(k), 20.0)),
                                   (e21 < e50) & (e50 < e100) & cross_up(np.full(len(k), 80.0), k))
    # VWAP (rolling 24h)
    tp = (h + l + c) / 3
    vwap = roll(tp * v, 96, np.sum) / np.maximum(roll(v, 96, np.sum), 1e-12)
    below4 = roll((prev(c) < prev(vwap)).astype(float), 4, np.min) == 1
    above4 = roll((prev(c) > prev(vwap)).astype(float), 4, np.min) == 1
    S["VWAP 회복 (4봉 아래 후 위로)"] = (below4 & (c > vwap) & (e50 > prev(e50, 4)),
                                  above4 & (c < vwap) & (e50 < prev(e50, 4)))
    # mean reversion
    S["RSI 30/70 되돌림"] = (cross_up(r, np.full(len(r), 30.0)), cross_up(np.full(len(r), 70.0), r))
    m20, sd20 = roll(c, 20, np.mean), roll(c, 20, np.std)
    lb, ub = m20 - 2 * sd20, m20 + 2 * sd20
    S["볼린저 밴드 밖 -> 안으로 복귀"] = ((prev(c) < prev(lb)) & (c > lb), (prev(c) > prev(ub)) & (c < ub))
    move24 = c / prev(c, 96) * 100 - 100
    S["24h 급락/급등 후 RSI 반전"] = ((move24 <= -8) & cross_up(r, np.full(len(r), 25.0)),
                                 (move24 >= 8) & cross_up(np.full(len(r), 75.0), r))
    # divergence
    lowest = l <= roll(l, 20, np.min)
    highest = h >= roll(h, 20, np.max)
    jl = np.array([i - 40 + int(np.argmin(l[i - 40:i - 9])) if i >= 40 else 0 for i in range(len(c))])
    jh = np.array([i - 40 + int(np.argmax(h[i - 40:i - 9])) if i >= 40 else 0 for i in range(len(c))])
    S["RSI 다이버전스 (저점↓ RSI↑)"] = (lowest & (l < l[jl]) & (r > r[jl] + 3) & bull & (np.arange(len(c)) >= 40),
                                   highest & (h > h[jh]) & (r < r[jh] - 3) & bear & (np.arange(len(c)) >= 40))
    # breakouts
    width = (ub - lb) / m20
    sq = prev(width) <= roll(prev(width), 100, lambda w, axis: np.quantile(w, 0.2, axis=axis))
    S["볼린저 스퀴즈 돌파 + 거래량"] = (sq & (c > ub) & (v > 1.5 * v20), sq & (c < lb) & (v > 1.5 * v20))
    S["20봉 돌파 + 거래량 2배"] = ((c > hi20) & (v > 2 * v20), (c < lo20) & (v > 2 * v20))
    S["24h 고점 돌파 (1h 추세 같은 방향)"] = (up1h & (c > hi96) & (prev(c) <= prev(hi96)),
                                     dn1h & (c < lo96) & (prev(c) >= prev(lo96)))
    rng = h - l
    nr7 = prev(rng) <= roll(prev(rng), 7, np.min)
    S["NR7 (좁은 봉) 돌파"] = (nr7 & (c > prev(h)) & (e21 > e50), nr7 & (c < prev(l)) & (e21 < e50))
    S["장대 양봉 추세 지속 (몸통 2 ATR)"] = ((body > 2 * prev(A)) & bull & (c - l > 0.8 * rng) & up1h,
                                     (body > 2 * prev(A)) & bear & (h - c > 0.8 * rng) & dn1h)
    # break and retest (support/resistance flip)
    br_up = (c > hi20) & (prev(c) <= prev(hi20))
    br_dn = (c < lo20) & (prev(c) >= prev(lo20))
    L, Sh = np.zeros(len(c), bool), np.zeros(len(c), bool)
    lvl_u, lvl_d, age_u, age_d = np.nan, np.nan, 99, 99
    for i in range(len(c)):
        age_u, age_d = age_u + 1, age_d + 1
        if 2 <= age_u <= 8 and l[i] <= lvl_u * 1.001 and c[i] > lvl_u and bull[i]:
            L[i], age_u = True, 99
        if 2 <= age_d <= 8 and h[i] >= lvl_d * 0.999 and c[i] < lvl_d and bear[i]:
            Sh[i], age_d = True, 99
        if br_up[i]:
            lvl_u, age_u = hi20[i], 0
        if br_dn[i]:
            lvl_d, age_d = lo20[i], 0
    S["저항 돌파 후 리테스트 지지 / 지지 붕괴 후 리테스트 실패"] = (L, Sh)
    # liquidity sweep / climax
    S["유동성 스윕 (20봉 저점 뚫고 복귀)"] = ((l < lo20) & (c > lo20) & bull, (h > hi20) & (c < hi20) & bear)
    lw, uw = np.minimum(o, c) - l, h - np.maximum(o, c)
    S["거래량 폭발 + 긴 꼬리 반전 (24h 끝)"] = ((v > 3 * v20) & (lw > 2 * body) & (l <= lo96),
                                       (v > 3 * v20) & (uw > 2 * body) & (h >= hi96))
    # momentum indicators
    macd = ema(c, 12) - ema(c, 26)
    S["MACD 0선 돌파 + EMA50 상승"] = (cross_up(macd, np.zeros(len(c))) & (e50 > prev(e50, 4)),
                                   cross_up(np.zeros(len(c)), macd) & (e50 < prev(e50, 4)))
    st = x["st"]
    S["15m Supertrend 전환 + 1h 추세"] = (up1h & (st == 1) & (prev(st) == -1), dn1h & (st == -1) & (prev(st) == 1))
    ten = (roll(h, 9, np.max) + roll(l, 9, np.min)) / 2
    kij = (roll(h, 26, np.max) + roll(l, 26, np.min)) / 2
    sa, sb = prev((ten + kij) / 2, 26), prev((roll(h, 52, np.max) + roll(l, 52, np.min)) / 2, 26)
    top, bot = np.fmax(sa, sb), np.fmin(sa, sb)
    S["일목 구름 위 + 전환선>기준선 교차"] = ((c > top) & cross_up(ten, kij), (c < bot) & cross_up(kij, ten))
    adx, pdi, mdi = x["adx"], x["pdi"], x["mdi"]
    S["ADX 25+ 에서 DI 교차"] = ((adx > 25) & cross_up(pdi, mdi), (adx > 25) & cross_up(mdi, pdi))
    S.update(video_setups(x, macd, r))
    return S


def video_setups(x, macd, r):
    """Setups from YouTube / Instagram strategy videos (owner 2026-12-03), so research_combo2 can pair them with
    its conditions. Same 15m bars, signal at the close."""
    o, h, l, c, v = x["o"], x["h"], x["l"], x["c"], x["v"]
    e50 = x["e50"]
    e12, e26, e45, e150, e200 = (ema(c, n) for n in (12, 26, 45, 150, 200))
    sig = ema(np.nan_to_num(macd), 9)
    m2 = ema(c, 14) - ema(c, 17)
    s2 = ema(np.nan_to_num(m2), 4)
    ll, hh = roll(l, 14, np.min), roll(h, 14, np.max)
    sk = roll(np.nan_to_num((c - ll) / np.maximum(hh - ll, 1e-12) * 100), 3, np.mean)
    sd = roll(np.nan_to_num(sk), 3, np.mean)
    rr = np.nan_to_num(r, nan=50.0)
    srk = roll((rr - roll(rr, 14, np.min)) / np.maximum(roll(rr, 14, np.max) - roll(rr, 14, np.min), 1e-9), 3, np.mean)
    srd = roll(np.nan_to_num(srk), 3, np.mean)
    tp = (h + l + c) / 3
    up_mf = roll(np.where(tp > prev(tp), tp * v, 0.0), 14, np.sum)
    dn_mf = roll(np.where(tp < prev(tp), tp * v, 0.0), 14, np.sum)
    mfi = 100 - 100 / (1 + up_mf / np.maximum(dn_mf, 1e-12))
    hist = macd - sig
    near = lambda b, k: roll(b.astype(float), k, np.max) == 1
    S = {}
    S["[영상] EMA50 눌림 (50>200)"] = ((e50 > e200) & (prev(l) <= prev(e50)) & (c > e50) & (c > o),
                                   (e50 < e200) & (prev(h) >= prev(e50)) & (c < e50) & (c < o))
    S["[영상] EMA45 기울기 + MACD(14,17,4)"] = ((c > e45) & (e45 > prev(e45, 13)) & cross_up(m2, s2),
                                            (c < e45) & (e45 < prev(e45, 13)) & cross_up(s2, m2))
    S["[영상] EMA200 + 12/26 교차 + StochRSI + MACD"] = ((c > e200) & cross_up(e12, e26) & (srk > srd) & (macd > sig),
                                                    (c < e200) & cross_up(e26, e12) & (srk < srd) & (macd < sig))
    S["[영상] MACD 히스토 + MFI 20/80"] = ((hist > 0) & (mfi <= 20), (hist < 0) & (mfi >= 80))
    S["[영상] EMA50/150 + 스토캐스틱 극단 교차 후 EMA50 돌파"] = (
        (e50 > e150) & near(cross_up(sk, sd) & (sk < 20), 10) & (c > e50) & (prev(c) <= prev(e50)),
        (e50 < e150) & near(cross_up(sd, sk) & (sk > 80), 10) & (c < e50) & (prev(c) >= prev(e50)))
    S["[영상] MACD 0선 아래 골든크로스"] = (cross_up(macd, sig) & (macd < 0), cross_up(sig, macd) & (macd > 0))
    # 'IV walls' reels: expected daily range = UTC day open +/- 20-day stdev of daily returns; fade the first test
    day = (x["t"] // 86_400_000).astype(np.int64) if "t" in x else np.zeros(len(c), np.int64)
    first = np.r_[True, day[1:] != day[:-1]]
    dopen = np.maximum.accumulate(np.where(first, np.arange(len(c)), 0))
    dclose_idx = np.nonzero(first)[0][1:] - 1
    dret = np.zeros(len(c))
    if len(dclose_idx) > 1:
        dc = c[dclose_idx]
        r1 = np.r_[np.nan, dc[1:] / dc[:-1] - 1]
        sd20 = np.array([np.nanstd(r1[max(0, k - 20):k]) if k >= 10 else np.nan for k in range(len(r1))])
        k_of_bar = np.searchsorted(dclose_idx, np.arange(len(c)), "left")  # days closed before this bar
        dret = np.where(k_of_bar > 0, sd20[np.clip(k_of_bar - 1, 0, len(sd20) - 1)], np.nan)
    op = o[dopen]
    up_w, dn_w = op * (1 + dret), op * (1 - dret)
    S["[영상] 변동성 벽 되돌림 (일봉 시가 ± 1σ)"] = ((l <= dn_w) & (c > dn_w) & (prev(l) > prev(dn_w)),
                                              (h >= up_w) & (c < up_w) & (prev(h) < prev(up_w)))
    # --- most-mentioned families in the 1,700-video YouTube pull that were not tested yet (2026-12-03)
    tp20 = roll(tp, 20, np.mean)
    md = roll(np.abs(tp - tp20), 20, np.mean)  # approx. mean deviation (vs the current mean)
    cci = (tp - tp20) / np.maximum(0.015 * md, 1e-12)
    S["[영상] CCI ±100 돌파 + EMA200 추세"] = ((c > e200) & cross_up(cci, np.full(len(c), -100.0)),
                                          (c < e200) & cross_up(np.full(len(c), 100.0), cci))
    # fair value gap: 3-candle gap (low[i] > high[i-2]), price comes back into it within 20 candles, closes back out
    gap_up = l > prev(h, 2)
    gap_dn = h < prev(l, 2)
    gu_top, gu_bot = np.where(gap_up, l, np.nan), np.where(gap_up, prev(h, 2), np.nan)
    gd_top, gd_bot = np.where(gap_dn, prev(l, 2), np.nan), np.where(gap_dn, h, np.nan)
    ffill = lambda a: a[np.maximum.accumulate(np.where(~np.isnan(a), np.arange(len(a)), 0))]
    age_u = np.arange(len(c)) - np.maximum.accumulate(np.where(gap_up, np.arange(len(c)), -999))
    age_d = np.arange(len(c)) - np.maximum.accumulate(np.where(gap_dn, np.arange(len(c)), -999))
    ut, ub, dt, db = ffill(gu_top), ffill(gu_bot), ffill(gd_top), ffill(gd_bot)
    S["[영상] FVG 되돌림 (갭 안으로 들어왔다가 반등)"] = (
        (age_u >= 2) & (age_u <= 20) & (l <= ut) & (l >= ub) & (c > ut) & (c > o) & (e50 > e200),
        (age_d >= 2) & (age_d <= 20) & (h >= db) & (h <= dt) & (c < db) & (c < o) & (e50 < e200))
    S["[영상] 장악형 캔들 + EMA200 추세 + 눌림"] = (
        (c > e200) & (prev(c) < prev(o)) & (c > o) & (c > prev(o)) & (o < prev(c)) & (l <= e50 * 1.005),
        (c < e200) & (prev(c) > prev(o)) & (c < o) & (c < prev(o)) & (o > prev(c)) & (h >= e50 * 0.995))
    # Parabolic SAR (0.02 / 0.2) flip with the EMA200 side
    sar, d_, ep, af = np.empty(len(c)), 1, h[0], 0.02
    sar[0] = l[0]
    psar_dir = np.ones(len(c), int)
    for i in range(1, len(c)):
        s_ = sar[i - 1] + af * (ep - sar[i - 1])
        if d_ == 1:
            s_ = min(s_, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < s_:
                d_, s_, ep, af = -1, ep, l[i], 0.02
            elif h[i] > ep:
                ep, af = h[i], min(af + 0.02, 0.2)
        else:
            s_ = max(s_, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > s_:
                d_, s_, ep, af = 1, ep, h[i], 0.02
            elif l[i] < ep:
                ep, af = l[i], min(af + 0.02, 0.2)
        sar[i], psar_dir[i] = s_, d_
    S["[영상] 파라볼릭 SAR 전환 + EMA200"] = ((psar_dir == 1) & (prev(psar_dir) == -1) & (c > e200),
                                         (psar_dir == -1) & (prev(psar_dir) == 1) & (c < e200))
    # Fibonacci: 61.8% retracement of the last 96-candle swing, touched and closed back the trend's way
    hh96, ll96 = roll(prev(h), 96, np.max), roll(prev(l), 96, np.min)
    f_up = hh96 - 0.618 * (hh96 - ll96)
    f_dn = ll96 + 0.618 * (hh96 - ll96)
    S["[영상] 피보나치 61.8% 되돌림 반등"] = ((e50 > e200) & (l <= f_up) & (c > f_up) & (c > o),
                                         (e50 < e200) & (h >= f_dn) & (c < f_dn) & (c < o))
    return S


def settle(x, i, s, ex):
    """Net % and exit bar for a trade decided at bar i's close."""
    sl, tp, tr = ex
    e = i + 1
    if e + 1 >= len(x["c"]):
        return None
    px, a = x["o"][e], x["atr"][i]
    j = slice(e, min(e + HOLD, len(x["c"])))
    hh, ll, cc = x["h"][j], x["l"][j], x["c"][j]
    bad, good = (ll, hh) if s > 0 else (hh, ll)
    stop = px - s * sl * a
    if tr:
        best = np.maximum.accumulate(hh) if s > 0 else np.minimum.accumulate(ll)
        best = np.concatenate([[px], best[:-1]])
        best = np.maximum(best, px) if s > 0 else np.minimum(best, px)
        line = np.maximum(stop, best - tr * a) if s > 0 else np.minimum(stop, best + tr * a)
    else:
        line = np.full(len(cc), stop)
    hit = s * (bad - line) <= 0
    win = s * (good - (px + s * tp * a)) >= 0 if tp else np.zeros(len(cc), bool)
    k_hit = int(np.argmax(hit)) if hit.any() else 10**9
    k_win = int(np.argmax(win)) if win.any() else 10**9
    if k_hit == 10**9 and k_win == 10**9:
        k = len(cc) - 1
        return s * (cc[k] / px - 1) * 100 - COST, e + k
    if k_hit <= k_win:
        fill = line[k_hit]
        o_ = x["o"][e + k_hit]
        fill = o_ if s * (o_ - fill) < 0 else fill  # gapped through the stop
        return s * (fill / px - 1) * 100 - COST, e + k_hit
    return tp * a / px * 100 - COST, e + k_win


def coin(job):
    path, name = job
    d = json.load(open(path))
    q = np.array(d["15m"][:-1], dtype=float)
    if len(q) < 500:
        return name, []
    x = {k: q[:, i] for k, i in (("t", 0), ("o", 1), ("h", 2), ("l", 3), ("c", 4), ("v", 5))}
    c = x["c"]
    for n in (9, 21, 50, 100):
        x[f"e{n}"] = ema(c, n)
    x["rsi"], x["atr"] = rsi(c), atr(x["h"], x["l"], c)
    x["st"] = supertrend_dir(x["h"], x["l"], c)
    x["adx"], x["pdi"], x["mdi"] = adx_di(x["h"], x["l"], c)
    h1 = np.array(d["1h"][:-1], dtype=float)
    c1, e20h, e50h = h1[:, 4], ema(h1[:, 4], 20), ema(h1[:, 4], 50)
    k1 = np.searchsorted(h1[:, 6], q[:, 6], "right") - 1  # last 1h candle closed by this 15m close
    ok = k1 >= 0
    up, dn = (c1 > e50h) & (e20h > e50h), (c1 < e50h) & (e20h < e50h)
    x["up1h"], x["dn1h"] = np.where(ok, up[np.maximum(k1, 0)], False), np.where(ok, dn[np.maximum(k1, 0)], False)
    out = []  # (strategy idx, side, exit idx, t entry, t exit, net)
    with np.errstate(all="ignore"):
        S = strategies(x)
    for si, (nm, (L, Sh)) in enumerate(S.items()):
        for s, sig in ((1, L), (-1, Sh)):
            idx = np.nonzero(np.nan_to_num(sig).astype(bool) & ~np.isnan(x["atr"]) & (np.arange(len(c)) >= 150))[0]
            for ei, ex in enumerate(EXITS.values()):
                free = -1
                for i in idx:
                    if i < free:
                        continue
                    r = settle(x, i, s, ex)
                    if r is None:
                        break
                    out.append((si, s, ei, x["t"][i + 1], x["t"][r[1]], r[0]))
                    free = r[1] + 1
    return name, out


def run(tag):
    path = os.path.join(CACHE, f"many_{tag}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return z["T"], list(z["coins"]), list(z["names"])
    files = sorted(glob.glob(os.path.join(CACHE, f"*_{tag}.json")))
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        res = pool.map(coin, [(p, os.path.basename(p).split("_")[0]) for p in files])
    coins = [n for n, _ in res]
    T = np.array([(*r, ci) for ci, (_, rows) in enumerate(res) for r in rows], dtype=float)
    with np.errstate(all="ignore"):
        names = list(strategies(dummy()).keys())
    np.savez_compressed(path, T=T, coins=np.array(coins), names=np.array(names))
    return T, coins, names


def dummy():
    n = 300
    c = np.linspace(1, 2, n)
    x = {k: c.copy() for k in ("o", "h", "l", "c", "v", "e9", "e21", "e50", "e100", "rsi", "atr", "st", "adx", "pdi", "mdi")}
    x["up1h"] = x["dn1h"] = np.zeros(n, bool)
    return x


def stat(a):
    if len(a) == 0:
        return 0, 0.0, 0.0, 0.0
    pf = a[a > 0].sum() / max(-a[a < 0].sum(), 1e-9)
    return len(a), (a > 0).mean(), a.mean(), pf


def one_slot(rows):
    """rows: (t entry, t exit, net) for one strategy across coins -> trades, total %, max drawdown %."""
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    free, nets = -1, []
    for te, tx, net in rows:
        if te < free:
            continue
        nets.append(net)
        free = tx
    a = np.array(nets)
    cum = np.cumsum(a) if len(a) else np.zeros(1)
    return len(a), a.sum() if len(a) else 0.0, (np.maximum.accumulate(cum) - cum).max()


def main():
    R, coins, names = run("90d")
    O, _, _ = run("old90")
    mid = np.median(R[:, 3])
    days_r, days_o = (R[:, 3].max() - R[:, 3].min()) / 864e5, (O[:, 3].max() - O[:, 3].min()) / 864e5
    print(f"코인 {len(coins)}개, 최근 {days_r:.0f}일 (앞/뒤 절반) + 이전 {days_o:.0f}일, 15분봉 신호, 비용 {COST}%\n")
    rows = []
    for si, nm in enumerate(names):
        for s in (1, -1):
            for ei, ex in enumerate(EXITS):
                mr = (R[:, 0] == si) & (R[:, 1] == s) & (R[:, 2] == ei)
                mo = (O[:, 0] == si) & (O[:, 1] == s) & (O[:, 2] == ei)
                parts = [stat(R[mr & (R[:, 3] < mid), 5]), stat(R[mr & (R[:, 3] >= mid), 5]), stat(O[mo, 5])]
                slot_r, slot_o = one_slot(R[mr][:, [3, 4, 5]]), one_slot(O[mo][:, [3, 4, 5]])
                ok = all(n >= 30 and m > 0 and pf >= 1.1 for n, _, m, pf in parts)
                rows.append((ok, min(p[2] for p in parts), nm, "롱" if s > 0 else "숏", ex, parts, slot_r, slot_o))
    rows.sort(key=lambda r: (not r[0], -r[1]))
    fmt = lambda p: f"{p[0]:5}건 승 {p[1]:3.0%} 평균 {p[2]:+.3f}% PF {p[3]:.2f}"
    for title, sel in (("=== 세 기간 모두 이익 (PF 1.1+) ===", True), ("\n=== 나머지 (가장 나쁜 기간 평균순) ===", False)):
        print(title)
        for ok, worst, nm, side, ex, parts, sr, so in rows:
            if ok != sel:
                continue
            print(f"{side} {nm} / {ex}\n   최근앞 {fmt(parts[0])} | 최근뒤 {fmt(parts[1])} | 이전 {fmt(parts[2])}"
                  f"\n   한 번에 1포지션: 최근 {sr[0]}건 합 {sr[1]:+.1f}% MDD {sr[2]:.1f}% | 이전 {so[0]}건 합 {so[1]:+.1f}% MDD {so[2]:.1f}%")


if __name__ == "__main__":
    if "--coin" in sys.argv:  # quick check on one coin
        p = sys.argv[sys.argv.index("--coin") + 1]
        n, out = coin((p, "x"))
        print(n, len(out))
    else:
        main()
