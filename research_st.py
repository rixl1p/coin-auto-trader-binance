"""Backtests for the owner's Supertrend specs (2026-11-28), with the live functions (supertrend.series,
supertrend_engine.evaluate / exit_now / levels, long_hunter.evaluate) so backtest = live:
A. SUPERTREND engine (short, and the pure-Supertrend long of spec 2) over ATR period x multiplier x timeframe x
   confirmation x exit; signal on a closed candle, entry at the NEXT candle's open, stop first when one candle hits
   both, 0.10% fee + 0.04% slippage per trade + funding paid / received while held, one position per coin.
   Data: history_cache latest 90 days and the 136 days before (208 coins; 5m / 15m / 1h), and the last 30 days of
   1m candles (40 coins) built into 3m / 5m / 15m for the 3-minute comparison.
B. LONG_HUNTER with and without Supertrend (15m, 149-candle windows like live; order book / OI / CVD left out).
C. The live pullback long (research_hold.py's 'now' exits) with and without a 15m Supertrend-up filter.
Metrics: trades, win rate, net % (sum, fixed size per trade), profit factor, net expectancy, avg win / avg loss,
max drawdown, fees / slippage / funding, by BTC market regime.
Usage: python research_st.py [A|B|C] > out.txt   (UTF-8)"""
import glob, json, os, sys, time
from collections import defaultdict
from itertools import product
from multiprocessing import Pool

import numpy as np

import long_hunter
import supertrend as stx
import supertrend_engine as ste
from backtest import get

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache")
FEE, SLIP = 0.10, 0.04
TF_MS = {"3m": 180_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000}
PERIODS, MULTS, CONFIRMS = (7, 10, 14), (2.0, 3.0, 4.0), ("close", "next")
EXITS = {"전환 청산+손절 2ATR": {"stop_atr": 2.0, "trail_atr": None, "tp_r": None, "flip": True},
         "전환 청산+손절 2ATR+추적 2ATR (기본)": {"stop_atr": 2.0, "trail_atr": 2.0, "tp_r": None, "flip": True},
         "손절 2ATR+익절 2R (전환 무시)": {"stop_atr": 2.0, "trail_atr": None, "tp_r": 2.0, "flip": False}}
HOLD_H = 48
DAY = 86_400_000


def funding(sym, start, end):
    path = os.path.join(CACHE, f"funding_{sym}.json")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < DAY / 1000:
        return json.load(open(path))
    out, t = [], start
    while t < end:
        page = get(f"/fapi/v1/fundingRate?symbol={sym}&startTime={t}&limit=1000")
        if not page:
            break
        out += [(int(r["fundingTime"]), float(r["fundingRate"])) for r in page]
        if len(page) < 1000:
            break
        t = page[-1]["fundingTime"] + 1
        time.sleep(0.2)
    json.dump(out, open(path, "w"))
    return out


def candles_from_cache(rows):
    return [(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), 0.0) for r in rows]


def agg(c1, minutes):
    """1m candles (t, o, h, l, c, v, tb) -> complete `minutes` candles."""
    ms, out, cur = minutes * 60_000, [], None
    for t, o, h, l, c, v, tb in c1:
        b = t // ms * ms
        if cur and cur[0] != b:
            if cur[7] == minutes:
                out.append(tuple(cur[:7]))
            cur = None
        if cur is None:
            cur = [b, o, h, l, c, v, tb, 1]
        else:
            cur[2], cur[3], cur[4], cur[5], cur[6], cur[7] = max(cur[2], h), min(cur[3], l), c, cur[5] + v, cur[6] + tb, cur[7] + 1
    return out


def simulate(cands, st, sigs, ex, fund, t0):
    """sigs: [(i, side)] signal candles. Entry at candle i+1's open. Returns [(entry ms, net %, fee+slip, funding,
    win R or None)]."""
    n, out, free = len(cands), [], -1
    tf_ms = cands[1][0] - cands[0][0]
    hold = HOLD_H * 3_600_000 // tf_ms
    ft = [f[0] for f in fund]
    for i, side in sigs:
        e = i + 1
        if e >= n or e <= free or cands[e][0] < t0:
            continue
        s, px, atr = (1 if side == "LONG" else -1), cands[e][1], st[i][0]
        lv = ste.levels(side, px, atr, {"stop_atr": ex["stop_atr"], "trail_atr": ex["trail_atr"], "tp_r": ex["tp_r"],
                                         "max_stop_pct": 4.0})
        if lv is None:
            continue
        stop0, take, trail = lv
        best, exit_px, j = px, None, e
        for j in range(e, n):
            o, h, l, c = cands[j][1:5]
            stop = stop0 if not trail else (max(stop0, best - trail) if s > 0 else min(stop0, best + trail))
            bad, good = (l, h) if s > 0 else (h, l)
            if s * (bad - stop) <= 0:
                exit_px = stop if s * (o - stop) > 0 else o
                break
            if take is not None and s * (good - take) >= 0:
                exit_px = take
                break
            best = good if s * (good - best) > 0 else best
            if ex["flip"] and ste.exit_now(cands, st, side, j):
                if j + 1 < n:
                    j += 1
                    exit_px = cands[j][1]
                break
            if ex.get("slow") and cands[j][0] + tf_ms - cands[e][0] >= ex["slow"][0] * 60_000                     and s * (c / px - 1) * 100 >= ex["slow"][1]:  # in profit but slow: take it (owner's rule)
                exit_px = c
                break
            if j - e >= hold:
                exit_px = c
                break
        if exit_px is None:
            continue
        lo, hi = np.searchsorted(ft, cands[e][0], "right"), np.searchsorted(ft, cands[j][0], "right")
        fnd = sum(-s * r * 100 for _, r in fund[lo:hi])
        net = s * (exit_px / px - 1) * 100 - FEE - SLIP + fnd
        out.append((cands[e][0], net, FEE + SLIP, fnd))
        free = j
    return out


def signals(cands, st, cfg):
    traded, out = {}, []
    for i in range(3, len(cands) - 1):
        sig = ste.evaluate(cands, st, cfg, traded, i)
        if sig:
            traded[sig["trend"]] = True
            out.append((i, sig["side"]))
    return out


def part_a_coin(job):
    sym, data, tfs, t0, fund = job
    res = []
    for tf in tfs:
        cands = data[tf]
        if len(cands) < 300:
            continue
        for per, mult in product(PERIODS, MULTS):
            st = stx.series(cands, per, mult)
            for conf in CONFIRMS:
                cfg = {**ste.DEFAULTS, "short": True, "long": True, "confirmation": conf}
                sigs = signals(cands, st, cfg)
                for side in ("SHORT", "LONG"):
                    ss = [x for x in sigs if x[1] == side]
                    for ename, ex in EXITS.items():
                        for tr in simulate(cands, st, ss, ex, fund, t0):
                            res.append((tf, per, mult, conf, side, ename, sym) + tr)
    return res


def load_set(tag):
    """[(sym, {tf: candles}, tfs, test start, funding)] for 90d / old90 / 1m30."""
    jobs = []
    if tag == "1m30":
        for p in sorted(glob.glob(os.path.join(CACHE, "*_1m_30d.json"))):
            sym = os.path.basename(p).split("_")[0]
            c1 = [(int(r[0]), r[1], r[2], r[3], r[4], r[5], r[5] * (r[6] / r[7] if r[7] else 0.5)) for r in json.load(open(p))]
            data = {"3m": agg(c1, 3), "5m": agg(c1, 5), "15m": agg(c1, 15)}
            jobs.append((sym, data, ("3m", "5m", "15m"), c1[0][0] + 2 * DAY, None))
        return jobs
    for p in sorted(glob.glob(os.path.join(CACHE, f"*_{tag}.json"))):
        sym = os.path.basename(p).split("_")[0]
        d = json.load(open(p))
        data = {tf: candles_from_cache(d.get(tf, [])) for tf in ("5m", "15m", "1h")}
        if not data["5m"]:
            continue
        t0 = data["5m"][0][0] + 3 * DAY  # warm-up
        jobs.append((sym, data, ("5m", "15m", "1h"), t0, None))
    return jobs


def with_funding(jobs):
    end = int(time.time() * 1000)
    start = end - 240 * DAY  # one cached file covers every data set
    return [(s, d, tfs, t0, funding(s, start, end)) for s, d, tfs, t0, _ in jobs]


def metrics(xs):
    """xs: [(t, net, cost, funding)] -> dict."""
    if not xs:
        return None
    xs = sorted(xs)
    a = np.array([x[1] for x in xs])
    win, loss = a[a > 0], a[a <= 0]
    cum = np.concatenate([[0], np.cumsum(a)])
    return {"n": len(a), "win": (a > 0).mean(), "mean": a.mean(), "total": a.sum(),
            "pf": win.sum() / -loss.sum() if loss.sum() < 0 else 99.0,
            "rr": (win.mean() / -loss.mean()) if len(win) and len(loss) and loss.mean() < 0 else 0.0,
            "mdd": (np.maximum.accumulate(cum) - cum).max(), "cost": sum(x[2] for x in xs),
            "fund": sum(x[3] for x in xs)}


def fmt(m, days):
    if not m:
        return "0건"
    return (f"{m['n'] / days:.1f}/일 {m['n']}건 승률 {m['win']:.0%} 기대값 {m['mean']:+.3f}% 순손익 {m['total']:+.1f}% "
            f"PF {m['pf']:.2f} 손익비 {m['rr']:.2f} MDD {m['mdd']:.1f}% 비용 -{m['cost']:.0f}% 펀딩 {m['fund']:+.1f}%")


def regimes():
    """{UTC day: '상승장' / '하락장' / '횡보장'} from BTC daily closes before that day (close vs 50-day average)."""
    closes = {}
    for tag in ("old90", "90d"):
        for r in json.load(open(os.path.join(CACHE, f"BTCUSDT_{tag}.json")))["1h"]:
            closes[r[0] // DAY] = r[4]
    days, out = sorted(closes), {}
    for k in range(55, len(days)):
        cs = [closes[d] for d in days[k - 55:k]]
        sma, sma5 = sum(cs[-50:]) / 50, sum(cs[-55:-5]) / 50
        out[days[k]] = "상승장" if cs[-1] > sma > sma5 else "하락장" if cs[-1] < sma < sma5 else "횡보장"
    return out


def part_a():
    reg = regimes()
    results = {}
    for tag, label in (("90d", "최근90일"), ("old90", "이전136일"), ("1m30", "1분봉30일(40코인)")):
        jobs = with_funding(load_set(tag))
        with Pool(max(1, os.cpu_count() - 1)) as pool:
            rows = [r for part in pool.map(part_a_coin, jobs) for r in part]
        days = (max(r[7] for r in rows) - min(r[7] for r in rows)) / DAY
        by = defaultdict(list)
        for r in rows:
            by[r[:6]].append(r[7:])
        results[label] = (by, days)
    print("A. SUPERTREND 엔진 (신호 확정 다음 캔들 시가 진입, 수수료 0.10%+슬리피지 0.04%+펀딩)\n")
    keys = sorted({k for by, _ in (results["최근90일"], results["이전136일"]) for k in by})
    both = []
    for k in keys:
        m = {p: metrics(results[p][0].get(k, [])) for p in ("최근90일", "이전136일")}
        if all(m[p] and m[p]["total"] > 0 and m[p]["pf"] > 1.1 and m[p]["n"] >= 30 for p in m):
            both.append((k, m))
    print(f"설정 {len(keys)}개 중 최근 90일·이전 136일 모두 흑자(PF>1.1, 30건+): {len(both)}개")
    both.sort(key=lambda x: -min(x[1][p]["total"] / results[p][1] for p in x[1]))
    for k, m in both[:15]:
        print(f"* {k[0]} ATR {k[1]} x{k[2]:g} 확정 {k[3]} {k[4]} | {k[5]}")
        for p in m:
            print(f"    {p:8} {fmt(m[p], results[p][1])}")
    print("\n기본 설정 (ATR 10, x3, 종가 확정, 기본 청산) 시간봉별")
    for side in ("SHORT", "LONG"):
        for tf in ("3m", "5m", "15m", "1h"):
            k = (tf, 10, 3.0, "close", side, "전환 청산+손절 2ATR+추적 2ATR (기본)")
            line = " | ".join(f"{p} {fmt(metrics(by.get(k, [])), d)}" for p, (by, d) in results.items() if by.get(k))
            if line:
                print(f"  {side} {tf:3} | {line}")
    print("\n3분봉 vs 5분봉 vs 15분봉 (같은 40코인 30일, 1분봉으로 만든 캔들), 숏/롱 각 시간봉 최고 설정")
    by30, d30 = results["1분봉30일(40코인)"]
    for side in ("SHORT", "LONG"):
        for tf in ("3m", "5m", "15m"):
            ks = [k for k in by30 if k[0] == tf and k[4] == side]
            if ks:
                best = max(ks, key=lambda k: metrics(by30[k])["total"])
                print(f"  {side} {tf:3} 최고: ATR {best[1]} x{best[2]:g} {best[3]} {best[5]} | {fmt(metrics(by30[best]), d30)}")
    print("\nBTC 장세별 (기본 설정, 5분봉 숏, 두 기간 합)")
    k = ("5m", 10, 3.0, "close", "SHORT", "전환 청산+손절 2ATR+추적 2ATR (기본)")
    rs = defaultdict(list)
    for p in ("최근90일", "이전136일"):
        for x in results[p][0].get(k, []):
            rs[reg.get(x[0] // DAY, "?")].append(x)
    for name, xs in sorted(rs.items()):
        m = metrics(xs)
        print(f"  {name}: {m['n']}건 승률 {m['win']:.0%} 기대값 {m['mean']:+.3f}% 순손익 {m['total']:+.1f}% PF {m['pf']:.2f}")


def part_b_coin(job):
    sym, d, t0, variants = job
    cands = candles_from_cache(d.get("15m", []))
    out = []
    if len(cands) < 300:
        return out
    for vname, cfg in variants.items():
        sigs = []
        for i in range(160, len(cands) - 1):
            w = cands[i - 148:i + 1]
            sig = long_hunter.evaluate(w, stx.series(w, cfg["atr_period"], cfg["multiplier"]), cfg)[0]
            if sig:
                sigs.append((i, "LONG"))
        st = stx.series(cands, cfg["atr_period"], cfg["multiplier"])
        ex = {"stop_atr": cfg["stop_atr"], "trail_atr": cfg["trail_atr"], "tp_r": cfg["tp_r"],
              "flip": cfg["use_supertrend"] and cfg["exit_on_flip"]}
        out += [(vname, sym) + tr for tr in simulate(cands, st, sigs, ex, [], t0)]
    return out


def part_b():
    w = {k: v for k, v in long_hunter.DEFAULTS["weights"].items() if k != "cvd"}  # no taker volume in this cache
    variants = {"LONG HUNTER + SUPERTREND": {**long_hunter.DEFAULTS, "weights": w},
                "LONG HUNTER (SUPERTREND 없이)": {**long_hunter.DEFAULTS, "weights": w, "use_supertrend": False}}
    print("\nB. LONG HUNTER (15분봉, 149캔들 창 = 라이브와 같음, 호가·OI·CVD 제외, 손절 2ATR+추적 2ATR, 펀딩 제외)")
    for tag, label in (("90d", "최근90일"), ("old90", "이전136일")):
        jobs = []
        for p in sorted(glob.glob(os.path.join(CACHE, f"*_{tag}.json"))):
            d = json.load(open(p))
            if d.get("15m"):
                jobs.append((os.path.basename(p).split("_")[0], d, d["15m"][0][0] + 3 * DAY, variants))
        with Pool(max(1, os.cpu_count() - 1)) as pool:
            rows = [r for part in pool.map(part_b_coin, jobs) for r in part]
        days = (max(r[2] for r in rows) - min(r[2] for r in rows)) / DAY if rows else 1
        for v in variants:
            print(f"  {label} {v:28} | {fmt(metrics([r[2:] for r in rows if r[0] == v]), days)}")


def part_c():
    import research_combo as rc
    import research_exits as rx
    import research_pattern
    print("\nC. 기존 눌림 돌파 롱 (실거래 규칙·청산) vs + 15분봉 SUPERTREND(10,3) 상승 필터, 포지션 1개")
    for tag, label, loader in (("90d", "최근90일", lambda: research_pattern.load()), ("old90", "이전136일", rc.old_events)):
        e, F, sp = loader()
        m, w = rc.setup(e, F, sp)
        mk = rc.mask_for(e, F, m, w, rx.NOW, rc.EMA["5m+15m (지금)"], None, "")
        X = np.load(os.path.join(rx.CACHE, f"hold_{tag}.npy"))
        names = list(np.load(os.path.join(rx.CACHE, "grid_events.npz" if tag == "90d" else "old_events.npz"))["names"])
        up = np.zeros(len(e), bool)
        for ci, n in enumerate(names):
            sel = np.nonzero(mk & (e[:, 1] == ci))[0]
            if not len(sel):
                continue
            d = json.load(open(os.path.join(CACHE, f"{n}_{tag}.json")))
            c15 = candles_from_cache(d["15m"][:-1])
            st = stx.series(c15, 10, 3.0)
            ends = np.array([c[0] + 900_000 for c in c15])
            for i in sel:
                j = int(np.searchsorted(ends, e[i, 0], "right")) - 1  # last 15m candle closed by the event
                up[i] = j >= 0 and st[j][2] == 1
        days = (e[:, 0].max() - e[:, 0].min()) / DAY
        longs = mk & (e[:, 2] > 0)
        for name, mask in (("눌림 돌파 롱 (지금)", longs), ("+ 15분봉 SUPERTREND 상승", longs & up),
                           ("+ SUPERTREND 하락 (참고)", longs & ~up)):
            r = rx.one_slot(e, mask, X[:, 0], X[:, 1])
            print(f"  {label} {name:24} | {r['n'] / days:.1f}/일 {r['n']}건 승률 {r['win']:.0%} 기대값 {r['mean']:+.3f}% "
                  f"순손익 {r['total']:+.1f}% MDD {r['mdd']:.1f}%")


STYLE = {"전환 진입 (지금)": {},
         "전환 + 선에서 2.5ATR 이내": {"max_entry_atr": 2.5},
         "전환 + 2.5ATR 이내 + 15분봉 같은 방향": {"max_entry_atr": 2.5, "mtf": True},
         "전환·추세 초반 선 되돌림 + 2.5ATR 이내": {"max_entry_atr": 2.5, "entry": "flip+reconfirm", "reconfirm_atr": 1.0,
                                             "reconfirm_max_bars": 15}}
SLOW = {"청산 기본": None, "+ 수익 중 30분 넘으면 청산": (30, 0.3), "+ 1시간": (60, 0.3), "+ 2시간": (120, 0.3)}


def part_d_coin(job):
    sym, data, tfs, t0, fund = job
    res = []
    c15 = data.get("15m") or []
    d15 = [x[2] for x in stx.series(c15, 10, 3.0)] if c15 else []
    ends15 = [c[0] + 900_000 for c in c15]
    for tf in tfs:
        cands = data[tf]
        if len(cands) < 300:
            continue
        st = stx.series(cands, 10, 3.0)
        tf_ms = TF_MS[tf]
        for sname, over in STYLE.items():
            cfg = {**ste.DEFAULTS, "short": True, "long": True, **{k: v for k, v in over.items() if k != "mtf"}}
            sigs = signals(cands, st, cfg)
            if over.get("mtf"):
                keep = []
                for i, side in sigs:
                    j = np.searchsorted(ends15, cands[i][0] + tf_ms, "right") - 1
                    if j >= 0 and d15[j] == (1 if side == "LONG" else -1):
                        keep.append((i, side))
                sigs = keep
            for side in ("LONG", "SHORT"):
                ss = [x for x in sigs if x[1] == side]
                for xname, slow in SLOW.items():
                    ex = {**EXITS["전환 청산+손절 2ATR+추적 2ATR (기본)"], "slow": slow}
                    for tr in simulate(cands, st, ss, ex, fund, t0):
                        res.append((tf, sname, side, xname, sym) + tr)
    return res


def part_d():
    print("\nD. 주인 매매 방식 반영 (ATR 10, x3, 청산 = 전환+손절 2ATR+추적 2ATR, 수익 중 오래 걸리면 청산 비교)")
    for tag, label in (("1m30", "1분봉30일(40코인)"), ("90d", "최근90일"), ("old90", "이전136일")):
        jobs = with_funding(load_set(tag))
        if tag != "1m30":
            jobs = [(s_, {k: v for k, v in d.items() if k in ("5m", "15m")}, ("5m",), t0, f) for s_, d, _, t0, f in jobs]
        with Pool(max(1, os.cpu_count() - 1)) as pool:
            rows = [r for part in pool.map(part_d_coin, jobs) for r in part]
        days = (max(r[5] for r in rows) - min(r[5] for r in rows)) / DAY
        by = defaultdict(list)
        for r in rows:
            by[r[:4]].append(r[5:])
        print(f"\n[{label}]")
        for k in sorted(by):
            print(f"  {k[0]:3} {k[2]:5} {k[1]:26} {k[3]:20} | {fmt(metrics(by[k]), days)}")


if __name__ == "__main__":
    parts = sys.argv[1:] or ["A", "B", "C"]
    for p in parts:
        {"A": part_a, "B": part_b, "C": part_c, "D": part_d}[p]()
