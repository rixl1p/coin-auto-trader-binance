"""Owner (2026-12-03): "when the market opens the bot stays quiet and only enters near the end; build in-session
triggers" - the market here is the US stock open, 9:30 New York = KST 23:30 (22:30 in US summer time). Tested on 5m candles, 208 coins, older
136 days and recent 90 days (history_cache), signal at a 5m close, entry at the next open, stop first, 0.14% cost:
  ORB    opening range = high/low of the first N minutes after 9:00; first 5m close outside it within 4 hours,
         volume of that candle >= V x its 20-candle average; optional 1h Supertrend agreeing
  MOM    coin moved >= X% in the first hour after the open -> continuation at 10:30 New York
Exits: stop at the far side of the range (ORB) / 1.5 ATR (MOM), take 2R, or a 2 ATR trailing stop; 6h limit.
Kept only when the per-trade mean is positive in both periods and one position at a time is positive in both.
Usage: python research_morning.py > research_morning_out.txt   (UTF-8)"""
import glob, json, os
from multiprocessing import Pool

import numpy as np

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache")
COST, M5, DAY = 0.14, 300_000, 86_400_000


def atr(h, l, c, n=14):
    tr = np.maximum(h - l, np.maximum(abs(h - np.r_[c[0], c[:-1]]), abs(l - np.r_[c[0], c[:-1]])))
    out, v = np.full(len(c), np.nan), np.nan
    for i in range(len(c)):
        v = tr[:n].mean() if i == n - 1 else (v * (n - 1) + tr[i]) / n if i >= n else v
        out[i] = v
    return out


def st_dir_1h(h, l, c, n=10, m=3.0):
    a = atr(h, l, c, n)
    hl2 = (h + l) / 2
    up, dn, d = np.nan, np.nan, np.zeros(len(c), int)
    for i in range(len(c)):
        if np.isnan(a[i]):
            continue
        bu, bd = hl2[i] - m * a[i], hl2[i] + m * a[i]
        up = bu if np.isnan(up) or c[i - 1] < up else max(bu, up)
        dn = bd if np.isnan(dn) or c[i - 1] > dn else min(bd, dn)
        prev = d[i - 1] if i else 1
        d[i] = 1 if (prev == -1 and c[i] > dn) else -1 if (prev == 1 and c[i] < up) else (prev or 1)
    return d


def settle(h, l, c, o, e, s, stop, mode, a):
    px = o[e]
    if s * (px - stop) <= 0:
        return None
    risk = abs(px - stop)
    take = px + s * 2 * risk if mode == "tp2" else None
    best = px
    for j in range(e, min(e + 72, len(c))):
        bad, good = (l[j], h[j]) if s > 0 else (h[j], l[j])
        if s * (bad - stop) <= 0:
            return s * (stop / px - 1) * 100 - COST, j
        if take is not None and s * (good - take) >= 0:
            return s * (take / px - 1) * 100 - COST, j
        if mode == "trail":
            best = good if s * (good - best) > 0 else best
            stop = max(stop * s, (best - s * 2 * a) * s) * s
    j = min(e + 72, len(c)) - 1
    return s * (c[j] / px - 1) * 100 - COST, j


def coin(path):
    sym = os.path.basename(path).split("_")[0]
    new, old = json.load(open(path)), json.load(open(os.path.join(CACHE, f"{sym}_old90.json")))
    out = []
    rows5 = {r[0]: r for r in old.get("5m", []) + new.get("5m", [])[:-1]}
    rows1 = {r[0]: r for r in old.get("1h", []) + new.get("1h", [])[:-1]}
    if len(rows5) < 5000 or len(rows1) < 500:
        return out
    q = np.array([rows5[k][:6] for k in sorted(rows5)], float)
    t, o, h, l, c, v = (q[:, i] for i in range(6))
    A = atr(h, l, c)
    v20 = np.r_[np.nan, np.convolve(v, np.ones(20) / 20, "full")[:len(v) - 1]]
    q1 = np.array([rows1[k][:6] for k in sorted(rows1)], float)
    d1 = st_dir_1h(q1[:, 2], q1[:, 3], q1[:, 4])
    k1 = np.searchsorted(q1[:, 0] + 3_600_000, t + M5, "right") - 1  # last 1h candle closed by this 5m close
    recent_start = new["5m"][0][0]
    from datetime import datetime, timedelta, timezone
    from zoneinfo import ZoneInfo
    ny = ZoneInfo("America/New_York")
    day0 = datetime.fromtimestamp(t[0] / 1000, timezone.utc).date()
    opens = []
    for k in range(int((t[-1] - t[0]) // DAY) + 2):
        d = day0 + timedelta(days=k)
        if d.weekday() < 5:  # US trading days (holidays not removed)
            opens.append(int(datetime(d.year, d.month, d.day, 9, 30, tzinfo=ny).timestamp() * 1000))
    for d0 in opens:
        i0 = np.searchsorted(t, d0)
        if i0 >= len(t) or t[i0] != d0 or i0 < 300 or i0 + 60 >= len(t):
            continue
        per = "new" if d0 >= recent_start else "old"
        # ORB variants
        for N in (15, 30, 60):
            k = N // 5
            top, bot = h[i0:i0 + k].max(), l[i0:i0 + k].min()
            for i in range(i0 + k, i0 + 48):  # 4 hours
                up, dn = c[i] > top, c[i] < bot
                if not (up or dn):
                    continue
                s = 1 if up else -1
                vx = v[i] / v20[i] if v20[i] else 0
                agree = k1[i] >= 0 and d1[k1[i]] == s
                for mode in ("tp2", "trail"):
                    r = settle(h, l, c, o, i + 1, s, bot if s > 0 else top, mode, A[i])
                    if r:
                        out.append((f"ORB {N}분", s, vx, agree, mode, per, t[i + 1], t[r[1]], r[0]))
                break
        # MOM at 10:00 KST
        i1 = i0 + 12
        if i0 - 288 + 12 < 0:
            continue
        mv = (c[i1 - 1] / o[i0] - 1) * 100
        vr = v[i0:i1].sum() / max(v[i0 - 288:i0 - 276].sum(), 1e-12)
        if abs(mv) >= 1.5:
            s = 1 if mv > 0 else -1
            agree = k1[i1 - 1] >= 0 and d1[k1[i1 - 1]] == s
            for mode in ("tp2", "trail"):
                r = settle(h, l, c, o, i1, s, o[i1] - s * 1.5 * A[i1 - 1], mode, A[i1 - 1])
                if r:
                    out.append((f"MOM 1h {abs(mv):.0f}%", s, vr, agree, mode, per, t[i1], t[r[1]], r[0]))
    return out


def one_slot(rows):
    rows = sorted(rows, key=lambda r: r[0])
    free, tot, peak, mdd, n = 0, 0.0, 0.0, 0.0, 0
    for te, tx, net in rows:
        if te < free:
            continue
        free, n = tx, n + 1
        tot += net
        peak = max(peak, tot)
        mdd = max(mdd, peak - tot)
    return n, tot, mdd


def main():
    paths = sorted(glob.glob(os.path.join(CACHE, "*_90d.json")))
    paths = [p for p in paths if os.path.exists(p.replace("_90d", "_old90"))]
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        rows = [r for part in pool.map(coin, paths) for r in part]
    print(f"코인 {len(paths)}개, 미국 장 시작(뉴욕 9:30 = 한국 23:30) 트리거, 수수료 0.14% 포함\n")
    groups = {}
    for name, s, vx, agree, mode, per, te, tx, net in rows:
        base = name.split(" ")[0] + " " + name.split(" ")[1] if name.startswith("ORB") else "MOM 1h 1.5%+"
        if name.startswith("MOM") and float(name.split()[2][:-1]) >= 3:
            groups.setdefault(("MOM 1h 3%+", s, mode, "any", "any"), []).append((per, te, tx, net, vx, agree))
        groups.setdefault((base, s, mode, "any", "any"), []).append((per, te, tx, net, vx, agree))
    res = []
    for (base, s, mode, _, _), v in groups.items():
        for vmin in (0, 1.5, 3):
            for need_agree in (False, True):
                sel = [x for x in v if x[4] >= vmin and (x[5] or not need_agree)]
                st = {}
                for per in ("old", "new"):
                    p = [x for x in sel if x[0] == per]
                    n = np.array([x[3] for x in p])
                    st[per] = (len(n), n.mean() if len(n) else 0, n[n > 0].sum() / max(-n[n < 0].sum(), 1e-9) if len(n) else 0,
                               one_slot([(x[1], x[2], x[3]) for x in p]))
                ok = all(st[p][0] >= 30 and st[p][1] > 0 and st[p][3][1] > 0 for p in st)
                res.append((ok, min(st["old"][1], st["new"][1]), base, s, mode, vmin, need_agree, st))
    res.sort(key=lambda r: (-r[0], -r[1]))
    for ok, _, base, s, mode, vmin, ag, st in res:
        f = lambda x: f"{x[0]:5}건 평균 {x[1]:+.3f}% PF {x[2]:.2f} 1포 {x[3][0]}건 {x[3][1]:+.0f}% MDD {x[3][2]:.0f}%"
        print(f"{'✅' if ok else '  '} {base:12} {'롱' if s > 0 else '숏'} {mode:5} 거래량≥{vmin:<3} {'1h ST 동의' if ag else '          '}"
              f" | 이전 {f(st['old'])} | 최근 {f(st['new'])}")


if __name__ == "__main__":
    main()
