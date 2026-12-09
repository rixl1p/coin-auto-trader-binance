"""Ideas from the owner's Instagram source (matfinog, hedge-fund manager reels, 2026-12-03), tested on crypto:
1. Intraday hour bias: some UTC hours rise more often than they fall. Real only if the same hours work in both periods.
2. Bounce after a big drop (paper on stocks bouncing after >10% falls, stronger on high volume): long after the
   24h change drops below -X%, hold 24h.
3. Trend vs mean-reversion regime: 'go long after an up bar, short after a down bar, hold one bar' per coin.
   Useful only if a coin's regime in the older period predicts its regime in the recent one.
Data: history_cache 1h candles, 208 coins, older 136 days vs recent 90 days. Cost 0.14% per round trip.
Usage: python research_ig.py > research_ig_out.txt"""
import glob, json, os

import numpy as np

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache")
COST = 0.14
H = 3_600_000


def load():
    out = {}
    for p in sorted(glob.glob(os.path.join(CACHE, "*_90d.json"))):
        sym = os.path.basename(p).split("_")[0]
        old_p = os.path.join(CACHE, f"{sym}_old90.json")
        if not os.path.exists(old_p):
            continue
        new, old = json.load(open(p)).get("1h", [])[:-1], json.load(open(old_p)).get("1h", [])
        if len(new) < 500 or len(old) < 500:
            continue
        rows = {r[0]: r for r in old + new}
        t = np.array(sorted(rows), dtype=np.int64)
        a = np.array([rows[x][1:6] for x in t], dtype=float)
        out[sym] = (t, a, new[0][0])  # times, o h l c v, start of the recent period
    return out


def hour_bias(data):
    print("== 1. 시간대별 1시간봉 평균 수익률 (%, 코인 동일 가중), 비용 0.14%를 넘어야 거래 가능")
    acc = {p: [[] for _ in range(24)] for p in ("old", "new")}
    for t, a, b in data.values():
        r = (a[:, 3] / a[:, 0] - 1) * 100
        hr = (t // H) % 24
        for p, sel in (("old", t < b), ("new", t >= b)):
            for h in range(24):
                acc[p][h].append(r[sel & (hr == h)].mean())
    good = []
    for h in range(24):
        o, n = np.nanmean(acc["old"][h]), np.nanmean(acc["new"][h])
        up_o = np.nanmean([x > 0 for x in acc["old"][h]])
        flag = "same sign" if np.sign(o) == np.sign(n) else ""
        if flag and min(abs(o), abs(n)) > COST:
            good.append(h)
        print(f"  UTC {h:02d}시  이전 {o:+.3f}% (오른 코인 {up_o:.0%})  최근 {n:+.3f}%  {flag}")
    print(f"  비용을 넘는 시간대(두 기간 같은 방향): {good or '없음'}\n")


def drop_bounce(data):
    print("== 2. 24시간 -X% 급락 뒤 롱, 24시간 보유 (같은 코인 겹침 없음)")
    for x in (10, 15, 20):
        for vol_hi in (False, True):
            res = {"old": [], "new": []}
            for t, a, b in data.values():
                c, v = a[:, 3], a[:, 4]
                ch = np.full(len(c), np.nan)
                ch[24:] = (c[24:] / c[:-24] - 1) * 100
                vavg = np.convolve(v, np.ones(24 * 7) / (24 * 7), "full")[:len(v)]
                v24 = np.convolve(v, np.ones(24), "full")[:len(v)] / 24
                i, n = 24 * 7, len(c) - 25
                while i < n:
                    if ch[i] <= -x and (not vol_hi or v24[i] > 2 * vavg[i]):
                        net = (c[i + 24] / c[i] - 1) * 100 - COST
                        res["old" if t[i] < b else "new"].append(net)
                        i += 24
                    else:
                        i += 1
            line = []
            for p in ("old", "new"):
                r = np.array(res[p])
                line.append(f"{'이전' if p == 'old' else '최근'} {len(r):4}건 승률 {np.mean(r > 0) if len(r) else 0:.0%} "
                            f"평균 {r.mean() if len(r) else 0:+.2f}%")
            print(f"  -{x}%{' + 거래량 2배' if vol_hi else '        '} | " + " | ".join(line))
    print()


def regime(data):
    print("== 3. 코인별 추세/역추세 성향 ('오른 봉 다음 롱, 내린 봉 다음 숏' 1시간 보유, 비용 제외 합계)")
    so, sn = [], []
    for t, a, b in data.values():
        r = (a[:, 3] / a[:, 0] - 1) * 100
        f = np.sign(r[:-1]) * r[1:]
        so.append(f[t[1:] < b].sum())
        sn.append(f[t[1:] >= b].sum())
    so, sn = np.array(so), np.array(sn)
    same = np.mean(np.sign(so) == np.sign(sn))
    print(f"  코인 {len(so)}개, 이전·최근 점수 상관 {np.corrcoef(so, sn)[0, 1]:+.2f}, 성향이 유지된 코인 {same:.0%}")
    print(f"  추세형 비율: 이전 {np.mean(so > 0):.0%}, 최근 {np.mean(sn > 0):.0%}")


if __name__ == "__main__":
    d = load()
    print(f"코인 {len(d)}개, 1시간봉\n")
    hour_bias(d)
    drop_bounce(d)
    regime(d)
