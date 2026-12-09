"""AK MACD BB [algokid] (owner 2026-11-30: "AK MACD BB too, run it all"). MACD 12/26 with Bollinger Bands (10, 1
stdev) drawn on the MACD line itself; the dots are green while MACD >= upper band, red otherwise.
Setups: "AK 밴드 돌파" long = MACD crosses above the upper band, short = below the lower band;
        "AK 밴드 복귀" long = MACD crosses back above the lower band, short = below the upper band (green -> red).
Part 1: each setup alone on 3m / 5m / 15m / 1h / 4h, long and short, E1 / E2 (as research_bigbeluga_tf.py).
Part 2 (15m): setup + one or two of research_tv.py's conditions (plus AK colour state and band position), found on
the older period, checked on the recent 90 days' halves, with the shuffled luck baseline (seeds 7, 8, 9).
Skipped: AK as a filter on the other setups (needs research_tv's whole 1.6 GB trade cache rebuilt).
Usage: python research_akmacd.py > research_akmacd_out.txt (UTF-8)"""
import glob, os
from itertools import combinations
from multiprocessing import Pool

import numpy as np

import research_many as rm
import tv_indicators as tv


def ak(c):
    m = rm.ema(c, 12) - rm.ema(c, 26)
    mid, sd = tv.sma(m, 10), rm.roll(m, 10, np.std)  # Pine stdev = population, as np.std
    return m, mid + sd, mid - sd


def ak_setups(c):
    m, up, lo = ak(c)
    cu = rm.cross_up
    return {"AK 밴드 돌파": (cu(m, up), cu(lo, m)), "AK 밴드 복귀": (cu(m, lo), cu(up, m))}


# patch research_tv to run only the AK setups (top level, so the spawned pool workers get it too)
_compute = tv.compute


def _compute_ak(x):
    t = _compute(x)
    if "akc" not in t:
        m, up, lo = ak(x["c"])
        t["akc"] = np.where(m >= up, 1.0, -1.0)
        t["akb"] = (m - lo) / np.where(up - lo == 0, np.nan, up - lo) * 100
    return t


tv.compute = _compute_ak
tv.KIND.update(akc="signed", akb="side100")
tv.TREND.add("akc")
tv.setups = lambda x: ak_setups(x["c"])
rm.strategies = lambda x: {}
import research_tv as rt  # noqa: E402  (after the patches: FEATS and TV_NAMES read them)

rt.EXTRA = []
NAMES = list(ak_setups(np.linspace(1, 2, 100)))
HOLD = {"3m": 480, "5m": 288, "15m": 96, "1h": 24, "4h": 30}
fmt = lambda p: f"{p[0]:5}건 승 {p[1]:3.0%} 평균 {p[2]:+.3f}% PF {p[3]:.2f}"


def coin_tf(job):
    path, tf, key = job
    d = rt.json.load(open(path))
    q = np.array((d if key is None else d[key])[:-1], dtype=float)
    if len(q) < 200:
        return np.zeros((0, 6))
    rm.HOLD = HOLD[tf]
    x = {k: q[:, i] for k, i in (("t", 0), ("o", 1), ("h", 2), ("l", 3), ("c", 4))}
    x["atr"] = rm.atr(x["h"], x["l"], x["c"])
    out = []
    with np.errstate(all="ignore"):
        S = ak_setups(x["c"])
    for si, sig in enumerate(S.values()):
        for s in (1, -1):
            idx = np.nonzero(sig[0 if s > 0 else 1] & ~np.isnan(x["atr"]) & (np.arange(len(q)) >= 60))[0]
            for ei in rt.EXITS:
                ex, free = list(rm.EXITS.values())[ei], -1
                for i in idx:
                    if i < free:
                        continue
                    r = rm.settle(x, i, s, ex)
                    if r is None:
                        break
                    out.append((si, s, ei, x["t"][i + 1], x["t"][r[1]], r[0]))
                    free = r[1] + 1
    return np.array(out, dtype=float).reshape(-1, 6)


def halves(T):
    mid = np.median(T[:, 3])
    return T[T[:, 3] < mid], T[T[:, 3] >= mid]


def part1():
    print("=== 1부: AK MACD BB 단독 (조건 없음) ===")
    files = lambda tag: sorted(glob.glob(os.path.join(rm.CACHE, f"*_{tag}.json")))
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        for tf in ("3m", "5m", "15m", "1h", "4h"):
            if tf == "3m":
                a, b = halves(np.concatenate(pool.map(coin_tf, [(p, tf, None) for p in files("3m")])))
                periods = [("앞", a), ("뒤", b)]
            else:
                O = np.concatenate(pool.map(coin_tf, [(p, tf, tf) for p in files("old90")]))
                a, b = halves(np.concatenate(pool.map(coin_tf, [(p, tf, tf) for p in files("90d")])))
                periods = [("이전", O), ("최근앞", a), ("최근뒤", b)]
            print(f"\n----- {tf}봉 -----")
            for si, nm in enumerate(NAMES):
                for s in (1, -1):
                    for ei in rt.EXITS:
                        ps = [rm.stat(T[(T[:, 0] == si) & (T[:, 1] == s) & (T[:, 2] == ei), 5]) for _, T in periods]
                        ok = all(p[0] >= 30 and p[2] > 0 and p[3] >= 1.1 for p in ps)
                        print(f"{'✅' if ok else '  '} {'롱' if s > 0 else '숏'} {nm} / {list(rm.EXITS)[ei]}\n   "
                              + " | ".join(f"{n} {fmt(p)}" for n, p in zip([n for n, _ in periods], ps)), flush=True)


def load(tag):
    path = os.path.join(rm.CACHE, f"many_ak_{tag}.npz")
    if os.path.exists(path):
        return np.load(path)["T"]
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        T = np.concatenate(pool.map(rt.coin, [(p, tag) for p in sorted(glob.glob(os.path.join(rm.CACHE, f"*_{tag}.json")))]))
    np.savez_compressed(path, T=T)
    return T


def search(O, R, seed):
    """-> (tried, survivors); seed None = real recent results, else shuffled inside each setup/side/exit group."""
    rng, mid, out, tried = np.random.default_rng(seed), np.median(R[:, 3]), [], 0
    for si in range(len(NAMES)):
        for s in (1, -1):
            for ei in rt.EXITS:
                mo = (O[:, 0] == si) & (O[:, 1] == s) & (O[:, 2] == ei)
                mr = (R[:, 0] == si) & (R[:, 1] == s) & (R[:, 2] == ei)
                if mo.sum() < 300:
                    continue
                Fo, Fr, no, nr, rr = O[mo, 6:], R[mr, 6:], O[mo, 5], R[mr, 5], R[mr, 3]
                if seed is not None:
                    nr = rng.permutation(nr)
                C = rt.conds(Fo)
                mo_c = [rt.mask(Fo, c) for c in C]
                single = sorted(((rt.stat(no[m])[2], k) for k, m in enumerate(mo_c) if m.sum() >= 150), reverse=True)
                top = [k for _, k in single[:25]]
                for combo in [(k,) for k in top] + list(combinations(top, 2)):
                    if len(combo) == 2 and C[combo[0]][0] == C[combo[1]][0]:
                        continue
                    tried += 1
                    m = np.logical_and.reduce([mo_c[k] for k in combo])
                    po = rt.stat(no[m])
                    if not (po[0] >= 150 and po[2] > 0 and po[3] >= 1.15):
                        continue
                    mR = np.logical_and.reduce([rt.mask(Fr, C[k]) for k in combo])
                    a, b = mR & (rr < mid), mR & (rr >= mid)
                    pa, pb = rt.stat(nr[a]), rt.stat(nr[b])
                    if not all(p[0] >= 40 and p[2] > 0 and p[3] >= 1.1 for p in (pa, pb)):
                        continue
                    rows = R[mr][:, [3, 4, 5]].copy()
                    rows[:, 2] = nr
                    so, sa, sb = rm.one_slot(O[mo][m][:, [3, 4, 5]]), rm.one_slot(rows[a]), rm.one_slot(rows[b])
                    strict = all(p[1] > p[2] for p in (so, sa, sb))
                    top5 = max(np.sort(nr[mR])[-5:].sum() / max(nr[mR].sum(), 1e-9), 0)
                    out.append((min(pa[2], pb[2]), strict, NAMES[si], s, list(rm.EXITS)[ei], [C[k][3] for k in combo],
                                po, pa, pb, so, sa, sb, top5))
    return tried, out


def part2():
    print("\n=== 2부: 15분봉 AK MACD BB + 조건 1~2개 ===")
    O, R = load("old90"), load("90d")
    print(f"이전 기간 거래 {len(O):,}건 / 최근 90일 {len(R):,}건")
    for seed in (7, 8, 9):
        _, f = search(O, R, seed)
        print(f"운 기준 (최근 결과 섞음, seed {seed}): 통과 {len(f)}개, 엄격 통과 {sum(x[1] for x in f)}개")
    tried, f = search(O, R, None)
    print(f"진짜: 시험 {tried:,}개, 통과 {len(f)}개, 엄격 통과 (세 기간 모두 1포지션 합 > MDD) {sum(x[1] for x in f)}개\n")
    for x in sorted(f, key=lambda x: -x[0])[:40]:
        _, strict, nm, s, ex, cs, po, pa, pb, so, sa, sb, top5 = x
        print(f"{'★' if strict else ' '} {'롱' if s > 0 else '숏'} {nm} + {' + '.join(cs)} / {ex}\n"
              f"   이전 {fmt(po)} | 최근앞 {fmt(pa)} | 최근뒤 {fmt(pb)}\n"
              f"   1포지션 합/MDD: 이전 {so[1]:+.0f}%/{so[2]:.0f} | 최근앞 {sa[1]:+.0f}%/{sa[2]:.0f} | 최근뒤 {sb[1]:+.0f}%/{sb[2]:.0f}"
              f" | 최근 상위5건 비중 {top5:.0%}")


if __name__ == "__main__":
    part1()
    part2()
