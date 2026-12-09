"""Does mixing the Pattern Atlas detectors, chart divergence (+ BTC lead-lag, the cloddsbot idea) and our own
price-action checks (patterns.py) raise the live pullback strategy's win rate?
Events: research_grid.py's breakouts (history_cache/grid_events.npz). Baseline = live rules without RSI + the
long-wick filter. Signals use only candles closed before the breakout candle (the bot triggers mid-candle).
The first 60 days pick the signals and the mix; the last 30 days, never used for picking, check them.
Usage: python research_pattern.py > out.txt   (UTF-8)"""
import glob, json, os
from multiprocessing import Pool

import numpy as np

import patterns
import research_grid
from research_grid import CACHE, COLS, LIVE, combo_mask, masks, one_slot, stats
from research_wick import coin_metrics

TFS = {"5m": False, "15m": True, "1h": True}  # timeframe -> look for double bottoms / tops (5m: too few bars live)
_BTC = {}


def coin_features(job):
    ci, path, T, S, btc_path = job
    d = json.load(open(path))
    rows = {tf: d[tf][:-1] for tf in ("5m", "15m", "1h")}
    T5 = np.array([r[6] for r in rows["5m"]])
    t = np.searchsorted(T5, T)  # the breakout candle
    before = T5[np.maximum(t - 1, 0)]  # signals see candles closed by the end of the candle before it
    out = {}
    for tf, dbl in TFS.items():
        Ttf = np.array([r[6] for r in rows[tf]])
        j = np.searchsorted(Ttf, before, side="right") - 1
        for long in (True, False):
            sel = ((S > 0) if long else (S < 0)) & (j >= 0)
            for name, arr in patterns.tf_features(rows[tf], long, dbl).items():
                out.setdefault(f"{tf} {name}", np.zeros(len(T), bool))[sel] = arr[j[sel]]
    if btc_path not in _BTC:
        b = json.load(open(btc_path))["5m"][:-1]
        _BTC[btc_path] = tuple(np.array([r[i] for r in b]) for i in (6, 1, 4))
    TB, OB, CB = _BTC[btc_path]
    tb = np.searchsorted(TB, before, side="right") - 1
    o5, c5 = (np.array([r[i] for r in rows["5m"]]) for i in (1, 4))
    ok = (tb >= 2) & (t >= 3)
    bm = np.where(ok, (CB[tb] / OB[np.maximum(tb - 2, 0)] - 1) * 100, np.nan)  # same 15 min as bot's btc_move
    cm = np.where(ok, (c5[np.maximum(t - 1, 0)] / o5[np.maximum(t - 3, 0)] - 1) * 100, np.nan)
    for x in (0.15, 0.3):
        out[f"btc lead_lag {x}"] = ok & (S * bm >= x) & (S * cm < S * bm)
    out["btc against 0.15"] = ok & (S * bm <= -0.15)
    return ci, out


def group(name):
    return patterns.GROUP.get(name.split()[1], "?")


def load(tag="90d", events="grid_events.npz", cache_name="pattern_features.npz"):
    """Events, per-event signals {name: bool} and the wick metric for the *_{tag}.json candles; computed once,
    cached in cache_name."""
    if events == "grid_events.npz" and not os.path.exists(os.path.join(CACHE, events)):
        research_grid.build()  # refresh_data.py clears derived caches after rolling the data forward
    d = np.load(os.path.join(CACHE, events))
    ev, names = d["ev"], list(d["names"])
    cache = os.path.join(CACHE, cache_name)
    if os.path.exists(cache):
        z = np.load(cache)
        return ev, {k[2:]: z[k] for k in z.files if k.startswith("F:")}, z["spike"]
    paths = {os.path.basename(p).split("_")[0]: p for p in glob.glob(os.path.join(CACHE, f"*_{tag}.json"))}
    btc = os.path.join(CACHE, f"BTCUSDT_{tag}.json")
    idx = {ci: np.nonzero(ev[:, 1] == ci)[0] for ci in range(len(names))}
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        live = [ci for ci in range(len(names)) if len(idx[ci])]  # coins with no data in the window have no events
        res = pool.map(coin_features, [(ci, paths[names[ci]], ev[idx[ci], 0], ev[idx[ci], 2], btc) for ci in live])
        wk = dict(zip(live, pool.map(coin_metrics, [paths[names[ci]] for ci in live])))
    F = {}
    for ci, out in res:
        for k, v in out.items():
            F.setdefault(k, np.zeros(len(ev), bool))[idx[ci]] = v
    spike = np.full(len(ev), np.nan)
    for ci, (_, T15, _, sp) in wk.items():
        j = np.searchsorted(T15, ev[idx[ci], 0], "right") - 1
        spike[idx[ci][j >= 0]] = sp[j[j >= 0]]
    np.savez_compressed(cache, spike=spike, **{f"F:{k}": v for k, v in F.items()})
    return ev, F, spike


def main():
    ev, F, spike = load()
    start, end = ev[:, 0].min(), ev[:, 0].max()
    split = end - 30 * 86_400_000
    days = {"train": (split - start) / 86_400_000, "test": (end - split) / 86_400_000}
    train, test = ev[:, 0] < split, ev[:, 0] >= split
    base = combo_mask(masks(ev), LIVE, len(ev)) & (spike * 96 <= 4.5)
    net = ev[:, len(COLS)]
    win = net > 0

    def ev_stats(mk):
        return mk.sum(), win[mk].mean() if mk.any() else 0, net[mk].mean() if mk.any() else 0

    bn, bw, ba = ev_stats(base & train)
    print(f"baseline (live rules, no RSI, wick filter): train {bn} events win {bw:.1%} avg {ba:+.3f}%")
    tn, tw, ta = ev_stats(base & test)
    print(f"                                             test  {tn} events win {tw:.1%} avg {ta:+.3f}%\n")
    print("signal | train: with n / win / avg (lift) | all breakouts train: win with vs without | test with n / win / avg")
    confirm, veto = [], []
    for k in sorted(F, key=lambda k: (group(k), k)):
        n1, w1, a1 = ev_stats(base & train & F[k])
        aw, an = win[train & F[k]].mean() if (train & F[k]).any() else 0, win[train & ~F[k]].mean()
        n2, w2, a2 = ev_stats(base & test & F[k])
        tag = ""
        if n1 >= 40 and w1 - bw >= 0.03 and a1 > ba and aw > an:
            confirm.append(k)
            tag = "  <- confirm"
        elif n1 >= 40 and w1 - bw <= -0.03 and a1 < ba and aw < an:
            veto.append(k)
            tag = "  <- veto"
        print(f"[{group(k):5}] {k:22} | {n1:5} {w1:5.1%} {a1:+.3f}% ({w1 - bw:+.1%}) | {aw:5.1%} vs {an:5.1%} | "
              f"{n2:4} {w2:5.1%} {a2:+.3f}%{tag}")
    print(f"\nconfirm (picked on train): {confirm}\nveto (picked on train): {veto}\n")
    C = np.array([F[k] for k in confirm]) if confirm else np.zeros((0, len(ev)), bool)
    V = np.array([F[k] for k in veto]) if veto else np.zeros((0, len(ev)), bool)
    nc, nv = C.sum(axis=0), V.sum(axis=0)
    groups_hit = np.zeros(len(ev), int)
    for g in ("atlas", "div", "own"):
        rows_g = [F[k] for k in confirm if group(k) == g]
        if rows_g:
            groups_hit += np.any(rows_g, axis=0)
    schemes = {"baseline": base, "no veto": base & (nv == 0), "1+ confirm": base & (nc >= 1),
               "2+ confirm": base & (nc >= 2), "no veto & 1+ confirm": base & (nv == 0) & (nc >= 1),
               "confirms from 2+ groups": base & (groups_hit >= 2), "score (confirm-veto) >= 1": base & (nc - nv >= 1),
               "score >= 2": base & (nc - nv >= 2)}
    print("one position at a time, chart stop / take-profit 1.5% (live exits)")
    for name, mk in schemes.items():
        line = []
        for period, sel in (("train", train), ("test", test)):
            s = stats(one_slot(ev, mk & sel, 0), days[period])
            line.append(f"{period} {s['per_day']:.1f}/day win {s['win']:.0%} avg {s['mean']:+.3f}% total {s['total']:+.1f}% "
                        f"PF {s['pf']:.2f} MDD {s['mdd']:.1f}%")
        print(f"  {name:26} | " + " | ".join(line))

    # --- stricter pick, still blind to the last 30 days: a signal must move win rate and average the same way, by
    # 2+ points, in BOTH halves of the 60 days (the first pass above let noise through)
    half = start + 30 * 86_400_000
    halves = (train & (ev[:, 0] < half), train & (ev[:, 0] >= half))
    print("\n== stricter pick: same effect in both 30-day halves of the 60 days (n >= 50 each)")
    good, bad = [], []
    for k in sorted(F):
        lifts = []
        for h in halves:
            n1, w1, a1 = ev_stats(base & h & F[k])
            _, w0, a0 = ev_stats(base & h)
            lifts.append((n1, w1 - w0, a1 - a0))
        if all(n >= 50 and dw >= 0.02 and da > 0 for n, dw, da in lifts):
            good.append(k)
        elif all(n >= 50 and dw <= -0.02 and da < 0 for n, dw, da in lifts):
            bad.append(k)
        else:
            continue
        print(f"  {'confirm' if k in good else 'veto':7} [{group(k):5}] {k:20} " +
              " | ".join(f"half {i + 1}: n {n} win {dw:+.1%} avg {da:+.3f}%" for i, (n, dw, da) in enumerate(lifts)))
    G = np.array([F[k] for k in good]) if good else np.zeros((0, len(ev)), bool)
    B = np.array([F[k] for k in bad]) if bad else np.zeros((0, len(ev)), bool)
    strict = {"baseline": base, "no veto": base & ~B.any(axis=0), "all confirms": base & G.all(axis=0),
              "1+ confirm": base & G.any(axis=0), "all confirms & no veto": base & G.all(axis=0) & ~B.any(axis=0)}
    strict.update({f"only {k}": base & F[k] for k in good})
    strict.update({f"without {k}": base & ~F[k] for k in bad})
    for name, mk in strict.items():
        line = []
        for period, sel in (("train", train), ("test", test)):
            s = stats(one_slot(ev, mk & sel, 0), days[period])
            line.append(f"{period} {s['per_day']:.1f}/day win {s['win']:.0%} avg {s['mean']:+.3f}% total {s['total']:+.1f}% "
                        f"PF {s['pf']:.2f} MDD {s['mdd']:.1f}%")
        print(f"  {name:30} | " + " | ".join(line))


if __name__ == "__main__":
    main()
