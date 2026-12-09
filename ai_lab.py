"""Strategy lab (AUTONOMY_PLAN.md phase 4): the fixed judge of AI-written strategies. The AI that writes a strategy
never grades it; this code does, the same way for every lane:
  data      15m candles of a fixed universe (40 liquid USDT perpetuals listed 300+ days) for the last 240 days, BTC too
  run       the strategy file runs in a separate process (ai_guard-checked, memory / CPU limited), coin by coin
  causal    signals on cut histories must equal the full-history signals before the cut (no peeking ahead)
  trades    entry at the next open, ATR14 exits from the file's EXIT (stop first, gaps at the open), 0.14% cost,
            one position per coin at a time
  periods   FIND = first 60% of the time (the writer sees only this), CHECK A / B = next 20% / last 20%
  luck      200 random-entry draws with the same coins, sides, counts and exits per period
  pass      FIND 100+ trades, CHECK A and B 40+ each; mean > 0 and PF >= 1.1 in all three; mean above 95% of the
            random draws in FIND and above 90% in both CHECKs
Usage: python ai_lab.py find <strategy.py>    (FIND period only, for the writer)
       python ai_lab.py full <strategy.py>    (everything, JSON)
       python ai_lab.py update                (refresh the candle cache)"""
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
import urllib.request

import ai_db
import ai_guard

HIST = os.environ.get("AI_HIST", os.path.join(os.path.dirname(ai_db.DB), "hist15"))
DAYS, N_COINS, M15 = 240, 40, 900_000
COST, DRAWS, WARM, POOL = 0.14, 200, 300, 300  # POOL: simulated random entries per coin, side, period
ANCHORS = 8  # causal check: cuts right after this many random signal candles per coin
FIND, CHECK_A = 0.6, 0.8
GATE = {"find_n": 100, "check_n": 40, "pf": 1.1, "find_rank": 0.95, "check_rank": 0.90}
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------- candle cache ----------
def _get(path):
    return json.load(urllib.request.urlopen(urllib.request.Request(f"https://fapi.binance.com{path}",
                                                                   headers={"User-Agent": "coinai"}), timeout=20))


def universe():
    path = os.path.join(HIST, "universe.json")
    if os.path.exists(path):
        return json.load(open(path))
    info = _get("/fapi/v1/exchangeInfo")["symbols"]
    old = {s["symbol"] for s in info if s.get("contractType") == "PERPETUAL" and s.get("status") == "TRADING"
           and s.get("underlyingType") == "COIN"  # no stock / commodity contracts (owner 2026-12-05)
           and s["symbol"].endswith("USDT") and s["symbol"].isascii()
           and s.get("onboardDate", 0) < time.time() * 1000 - 300 * 86_400_000}
    tick = sorted((t for t in _get("/fapi/v1/ticker/24hr") if t["symbol"] in old), key=lambda t: -float(t["quoteVolume"]))
    coins = [t["symbol"] for t in tick if t["symbol"] not in ("USDCUSDT", "FDUSDUSDT")][:N_COINS]
    if "BTCUSDT" not in coins:
        coins = ["BTCUSDT"] + coins[:-1]
    os.makedirs(HIST, exist_ok=True)
    json.dump(coins, open(path, "w"))
    return coins


def update(sleep=1.5):  # ~200 weight a minute: the bot shares this IP's 2400
    """Fetch new closed 15m candles for every coin (first run: DAYS of history). -> coins updated."""
    os.makedirs(HIST, exist_ok=True)
    now = int(time.time() * 1000)
    for sym in universe():
        path = os.path.join(HIST, f"{sym}.json")
        rows = json.load(open(path)) if os.path.exists(path) else []
        start = int(rows[-1][0]) + M15 if rows else now - DAYS * 86_400_000
        while start < now - M15:
            part = ai_db.klines(sym, "15m", 1000, start=start)  # 1000 = weight 5 (1500 costs 10)
            if not part:
                break
            rows += [[int(r[0])] + [float(x) for x in r[1:6]] for r in part]
            start = int(part[-1][0]) + M15
            time.sleep(sleep)
        rows = rows[-(DAYS * 96):]
        with open(path + ".tmp", "w") as fh:
            json.dump(rows, fh, separators=(",", ":"))
        os.replace(path + ".tmp", path)
    return len(universe())


# ---------- running a strategy file in its own process ----------
def _limit():
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (900 * 2 ** 20, 900 * 2 ** 20))
        resource.setrlimit(resource.RLIMIT_CPU, (1200, 1200))
    except (ImportError, ValueError, OSError):
        pass


def worker(strategy_path, paths, cuts):
    """Child process: for each coin file print one JSON line {sym, sig: [[i, side], ...], cut: {len: [[i, side]]}}."""
    import importlib.util
    sys.path.insert(0, HERE)
    spec = importlib.util.spec_from_file_location("strategy_under_test", strategy_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    btc = {int(r[0]): r[4] for r in json.load(open(os.path.join(os.path.dirname(paths[0]), "BTCUSDT.json")))}
    for path in paths:
        rows = json.load(open(path))
        c = {k: [r[j] for r in rows] for j, k in enumerate("tohlcv")}
        c["btc"] = [btc.get(int(t), float("nan")) for t in c["t"]]
        out = lambda cc: [[i, s] for i, s in enumerate(mod.signals(cc)) if s in ("LONG", "SHORT")]
        full = out(c)
        # history cut at fixed points, and right after signal candles: a signal that needs later candles vanishes
        anchors = [i + 1 for i, _ in random.Random(len(rows)).sample(full, min(ANCHORS, len(full)))]
        cut = {}
        for m in sorted({int(len(rows) * n) for n in cuts} | set(anchors)) if len(rows) > 1000 else []:
            if m > WARM:
                cut[m] = out({k: v[:m] for k, v in c.items()})
        print(json.dumps({"sym": os.path.basename(path)[:-5], "n": len(rows), "sig": full, "cut": cut}), flush=True)


def run_signals(strategy_path, coins, cuts=(0.5, 0.8, 0.95), timeout=1500, hist=None):
    """-> {sym: {"n", "sig", "cut"}} from a child process, or raises RuntimeError with the reason."""
    src = open(strategy_path, encoding="utf-8").read()
    why = ai_guard.check(src)
    if why:
        raise RuntimeError(f"코드 검사 탈락: {why}")
    paths = [os.path.join(hist or HIST, f"{s}.json") for s in coins]
    strategy_path = os.path.abspath(strategy_path)  # the child runs in a temp dir
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "_worker", strategy_path, json.dumps(cuts)] + paths,
                       capture_output=True, text=True, timeout=timeout, preexec_fn=_limit if os.name == "posix" else None,
                       cwd=tempfile.gettempdir())
    if p.returncode:
        raise RuntimeError(f"전략 실행 오류: {p.stderr.strip()[-600:]}")
    return {r["sym"]: r for r in map(json.loads, p.stdout.splitlines())}


# ---------- trades ----------
def atr14(h, l, c):
    out, v = [float("nan")] * len(c), float("nan")
    for i in range(1, len(c)):
        tr = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        if i == 14:
            v = sum(max(h[j] - l[j], abs(h[j] - c[j - 1]), abs(l[j] - c[j - 1])) for j in range(1, 15)) / 14
        elif i > 14:
            v = (v * 13 + tr) / 14
        out[i] = v
    return out


def trade(o, h, l, c, i, side, a, ex):
    """Entry at o[i+1] after signal candle i -> (net %, exit index)."""
    s, e = (1 if side == "LONG" else -1), i + 1
    px = o[e]
    stop = px - s * ex["stop_atr"] * a
    take = px + s * ex["tp_r"] * ex["stop_atr"] * a if ex.get("tp_r") else None
    trail = ex["trail_atr"] * a if ex.get("trail_atr") else None
    best, last = px, e
    end = min(len(c), e + int(ex["hold_hours"] * 4))
    for k in range(e, end):
        line = stop if trail is None else (max if s > 0 else min)(stop, best - s * trail)
        bad, good = (l[k], h[k]) if s > 0 else (h[k], l[k])
        if s * (bad - line) <= 0:
            fill = line if s * (o[k] - line) > 0 else o[k]
            return s * (fill / px - 1) * 100 - COST, k
        if take is not None and s * (good - take) >= 0:
            return s * (take / px - 1) * 100 - COST, k
        if s * (good - best) > 0:
            best = good
        last = k
    return s * (c[last] / px - 1) * 100 - COST, last


def stats(xs):
    n = len(xs)
    if not n:
        return {"n": 0, "win": 0, "mean": 0, "pf": 0, "sum": 0, "top5": 0}
    pos, neg = sum(x for x in xs if x > 0), -sum(x for x in xs if x < 0)
    total = sum(xs)
    return {"n": n, "win": round(sum(x > 0 for x in xs) / n, 3), "mean": round(total / n, 4),
            "pf": round(pos / neg, 3) if neg else 99.0, "sum": round(total, 2),
            "top5": round(sum(sorted(xs)[-5:]) / total, 2) if total > 0 else None}


def evaluate(strategy_path, periods=("find", "a", "b"), coins=None, draws=DRAWS, seed=11):
    """Full judgement -> dict (see the module docstring)."""
    src = open(strategy_path, encoding="utf-8").read()
    meta = ai_guard.meta(src)
    coins = coins or universe()
    sigs = run_signals(strategy_path, coins)
    causal = []
    for sym, r in sigs.items():
        full = {i: s for i, s in r["sig"]}
        for m, part in r["cut"].items():
            if {i: s for i, s in part if i < int(m)} != {i: s for i, s in full.items() if i < int(m)}:
                causal.append(f"{sym} {m}")
    btc = json.load(open(os.path.join(HIST, "BTCUSDT.json")))
    t0, t_end = btc[WARM][0], btc[-1][0]
    del btc
    cut1, cut2 = t0 + (t_end - t0) * FIND, t0 + (t_end - t0) * CHECK_A
    which = lambda t: "find" if t < cut1 else "a" if t < cut2 else "b"
    allowed = ("LONG", "SHORT") if meta["SIDE"] == "BOTH" else (meta["SIDE"],)
    real = {p: [] for p in periods}
    by_side = {p: {"LONG": [], "SHORT": []} for p in periods}
    rng = random.Random(seed)
    rand_sum = {p: [0.0] * draws for p in periods}
    for sym in coins:
        rows = json.load(open(os.path.join(HIST, f"{sym}.json")))
        t, o, h, l, c = ([r[j] for r in rows] for j in range(5))
        a = atr14(h, l, c)
        free, counts = -1, {}
        for i, side in sigs[sym]["sig"]:
            if side not in allowed or i < WARM or i >= len(c) - 2 or i <= free or not a[i] == a[i]:
                continue
            net, k = trade(o, h, l, c, i, side, a[i], meta["EXIT"])
            p = which(t[i])
            if p in real:
                real[p].append(net)
                by_side[p][side].append(net)
                counts[(p, side)] = counts.get((p, side), 0) + 1
            free = k
        for (p, side), n in counts.items():  # the luck baseline: same coin, side, count and period, random times
            idx = [i for i in range(WARM, len(c) - 2) if which(t[i]) == p and a[i] == a[i]]
            pool = [trade(o, h, l, c, i, side, a[i], meta["EXIT"])[0] for i in rng.sample(idx, min(POOL, len(idx)))]
            for d in range(draws):  # each draw: n random entries from the pool of simulated random entries
                pick = rng.sample(pool, n) if n <= len(pool) else [rng.choice(pool) for _ in range(n)]
                rand_sum[p][d] += sum(pick)
    out = {"name": meta["NAME"], "lane": meta["LANE"], "side": meta["SIDE"], "exit": meta["EXIT"],
           "causal_errors": causal[:5], "periods": {}}
    for p in periods:
        s = stats(real[p])
        means = sorted(x / s["n"] for x in rand_sum[p]) if s["n"] else []
        s["luck_rank"] = round(sum(m < s["mean"] for m in means) / len(means), 3) if means else 0
        s["luck_median"] = round(means[len(means) // 2], 4) if means else 0
        s["long"], s["short"] = stats(by_side[p]["LONG"]), stats(by_side[p]["SHORT"])
        out["periods"][p] = s
    out["passed"], out["why"] = verdict(out)
    return out


def verdict(r):
    if r["causal_errors"]:
        return False, f"미래 데이터를 봄 ({', '.join(r['causal_errors'][:2])})"
    ps = r["periods"]
    for p, need, rank in (("find", GATE["find_n"], GATE["find_rank"]), ("a", GATE["check_n"], GATE["check_rank"]),
                          ("b", GATE["check_n"], GATE["check_rank"])):
        if p not in ps:
            return False, "탐색 기간 기준은 충족 (검증 기간은 따로 평가)"
        s = ps[p]
        label = {"find": "탐색 기간", "a": "검증 A", "b": "검증 B"}[p]
        if s["n"] < need:
            return False, f"{label} 거래 {s['n']}건 < {need}"
        if s["mean"] <= 0 or s["pf"] < GATE["pf"]:
            return False, f"{label} 평균 {s['mean']:+.3f}% PF {s['pf']}"
        if s["luck_rank"] < rank:
            return False, f"{label} 무작위 진입보다 나은 정도 {s['luck_rank']:.0%} < {rank:.0%}"
    return True, "통과"


def describe(r, periods=("find", "a", "b")):
    names = {"find": "탐색", "a": "검증A", "b": "검증B"}
    lines = [f"{r['name']} (레인 {r['lane']}, {r['side']}, 청산 {json.dumps(r['exit'])})"]
    if r["causal_errors"]:
        lines.append(f"미래 데이터 사용 의심: {', '.join(r['causal_errors'])}")
    for p in periods:
        s = r["periods"][p]
        lines.append(f"{names[p]}: {s['n']}건 승률 {s['win']:.0%} 평균 {s['mean']:+.3f}% PF {s['pf']} 합 {s['sum']:+.1f}% "
                     f"무작위보다 나음 {s['luck_rank']:.0%} (무작위 중앙 {s['luck_median']:+.3f}%) 상위5건 비중 {s['top5']}"
                     f" | 롱 {s['long']['n']}건 {s['long']['mean']:+.3f}% 숏 {s['short']['n']}건 {s['short']['mean']:+.3f}%")
    if "passed" in r:
        lines.append(f"판정: {'통과' if r['passed'] else '탈락'} ({r['why']})")
    return "\n".join(lines)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "_worker":
        _limit()
        worker(sys.argv[2], sys.argv[4:], json.loads(sys.argv[3]))
    elif cmd == "update":
        print(update(), "coins")
    elif cmd in ("find", "full"):
        try:
            res = evaluate(sys.argv[2], periods=("find",) if cmd == "find" else ("find", "a", "b"))
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            print(f"실패: {e}")
            sys.exit(1)
        print(describe(res, ("find",)) if cmd == "find" else json.dumps(res, ensure_ascii=False))
    else:
        print(__doc__)
