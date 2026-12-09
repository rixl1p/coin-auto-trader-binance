"""Paper trading book, one per engine (its own file = its own performance record). A position opens at the open of
the candle after the confirmed signal, is checked on 1m candles (stop / trailing stop / take-profit, the stop first
when one candle reaches both) and closes on the engine's own exit (e.g. a Supertrend turn) at the next candle's open.
Costs: cost_pct per round trip (fee + slippage)."""
import json
import os
import threading
import time

DAY = 86_400_000


class PaperBook:
    def __init__(self, path, cost_pct=0.14):
        self.path, self.cost = path, cost_pct
        self.lock = threading.Lock()
        try:
            d = json.load(open(path, encoding="utf-8"))
        except (OSError, ValueError):
            d = {}
        self.open_pos, self.closed, self.trends = d.get("open", {}), d.get("closed", []), d.get("trends", {})

    def save(self):
        with self.lock:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"open": self.open_pos, "closed": self.closed[-5000:], "trends": self.trends}, f)
            os.replace(tmp, self.path)

    def open(self, sym, side, px, t_ms, stop, take, trail, info):
        """trail: distance of the trailing stop from the best price (None = no trailing)."""
        self.open_pos[sym] = {"side": side, "px": px, "t": t_ms, "stop": stop, "stop0": stop, "take": take,
                              "trail": trail, "best": px, "worst": px, "checked": t_ms, **info}
        self.save()

    def update(self, sym, bars, exit_at=None):
        """bars: closed 1m candles (open_ms, o, h, l, c); exit_at: (t_ms, price) of the engine's own exit. Returns the
        closed trade or None."""
        p = self.open_pos.get(sym)
        if not p:
            return None
        s = 1 if p["side"] == "LONG" else -1
        for t, o, h, l, c in bars:
            if t < p["checked"]:
                continue
            if exit_at and t >= exit_at[0]:
                break
            stop = p["stop"]
            if p["trail"]:
                stop = max(stop, p["best"] - p["trail"]) if s > 0 else min(stop, p["best"] + p["trail"])
            bad, good = (l, h) if s > 0 else (h, l)
            if s * (bad - stop) <= 0:
                return self._close(sym, stop if s * (o - stop) > 0 else o, t, "추적 손절" if stop != p["stop"] else "손절")
            p["worst"] = bad if s * (bad - p["worst"]) < 0 else p["worst"]
            if p["take"] is not None and s * (good - p["take"]) >= 0:
                return self._close(sym, p["take"], t, "익절")
            p["best"] = good if s * (good - p["best"]) > 0 else p["best"]
            p["checked"] = t + 60_000
        if exit_at:
            return self._close(sym, exit_at[1], exit_at[0], p.get("exit_reason", "전략 청산"))
        return None

    def _close(self, sym, px, t, why):
        p = self.open_pos.pop(sym)
        s = 1 if p["side"] == "LONG" else -1
        risk = abs(p["px"] - p["stop0"]) if p.get("stop0") else None
        net = s * (px / p["px"] - 1) * 100 - self.cost
        rec = {**p, "sym": sym, "exit_px": px, "exit_t": t, "why": why, "net": round(net, 4),
               "r": round(s * (px - p["px"]) / risk, 3) if risk else None,
               "mfe": round(s * (p["best"] / p["px"] - 1) * 100, 4), "mae": round(s * (p["worst"] / p["px"] - 1) * 100, 4)}
        self.closed.append(rec)
        self.save()
        return rec

    def stats(self, since_ms=0):
        xs = [r["net"] for r in self.closed if r["exit_t"] >= since_ms]
        if not xs:
            return {"n": 0}
        win, loss = [x for x in xs if x > 0], [x for x in xs if x <= 0]
        cum, peak, mdd = 0.0, 0.0, 0.0
        for x in xs:
            cum += x
            peak = max(peak, cum)
            mdd = max(mdd, peak - cum)
        return {"n": len(xs), "win": len(win) / len(xs), "mean": sum(xs) / len(xs), "total": sum(xs),
                "pf": sum(win) / -sum(loss) if sum(loss) < 0 else 99.0, "mdd": mdd,
                "avg_win": sum(win) / len(win) if win else 0.0, "avg_loss": sum(loss) / len(loss) if loss else 0.0}

    def report(self, name, now_ms=None):
        now_ms = now_ms or time.time() * 1000
        line = lambda st: ("0건" if not st["n"] else f"{st['n']}건, 승률 {st['win']:.0%}, 평균 {st['mean']:+.2f}%, "
                                                       f"합계 {st['total']:+.1f}%, PF {st['pf']:.2f}, 최대 낙폭 {st['mdd']:.1f}%")
        out = [f"{name}: 전체 {line(self.stats())}", f"  최근 7일 {line(self.stats(now_ms - 7 * DAY))}"]
        for sym, p in self.open_pos.items():
            out.append(f"  보유(모의) {'롱' if p['side'] == 'LONG' else '숏'} {sym} 진입 {p['px']:g}, 손절 {p['stop']:g}")
        return "\n".join(out)
