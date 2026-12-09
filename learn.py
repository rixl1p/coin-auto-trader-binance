"""Paper trades for learning: every setup the bot sees (trend, structure and pullback passed) is traded on paper
with the bot's stop and take-profit, entered or not, so its rules can be judged on live data without risking money.
Results feed the /learn report; nothing here changes the bot's rules by itself."""
import json, os, threading, time

TP, SL, FEE, MAX_HOURS = 1.5, 2.0, 0.1, 24  # price %, matches the bot's basic exits; FEE is a market round trip
# owner's request (2026-11-28): learn from the current market - finished records older than KEEP_DAYS are dropped,
# reports add the last RECENT_DAYS next to the whole (kept) period
KEEP_DAYS, RECENT_DAYS = 30, 7


def resolve(rec, rows, tp=TP, sl=SL, hours=MAX_HOURS):
    """5m kline rows from entry on -> ("win" | "loss" | "timeout", price % after fees), or None while open.
    A candle touching both levels counts as a loss (order inside a candle is unknown)."""
    s = 1 if rec["side"] == "LONG" else -1
    win_px, loss_px = rec["px"] * (1 + s * tp / 100), rec["px"] * (1 - s * sl / 100)
    for r in rows:
        if int(r[0]) < rec["t"] - 300_000:
            continue
        hi, lo = float(r[2]), float(r[3])
        if s * ((lo if s > 0 else hi) - loss_px) <= 0:
            return "loss", -sl - FEE
        if s * ((hi if s > 0 else lo) - win_px) >= 0:
            return "win", tp - FEE
        if int(r[6]) >= rec["t"] + hours * 3600_000:
            return "timeout", round(s * (float(r[4]) / rec["px"] - 1) * 100 - FEE, 3)
    return None


class Learner:
    def __init__(self, path):
        self.path = path
        self.rows = json.load(open(path)) if os.path.exists(path) else []
        self.lock = threading.Lock()  # the trading loop and the learning thread both write

    def save(self):
        """Callers save once per scan: with ~500 coins a write per paper trade would be too much disk work."""
        with self.lock:
            old = time.time() * 1000 - KEEP_DAYS * 86_400_000
            self.rows = [r for r in self.rows if r["res"] is None or r["t"] >= old][-30000:]
            tmp = self.path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.rows, f)
            os.replace(tmp, self.path)

    def add(self, sym, feats, px, t_ms, passed):
        """One paper trade per symbol and side at a time."""
        with self.lock:
            if any(r["sym"] == sym and r["side"] == feats["side"] and r.get("strategy") == feats.get("strategy")
                   and r["res"] is None for r in self.rows):
                return
            self.rows.append({"sym": sym, "t": t_ms, "px": float(px), "passed": passed, **feats, "res": None, "r": None})

    def update(self, klines5):
        """klines5(symbol, start_ms) -> 5m kline rows. Settles paper trades whose stop, target or time came."""
        with self.lock:
            todo = [r for r in self.rows if r["res"] is None]
        for rec in todo:  # network calls outside the lock
            time.sleep(0.1)  # stay well under Binance's request limit with hundreds of open paper trades
            out = resolve(rec, klines5(rec["sym"], rec["t"] - 300_000), rec.get("tp", TP), rec.get("sl", SL),
                          rec.get("hours", MAX_HOURS))  # momentum records carry their own exits
            if out:
                with self.lock:
                    rec["res"], rec["r"] = out
        self.save()


def _line(name, xs, now=None):
    """One report line; once older records exist, the last RECENT_DAYS are shown too (the market keeps changing)."""
    if not xs:
        return f"{name}: 0건"
    stat = lambda ys: f"{len(ys)}건, 승률 {sum(r['res'] == 'win' for r in ys) / len(ys):.0%}, " \
                      f"평균 {sum(r['r'] for r in ys) / len(ys):+.2f}%"
    recent = [r for r in xs if r.get("t", 0) >= (now or time.time() * 1000) - RECENT_DAYS * 86_400_000]
    tail = f" | 최근 {RECENT_DAYS}일 {stat(recent) if recent else '0건'}" if len(recent) < len(xs) else ""
    return f"{name}: {stat(xs)}{tail}"


def report_by_strategy(rows):
    """Momentum paper trades, one line per strategy and side (each record carries its own stop/target/time)."""
    done = [r for r in rows if r["res"]]
    lines = [f"⚡ 모멘텀 전략별 가상 매매 (끝난 {len(done)}건, 진행 중 {len(rows) - len(done)}건, 익절 2R / 손절 1R)"]
    for name in sorted({r.get("strategy", "?") for r in rows}):
        for side in ("LONG", "SHORT"):
            xs = [r for r in done if r.get("strategy") == name and r["side"] == side]
            if xs:
                lines.append(_line(f"{name} {side}", xs))
    return "\n".join(lines) if len(lines) > 1 else lines[0] + "\n아직 결과가 난 가상 거래가 없어요."


def report(rows):
    done = [r for r in rows if r["res"]]
    head = f"🧠 가상 매매 학습 (끝난 {len(done)}건, 진행 중 {len(rows) - len(done)}건, 손절 -{SL}% / 익절 +{TP}%)"
    if not done:
        return head + "\n아직 결과가 난 가상 거래가 없어요."
    groups = [
        ("전체 셋업", done),
        ("봇 진입 조건 전부 통과", [r for r in done if r["passed"]]),
        ("롱", [r for r in done if r["side"] == "LONG"]),
        ("숏", [r for r in done if r["side"] == "SHORT"]),
        ("RSI(방향) 지금 50 이하", [r for r in done if r["rsi"] <= 50]),
        ("RSI 50~60", [r for r in done if 50 < r["rsi"] <= 60]),
        ("RSI 60 초과", [r for r in done if r["rsi"] > 60]),
        ("2시간 안에 RSI 45 이하 있었음", [r for r in done if r["rsi_min"] <= 45]),
        ("없었음", [r for r in done if r["rsi_min"] > 45]),
        ("2시간 안에 MFI 30 이하 있었음", [r for r in done if r.get("mfi_min", 100) <= 30]),
        ("직전 1시간봉 반대로 0.5% 이상", [r for r in done if r.get("h1move", 0) <= -0.5]),
        ("직전 1시간봉 같은 방향 0.7% 이상 (추격)", [r for r in done if r.get("h1move", 0) >= 0.7]),
        ("봇 통과 + 1H 슈퍼트렌드 같은 방향", [r for r in done if r["passed"] and r.get("st1h") is True]),
        ("봇 통과 + 1H 슈퍼트렌드 반대", [r for r in done if r["passed"] and r.get("st1h") is False]),
        ("5분봉 돌파 있음", [r for r in done if r["breakout"]]),
        ("5분봉 돌파+거래량 1.5배 (RSI 무시)", [r for r in done if r["breakout"] and r.get("vol5", 0) >= 1.5]),
        ("없음", [r for r in done if not r["breakout"]]),
        ("1H ADX 20~30", [r for r in done if r["adx"] < 30]),
        ("1H ADX 30 이상", [r for r in done if r["adx"] >= 30]),
        ("거래대금 2천만~5천만 USDT (지금은 학습만)", [r for r in done if 20 <= r.get("vol24m", -1) < 50]),
        ("거래대금 5천만~1억", [r for r in done if 50 <= r.get("vol24m", -1) < 100]),
        ("거래대금 1억 이상", [r for r in done if r.get("vol24m", -1) >= 100]),
        ("24시간 변동 1~3%", [r for r in done if r["move24"] < 3]),
        ("3~6%", [r for r in done if 3 <= r["move24"] < 6]),
        ("6% 이상", [r for r in done if r["move24"] >= 6]),
    ]
    return "\n".join([head] + [_line(n, xs) for n, xs in groups])
