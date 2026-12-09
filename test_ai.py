"""Tests of the AI improvement system's own code (AUTONOMY_PLAN.md). Offline: no network, temp database.
Usage: python test_ai.py"""
import json, os, shutil, tempfile, time

os.environ["AI_DB"] = os.path.join(tempfile.mkdtemp(), "ai.db")
import ai_apply, ai_data, ai_db, ai_market, ai_tune, combo_engine, engines, tv_engine  # noqa: E402,E401,F401

H = 3_600_000
# market regimes: a steady climb is an uptrend, a sharp drop after a climb is a reversal
g = lambda i: 100 * 1.001 ** i  # +2.4% a day
k1 = [[i * H, g(i), g(i) * 1.002, g(i) * 0.998, g(i), 1, i * H + H - 1] for i in range(900)]
k4 = [[i * 4 * H, g(4 * i), g(4 * i + 3) * 1.002, g(4 * i) * 0.998, g(4 * i + 3), 1, i * 4 * H + 4 * H - 1] for i in range(225)]
rows = ai_market.classify(k1, k4)
assert rows and all(r[1].endswith("상승") for r in rows[-20:]), rows[-1]
crash = [list(r) for r in k1]
for j in range(1, 7):
    c = crash[-7][4] * (1 - 0.006 * j)
    crash[-7 + j][2:5] = [c * 1.001, c * 0.999, c]
assert ai_market.classify(crash, k4)[-1][3] == 1  # 3.5% down in 6h after 2.4% a day up
# trade times without a year, loss tags
assert ai_data._year_ms("12-31 23:00", ai_data._year_ms("01-01 01:00", 1798761600000)) < 1798761600000
mk = lambda **k: {"net_pct": None, "pnl_usdt": -1.0, "mfe_pct": 0.5, **k}
assert ai_data.loss_tag(mk(pnl_usdt=2.0), None) is None
assert ai_data.loss_tag(mk(), 1.5) == "청산 후 반등"
assert ai_data.loss_tag(mk(mfe_pct=0.1), None) == "진입 직후 역행"
assert ai_data.loss_tag(mk(mfe_pct=1.2), 0.2) == "수익 반납"
# live rows: trades.csv joined with trades_full.jsonl (fills -> slippage and net %), paper rows keep their fields
d = tempfile.mkdtemp()
open(os.path.join(d, "trades.csv"), "w", encoding="utf-8").write(
    "symbol,strategy,side,lev,opened_utc,closed_utc,hold_min,entry,stop,take,pnl_usdt\n"
    "XUSDT,pullback,SHORT,15,11-29 03:36,11-29 04:52,76,10,10.1,9.8,-1.5\n")
open(os.path.join(d, "trades_full.jsonl"), "w", encoding="utf-8").write(json.dumps(
    {"symbol": "XUSDT", "opened": ai_data._year_ms("11-29 03:36", 1796000000000) + 60_000, "closed": 1, "pnl_usdt": -1.5,
     "side": "SHORT", "entry": "10", "fill_entry": 9.99, "fill_exit": 10.05, "fee_usdt": -0.02}) + "\n")
live = ai_data.live_rows(d, 1796000000000)
assert len(live) == 1 and live[0]["slip_pct"] == 0.1 and live[0]["net_pct"] == -0.6006 and live[0]["strategy"] == "pullback", live
db = ai_db.connect()
ai_data.store(db, live)
ai_data.store(db, live)  # idempotent
assert db.execute("SELECT COUNT(*) FROM trades").fetchone()[0] == 1
with ai_db.run(db, "t") as r:
    r.detail = "x"
assert tuple(db.execute("SELECT status, detail FROM runs").fetchone()) == ("ok", "x")

# ---------- phase 3: exit replay, tuning, bounded apply ----------
# replay: stop first, gap fills at the open, take-profit, trailing from earlier bars, hold limit
bar = lambda o, h, l, c: [o, h, l, c]
C = ai_tune.COST
near = lambda a, b: abs(a - b) < 1e-9
assert near(ai_tune.simulate([bar(100, 104, 99, 103)], "LONG", 100, 2, 3, None, 10), 3 - C)
assert near(ai_tune.simulate([bar(100, 104, 97, 103)], "LONG", 100, 2, 3, None, 10), -2 - C)  # stop first
assert near(ai_tune.simulate([bar(100, 100, 99.5, 100), bar(96, 96.5, 95, 96)], "LONG", 100, 2, 3, None, 10), -4 - C)
assert near(ai_tune.simulate([bar(100, 105, 99.5, 104), bar(104, 104, 102, 102.5)], "LONG", 100, 2, None, 2, 10), 3 - C)
assert near(ai_tune.simulate([bar(100, 101, 99, 100.5)] * 5, "LONG", 100, 5, None, None, 3), 0.5 - C)
assert near(ai_tune.simulate([bar(100, 101, 96, 97)], "SHORT", 100, 2, 3, None, 10), 3 - C)
assert ai_tune.day_p({1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0}) == 1 / 32 and ai_tune.day_p({1: -1.0}) == 1.0

# search: price always reaches +3.6 ATR then collapses, so take-profit 3.375 ATR beats today's 3.0 on both halves
D = ai_tune.DAY_MS
path = [bar(100, 101.5, 99.5, 101), bar(101, 103.6, 100.8, 103), bar(103, 103, 97, 98)]
ents = [{"t": day * D + k, "side": "LONG", "px": 100.0, "atr": 1.0, "sl": 2.0, "bars": path}
        for day in range(20) for k in range(4)]
cur = {"tp_atr": 3.0, "hold_hours": 24}
cand, ev = ai_tune.search("pullback", ents, cur, cur)
assert cand and cand["tp_atr"] == 3.375 and ev["check_diff"] > 0 and ev["p"] <= 0.05, (cand, ev)
assert ai_tune.search("pullback", ents[:40], cur, cur)[0] is None  # not enough entries / days
assert all(2.25 <= p["tp_atr"] <= 3.75 and 18 <= p["hold_hours"] <= 30 for p in ai_tune.candidates("pullback", cur, cur))
assert all(p["tp_atr"] <= 3.75 for p in ai_tune.candidates("pullback", {"tp_atr": 3.75, "hold_hours": 24}, cur))

# bot side: bounds, rate limit, revert, off switch, market-state gate
tmp = tempfile.mkdtemp()
engines.DIR = os.path.join(tmp, "cfg")
os.makedirs(engines.DIR)
ai_apply.APPLIED, ai_apply.OFF_FILE = os.path.join(tmp, "ap.jsonl"), os.path.join(tmp, "off")
ai_apply.OUTBOX = tempfile.mkdtemp()
assert ai_apply.validate("pullback", {"tp_atr": 3.75}, {}, cur) == ""
assert "범위" in ai_apply.validate("pullback", {"tp_atr": 3.9}, {}, cur)
assert "바꿀 수 없는" in ai_apply.validate("pullback", {"mode": "live"}, {}, cur)
assert "바꿀 수 없는" in ai_apply.validate("tv_a", {"max_notional_usdt": 500}, {}, {})
assert "바꿀 수 없는" in ai_apply.validate("leverage", {"tp_atr": 3}, {}, cur)
assert "켜지 않음" in ai_apply.validate("tv_a", {"tp_r": 2.0}, {"tp_r": None}, {"tp_r": None})
assert ai_apply.validate("cloud", {"block_regimes": {"LONG": ["횡보"]}}, {}, {}) == ""
assert "형식" in ai_apply.validate("cloud", {"block_regimes": {"LONG": ["아무때나"]}}, {}, {})
t0 = 1_800_000_000.0
msg = ai_apply.handle({"id": "a", "engine": "pullback", "set": {"tp_atr": 3.375}, "reason": "t"}, t0)
assert "바꿨어요" in msg and engines.config("pullback")["tp_atr"] == 3.375 and engines.mode("pullback") == "live", msg
assert "거절" in ai_apply.handle({"id": "b", "engine": "pullback", "set": {"tp_atr": 3.0}}, t0 + 86400)  # once a week
assert "거절" in ai_apply.handle({"id": "c", "engine": "pullback", "set": {"tp_atr": 4.2}}, t0 + 8 * 86400)
assert "되돌림" in ai_apply.revert("a", "주인 요청") and "tp_atr" not in engines.config("pullback")
assert "없어요" in ai_apply.revert("a", "again")
json.dump({"id": "d", "engine": "pullback", "set": {"block_regimes": {"SHORT": ["횡보"]}}},
          open(os.path.join(ai_apply.OUTBOX, "request-d.json"), "w", encoding="utf-8"))
open(os.path.join(ai_apply.OUTBOX, "request-broken.json"), "w").write("{")
sent = []
ai_apply.command(["자동조정", "off"])
ai_apply.process(sent.append)
assert not sent and "block_regimes" not in engines.config("pullback")  # off: requests wait
ai_apply.command(["자동조정", "on"])
ai_apply.process(sent.append)
ai_apply.process(sent.append)
assert len(sent) == 1 and engines.config("pullback")["block_regimes"] == {"SHORT": ["횡보"]}, sent
now = time.time()
json.dump({"hour_ms": int(now * 1000) - H, "label": "횡보", "vol": "보통"},
          open(os.path.join(ai_apply.OUTBOX, "regime.json"), "w", encoding="utf-8"))
assert "횡보" in ai_apply.regime_blocked("pullback", "SHORT") and ai_apply.regime_blocked("pullback", "LONG") == ""
assert ai_apply.regime_blocked("pullback", "SHORT", now + 4 * 3600) == "" and ai_apply.regime_blocked(None, "SHORT") == ""
assert "자동 조정: 켜짐" in ai_apply.command(["자동조정"])

# the whole loop on a temp database: search -> shadow -> request -> bot applies -> watched -> reverted when worse
os.remove(ai_apply.APPLIED)
engines.save("pullback", {"mode": "live"})
db = ai_db.connect(os.path.join(tmp, "t.db"))
live_dir, outbox = tempfile.mkdtemp(), tempfile.mkdtemp()
os.makedirs(os.path.join(live_dir, "engine_config"))
cfg_path = os.path.join(live_dir, "engine_config", "pullback.json")
json.dump({"mode": "live"}, open(cfg_path, "w"))
count = [0]


def add(day, bars):
    for k in range(4):
        count[0] += 1
        db.execute("INSERT INTO trades (key, source, engine, strategy, symbol, side, opened_ms, entry, net_pct, extra) VALUES "
                   "(?, 'learn', 'learn_mom', ?, 'XUSDT', 'LONG', ?, 100, 0.1, ?)",
                   (f"k{count[0]}", ai_tune.PULLBACK_ROWS, day * D + k, json.dumps({"sl": 2.0, "tp": 3.0})))
        db.execute("INSERT INTO paths VALUES (?, 1.0, ?)", (f"k{count[0]}", json.dumps(bars)))
    db.commit()


for day in range(1000, 1004):  # 4 days, 64 entries: not yet
    add(day, path)
    add(day, path)
    add(day, path)
    add(day, path)
assert "기록 모으는 중" in ai_tune.run(db, live_dir, outbox, now=1004 * D / 1000)[-1]
for day in range(1004, 1005):  # the 5th day: tuned and asked at once
    add(day, path)
out = ai_tune.run(db, live_dir, outbox, now=1005 * D / 1000)
assert "적용 요청" in out[0], out
req = json.load(open(os.path.join(outbox, os.listdir(outbox)[0]), encoding="utf-8"))
assert req["set"] == {"tp_atr": 3.375}, req
assert "바꿨어요" in ai_apply.handle(req, 1005 * D / 1000)
shutil.copy(ai_apply.APPLIED, os.path.join(live_dir, "ai_applied.jsonl"))
shutil.copy(engines.path("pullback"), cfg_path)
out = ai_tune.run(db, live_dir, outbox, now=1006 * D / 1000)
assert "적용함" in out[0], out
spike = [bar(100, 103.2, 99.8, 103), bar(103, 103, 97, 98)]  # now only +3.2 ATR is reached: the old 3.0 was better
for day in range(1007, 1010):
    add(day, spike)
    add(day, spike)
    add(day, spike)
out = ai_tune.run(db, live_dir, outbox, now=1010 * D / 1000)
assert "되돌림 요청" in out[0], out
back = [json.load(open(os.path.join(outbox, f), encoding="utf-8")) for f in os.listdir(outbox) if "revert" in f]
assert "되돌림" in ai_apply.handle(back[0], 1042 * D / 1000) and "tp_atr" not in engines.config("pullback")

# market states: a state this engine clearly loses in becomes a block
db2 = ai_db.connect(os.path.join(tmp, "r.db"))
for i in range(400):
    day, bad = 2000 + i % 20, i % 2 == 0
    db2.execute("INSERT INTO trades (key, source, engine, symbol, side, opened_ms, net_pct, regime, vol) VALUES "
                "(?, 'paper', 'combo_c', 'XUSDT', 'LONG', ?, ?, ?, '보통')",
                (f"r{i}", day * D + i, (-1.0 if bad else 0.8) + (i % 7) * 0.01, "횡보" if bad else "강한 상승"))
db2.commit()
blocks = ai_tune.regime_blocks(db2, 2020 * D)
assert blocks == {"combo_c": {"LONG": ["횡보"]}}, blocks

# ---------- phase 4: strategy guard, lab judge, runner, owner approval ----------
import hashlib, subprocess  # noqa: E402,E401
import ai_approve, ai_dev, ai_guard, ai_lab, ai_signals, ai_ta  # noqa: E402,E401
GOOD = """import ai_ta
import math

NAME = "test supertrend flip"
LANE = "A"
SIDE = "BOTH"
EXIT = {"stop_atr": 2.0, "tp_r": None, "trail_atr": 2.0, "hold_hours": 24}


def signals(c):
    d = ai_ta.supertrend(c["h"], c["l"], c["c"])
    out = [None] * len(d)
    for i in range(1, len(d)):
        if d[i] != d[i - 1] and d[i - 1] != 0:
            out[i] = "LONG" if d[i] == 1 else "SHORT"
    return out
"""
assert ai_guard.check(GOOD) == "" and ai_guard.meta(GOOD)["LANE"] == "A"
for bad, why in ((GOOD.replace("import math", "import os"), "import"), (GOOD.replace("out = [None]", "out = open('x') or [None]"), "open"),
                 (GOOD.replace("d[i - 1] != 0", "c.__class__"), "속성"), (GOOD + "\nfor _k in range(2):\n    pass\n", "최상위"),
                 (GOOD.replace("out = [None]", "print(1)\n    out = [None]"), "print"),
                 (GOOD.replace('"stop_atr": 2.0', '"stop_atr": 9.0'), "범위"), (GOOD.replace('"test supertrend flip"', '"' + "x" * 101 + '"'), "길이"), (GOOD.replace("def signals", "def sig"), "signals"),
                 (GOOD.replace("out = [None]", "out = (lambda: 1) and [None]").replace("import ai_ta", "import os"), "import")):
    assert why in ai_guard.check(bad), (why, ai_guard.check(bad))
assert ai_guard.check(GOOD.replace("out = [None]", "out = (lambda: 1) and [None]")) == ""  # Qwen's lambda (12-02)
# ai_ta.higher: the 1h value at a 15m candle is the last CLOSED hour's
tt = [i * 900_000 for i in range(12)]
cc = [float(i) for i in range(12)]
hi = ai_ta.higher(lambda x: x["c"], tt, cc, cc, cc, cc, cc, 4)
assert hi[:3] == [ai_ta.NAN] * 3 or all(v != v for v in hi[:3])
assert hi[3:8] == [3.0, 3.0, 3.0, 3.0, 7.0] and hi[11] == 11.0, hi

# lab on synthetic candles: a causal strategy is judged, a peeking one is caught, exits behave
hist = tempfile.mkdtemp()
ai_lab.HIST = hist
rnd = __import__("random").Random(5)
for sym in ("BTCUSDT", "XUSDT"):
    px, rows = 100.0, []
    for i in range(3000):
        o = px
        px *= 1 + rnd.gauss(0, 0.004)
        rows.append([i * 900_000, o, max(o, px) * 1.001, min(o, px) * 0.999, px, 1000.0])
    json.dump(rows, open(os.path.join(hist, f"{sym}.json"), "w"))
json.dump(["BTCUSDT", "XUSDT"], open(os.path.join(hist, "universe.json"), "w"))
good_p, peek_p = os.path.join(hist, "good.py"), os.path.join(hist, "peek.py")
open(good_p, "w", encoding="utf-8").write(GOOD)
open(peek_p, "w", encoding="utf-8").write(GOOD.replace("out[i] = \"LONG\" if d[i] == 1 else \"SHORT\"",
                                                      "out[i] = \"LONG\" if i + 3 < len(d) and c[\"c\"][i + 3] > c[\"c\"][i] else None"))
_cwd = os.getcwd()
os.chdir(hist)
assert ai_lab.run_signals("good.py", ["XUSDT"], cuts=())["XUSDT"]["sig"]  # a relative path works (the writer's command)
os.chdir(_cwd)
r = ai_lab.evaluate(good_p, draws=40)
assert not r["causal_errors"] and r["periods"]["find"]["n"] > 20 and set(r["periods"]) == {"find", "a", "b"}, r
assert 0 <= r["periods"]["a"]["luck_rank"] <= 1 and isinstance(r["passed"], bool) and r["why"]
p = ai_lab.evaluate(peek_p, draws=10)
assert p["causal_errors"] and not p["passed"] and "미래" in p["why"], p["why"]
oo, hh, ll, cc2 = [100, 100, 100], [100, 101, 106], [100, 97, 99], [100, 100, 105]
assert ai_lab.trade(oo, hh, ll, cc2, 0, "LONG", 1.0, {"stop_atr": 2, "tp_r": None, "trail_atr": None, "hold_hours": 1})[0] - (-2 - ai_lab.COST) < 1e-9

# runner: only approved files whose sha256 matches; signals of the last closed candle
approved, live2, out2 = tempfile.mkdtemp(), tempfile.mkdtemp(), tempfile.mkdtemp()
ai_signals.APPROVED = approved
always = GOOD.replace("for i in range(1, len(d)):", "out[-1] = \"LONG\"\n    for i in range(0):")
open(os.path.join(approved, "a1.py"), "w", encoding="utf-8", newline="\n").write(always)
open(os.path.join(approved, "a2.py"), "w", encoding="utf-8").write(GOOD)  # not in the registry: ignored
json.dump({"a1": {"side": "BOTH", "sha256": hashlib.sha256(always.encode()).hexdigest()},
           "a3": {"side": "BOTH", "sha256": "0" * 64}}, open(os.path.join(live2, "ai_engines.json"), "w"))
ai_db_klines = ai_db.klines
ai_db.klines = lambda sym, tf, limit=1500, start=None, end=None: [[r[0], *r[1:6], r[0] + 899_999] for r in
                                                                  json.load(open(os.path.join(hist, f"{sym}.json")))[-limit:]]
ai_signals.time.sleep = lambda s: None
msg = ai_signals.run(live2, out2, now=1e9)
sig = json.load(open(os.path.join(out2, "signals.json")))
assert msg.startswith("1 strategies") and set(sig["engines"]) == {"a1"} and set(sig["engines"]["a1"]) == {"BTCUSDT", "XUSDT"}, (msg, sig)
assert sig["engines"]["a1"]["XUSDT"][0] == "LONG" and sig["engines"]["a1"]["XUSDT"][1] == 2999 * 900_000
ai_db.klines = ai_db_klines

# owner approval: the file comes from the AI repo at the named commit, sha256 and guard checked, then a paper engine
repo = tempfile.mkdtemp()
subprocess.run(["git", "init", "-q", repo], check=True)
subprocess.run(["git", "-C", repo, "config", "core.autocrlf", "false"], check=True)
os.makedirs(os.path.join(repo, "ai_strategies"))
open(os.path.join(repo, "ai_strategies", "a1.py"), "w", encoding="utf-8", newline="\n").write(GOOD)
subprocess.run(["git", "-C", repo, "add", "."], check=True)
subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "s"], check=True)
sha = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
ob, ap = tempfile.mkdtemp(), tempfile.mkdtemp()
ai_approve.OUTBOX, ai_approve.APPROVED, ai_approve.REPO = ob, ap, os.path.join(repo, ".git")
ai_approve.REGISTRY, ai_approve.DECISIONS = os.path.join(ap, "reg.json"), os.path.join(ap, "dec.json")
req = {"id": "a1", "lane": "A", "commit": sha, "path": "ai_strategies/a1.py", "summary": "s", "review": ["ok"],
       "sha256": hashlib.sha256(GOOD.encode()).hexdigest()}
json.dump(req, open(os.path.join(ob, "approve-a1.json"), "w"))
json.dump({**req, "id": "a2", "sha256": "0" * 64}, open(os.path.join(ob, "approve-a2.json"), "w"))
told = []
ai_approve.pending(told.append)
ai_approve.pending(told.append)
assert len(told) == 2 and "승인 a1" in told[0], told
assert "달라서" in ai_approve.decide("a2", True) and "요청이 없어요" in ai_approve.decide("zz", True)
assert "추가했어요" in ai_approve.decide("ai_a1", True) and "이미" in ai_approve.decide("a1", True)
assert open(os.path.join(ap, "a1.py"), encoding="utf-8").read() == GOOD
assert "거절" in ai_approve.decide("a2", False)
assert ai_approve.sync() == ["ai_a1"] and ai_approve.sync() == [] and engines.mode("ai_a1") == "paper"
assert engines.config("ai_a1")["trail_atr"] == 2.0 and "live" in engines.MODES["ai_a1"]
now_ms = 2_000_000_000_000
json.dump({"ms": now_ms, "engines": {"a1": {"XUSDT": ["SHORT", now_ms - 20 * 60_000, 1.5, 0.01],
                                              "YUSDT": ["LONG", now_ms - 3 * 3_600_000, 1.0, 0.01]}}},
          open(os.path.join(ob, "signals.json"), "w"))
s1 = ai_approve.signal("ai_a1", "XUSDT", now_ms)
assert s1 and s1["side"] == "SHORT" and s1["trend"] == str(now_ms - 20 * 60_000) and s1["atr"] == 0.01, s1
assert ai_approve.signal("ai_a1", "YUSDT", now_ms) is None and ai_approve.signal("ai_a1", "ZUSDT", now_ms) is None

# writer / reviewer plumbing without a login: waits; the writer can never reach the private paths
ai_dev.TOKEN_FILE, ai_dev.CREDENTIALS = os.path.join(tmp, "no-token"), os.path.join(tmp, "no-credentials")
ai_lab.update = lambda: 0
ai_dev.GEMINI_CREDENTIALS, ai_dev.STATE = os.path.join(tmp, "no-gemini"), os.path.join(tmp, "dev_state.json")
assert ai_dev.token() is None and ai_dev.available(0) == [] and "쓸 수 있는 AI 없음" in ai_dev.run(db)
open(ai_dev.TOKEN_FILE, "w").write("abc\n")  # a failed paste is not a token
assert ai_dev.token() is None
open(ai_dev.CREDENTIALS, "w").write("{}")
assert ai_dev.token() == ""  # Claude Code's own stored login
open(ai_dev.TOKEN_FILE, "w").write("sk-ant-oat01-abc\n")
assert ai_dev.token() == "sk-ant-oat01-abc"
assert ai_dev.final_text('warn\n{"response": "OK"}') == "OK" and ai_dev.final_text("") == ""
assert ai_dev.final_text('[{"type":"system"},{"type":"result","result":"OK"}]') == "OK"  # Qwen's event list
assert "~/**" in ai_dev.PRIVATE and any("outbox" in x for x in ai_dev.PRIVATE) and "find strategy.py" in ai_dev.LAB_CMD

# the competition loop with two stand-in AIs: they take turns writing, the other one reviews, the lab judges,
# a passing strategy is committed to the AI repo and becomes an approval request; a silent AI rests


class FakeAI:
    tok = None

    def __init__(self, name="claude", approve=True):
        self.name, self.approve, self.calls = name, approve, []

    def ask(self, prompt, cwd, minutes, write):
        self.calls.append("write" if write else "review")
        if write:
            lane = prompt.split("레인 ")[1][0]
            open(os.path.join(cwd, "strategy.py"), "w", encoding="utf-8").write(GOOD.replace('LANE = "A"', f'LANE = "{lane}"'))
            return "슈퍼트렌드 전환"
        return '{"approve": %s, "reasons": ["확인"]}' % ("true" if self.approve else "false")


ai_dev.WORK = tempfile.mkdtemp()
ai_dev.REPO = os.path.join(tempfile.mkdtemp(), "repo.git")
subprocess.run(["git", "init", "-q", "--bare", ai_dev.REPO], check=True)
ai_db.OUTBOX = tempfile.mkdtemp()
dbd = ai_db.connect(os.path.join(tmp, "dev.db"))
good_run = {"name": "test supertrend flip", "lane": "A", "side": "BOTH", "exit": {"stop_atr": 2.0}, "causal_errors": [],
            "periods": {p: {"n": 500, "win": .5, "mean": .2, "pf": 1.5, "sum": 100, "top5": .2, "luck_rank": .99,
                            "luck_median": -.1, "long": {"n": 250, "mean": .2}, "short": {"n": 250, "mean": .2}}
                        for p in ("find", "a", "b")}}
real_eval = ai_lab.evaluate
ai_lab.evaluate = lambda path, **k: json.loads(json.dumps(good_run))
cl, ge, qw = FakeAI("claude"), FakeAI("gemini", approve=False), FakeAI("qwen")
out1 = ai_dev.run(dbd, now=1e9, ais=[cl, ge, qw])  # Claude never writes: Gemini and Qwen take turns
out2 = ai_dev.run(dbd, now=1e9 + 1, ais=[cl, ge, qw])
assert "(gemini)" in out1 and "검토자(claude) 찬성" in out1 and "ai_a1" in out1, out1  # Claude only reviews
assert "(qwen)" in out2 and "검토자(claude) 찬성" in out2 and cl.calls == ["review", "review"], (out2, cl.calls)
out3 = ai_dev.run(dbd, now=1e9 + 2, ais=[ge])  # without Claude the other free AI (here the writer itself) reviews
assert "(gemini)" in out3 and "검토자(gemini) 반대" in out3, out3
assert "(claude)" in ai_dev.run(dbd, now=1e9 + 3, ais=[cl])  # no free AI up: Claude takes over the writing
req = json.load(open(os.path.join(ai_db.OUTBOX, "approve-a1.json"), encoding="utf-8"))
shown = subprocess.run(["git", "--git-dir", ai_dev.REPO, "show", f"{req['commit']}:{req['path']}"], capture_output=True,
                       text=True).stdout
assert hashlib.sha256(shown.encode()).hexdigest() == req["sha256"]  # what the bot will check on '승인'
rows = [json.loads(r["params"]) for r in dbd.execute("SELECT params FROM experiments ORDER BY id")]
assert [(r["writer"], r["reviewer"], r["lane"]) for r in rows] == [("gemini", "claude", "A"), ("qwen", "claude", "B"),
                                                                    ("gemini", "gemini", "C"), ("claude", "claude", "D")]
ai_lab.evaluate = lambda path, **k: {**json.loads(json.dumps(good_run)), "periods": {
    p: {**good_run["periods"][p], "luck_rank": .96} for p in good_run["periods"]}}
for k in range(12):  # 11+ tries in 30 days: the check bar rises to 95%, a 96% strategy still passes it
    dbd.execute("INSERT INTO experiments (created, kind, params, verdict) VALUES (?, 'strategy', ?, 'failed')",
                (int(1e9), json.dumps({"lane": "C", "writer": "gemini"})))
assert ai_dev.gate(dbd, 1e9)[0]["check_rank"] == 0.95
ai_lab.evaluate = real_eval


class Silent(FakeAI):
    def ask(self, prompt, cwd, minutes, write):
        return ""


ai_dev.run(dbd, now=1e9 + 4, ais=[Silent("qwen")])
assert ai_dev._state()["qwen"]["until"] > 1e9 + 4
print("ok")
