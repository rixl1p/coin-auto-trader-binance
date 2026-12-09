"""Run: python test_bot.py  (no network, no keys)"""
import os, time
import bot
import json as _json, tempfile as _tmp
bot.POLICY_FILE = os.path.join(_tmp.mkdtemp(), "risk_policy.json")  # the live policy values (orders check them)
_json.dump({"max_leverage": 15, "max_major_leverage": 30, "max_positions": 1, "max_fund_pct": 95,
            "max_daily_loss_pct": 40}, open(bot.POLICY_FILE, "w"))
import strategy
from indicators import adx, atr, ema, mfi, rsi, swings

# rounding to exchange steps
assert bot.floor_step(0.0129, "0.001") == "0.012"
assert bot.floor_step(65432.987, "0.10") == "65432.9"
assert bot.floor_step(100, "1") == "100"

# scalp mode exits are price moves: stop 2%, take 1.5%, whatever the leverage
assert bot.exit_prices("LONG", 100000, "0.10", "1.5") == ("98000", "101500")
assert bot.exit_prices("SHORT", 100000, "0.10", "1.5") == ("102000", "98500")
# 15x (BTC/ETH 30x) at any balance (owner's choice 2026-11-28); the 2% stop stays inside liquidation even at 30x
assert bot.leverage_for(bot.Decimal("22.6")) == 15 and bot.leverage_for(bot.Decimal("80")) == 15
assert bot.leverage_for(bot.Decimal("22.6"), "ETHUSDT") == 30
# stop: the chart's distance to just beyond the pullback low, capped before liquidation
assert bot.stop_for(1.3, 15) == bot.Decimal("1.3") and bot.stop_for(7.0, 15) == 4 and bot.stop_for(3.0, 30) == 2
# safety stop: 60% of the way to liquidation, capped at 6%
assert bot.safety_stop_pct(15) == 4 and bot.safety_stop_pct(30) == 2 and bot.safety_stop_pct(5) == 6
assert all(bot.safety_stop_pct(L) < 100 / L - 0.5 for L in (5, 10, 15, 20, 25, 30))  # always before liquidation

# coin list: BTC, gainers biggest first, losers biggest drop first, thin volume and unknown symbols skipped
fake = [{"symbol": s, "priceChangePercent": p, "quoteVolume": v} for s, p, v in
        [("AUSDT", "5", "2e8"), ("BUSDT", "9", "2e8"), ("CUSDT", "-3", "2e8"), ("DUSDT", "-8", "2e8"),
         ("EUSDT", "30", "1e5"), ("XUSDT", "50", "2e8"), ("BTCUSDT", "1", "9e9"), ("牛来USDT", "40", "2e8")]]
real_api, bot.api = bot.api, lambda *a, **kw: fake
assert bot.candidates({"AUSDT", "BUSDT", "CUSDT", "DUSDT", "EUSDT", "BTCUSDT", "ETHUSDT", "牛来USDT"}) == \
    ["BTCUSDT", "ETHUSDT", "BUSDT", "AUSDT", "DUSDT", "CUSDT"]
bot.api = real_api

# timing: flat -> 2s after the next 1m close; holding -> every 10s
assert bot.next_sleep(1200, False) == 62 and bot.next_sleep(1259, False) == 3 and bot.next_sleep(1499, True) == 10
# per-trade stop from the entry signal
assert bot.exit_prices("LONG", 100000, "0.10", "1.5", 1.2) == ("98800", "101500")

# news: no entries from 30 min before to 60 min after a US high-impact event
ev = [(10000, "CPI m/m")]
assert bot.news_block(ev, 10000 - 1800) == "CPI m/m" and bot.news_block(ev, 10000 + 3600) == "CPI m/m"
assert bot.news_block(ev, 10000 - 1801) == "" and bot.news_block(ev, 10000 + 3601) == ""

# US market open/close windows, New York time with daylight saving
from datetime import datetime, timezone
utc = lambda *a: datetime(*a, tzinfo=timezone.utc).timestamp()
assert bot.et_offset(utc(2026, 7, 1)) == -4 and bot.et_offset(utc(2026, 11, 26)) == -5
assert bot.et_offset(utc(2026, 3, 8, 7)) == -4 and bot.et_offset(utc(2026, 3, 8, 6, 59)) == -5
assert "open" in bot.market_block(utc(2026, 11, 27, 14, 20), set())          # Fri 09:20 NY (winter)
assert "open" in bot.market_block(utc(2026, 7, 1, 13, 20), set())           # Wed 09:20 NY (summer)
assert "close" in bot.market_block(utc(2026, 11, 27, 21, 10), set())        # Fri 16:10 NY
assert bot.market_block(utc(2026, 11, 27, 15, 0), set()) == ""              # Fri 10:00 NY, window over
# after the open: 09:30-09:35 shut; from 09:35 if BTC's first 5 minutes were normal, else from 09:40
assert "open" in bot.market_block(utc(2026, 11, 27, 14, 33), set(), 0.5)    # 09:33: still judging
assert bot.market_block(utc(2026, 11, 27, 14, 37), set(), 1.4) == ""        # 09:37, normal open: trade
assert "3.0x" in bot.market_block(utc(2026, 11, 27, 14, 37), set(), 3.0)    # 09:37, wild open: wait
assert "open" in bot.market_block(utc(2026, 11, 27, 14, 37), set(), None)   # unknown: wait
assert bot.market_block(utc(2026, 11, 27, 14, 40), set(), 9.0) == ""        # 09:40: trade anyway
assert bot.btc_open_ratio(utc(2026, 11, 27, 14, 41), set()) is None          # outside 09:35-09:40: no API call
o_ms = 1_000_000 * 60_000
pre_ = [[o_ms - (120 - i) * 60_000, 0, 100.1, 99.9, 0] for i in range(120)]  # 5-min swing 0.2 before the open
assert abs(bot.open_ratio(pre_ + [[o_ms + i * 60_000, 0, 100.3, 99.9, 0] for i in range(5)], o_ms) - 2.0) < 1e-9
assert bot.open_ratio(pre_ + [[o_ms, 0, 100.3, 99.9, 0]], o_ms) is None     # first 5 minutes not closed yet
assert bot.market_block(utc(2026, 11, 28, 14, 30), set()) == ""             # Saturday
assert bot.market_block(utc(2026, 11, 26, 14, 30), {"2026-11-26"}) == ""    # Thanksgiving, market shut

# pause: 3 losses within 24h -> 12h off from the last loss; 2 losses or old losses -> keep trading
h = 3600
assert bot.PAUSE_LOSSES == 0 and bot.paused_until([0, h, 2 * h, 2 * h], 3 * h) == 0  # off since 2026-12-02
assert "꺼져 있어요" in bot.stop_going(3 * h)
bot.PAUSE_LOSSES = 3  # the rule itself, as when it is switched back on (PAUSE_LOSSES=3 in .env)
assert bot.paused_until([0, h, 2 * h], 3 * h) == 14 * h
assert bot.paused_until([0, h, 2 * h], 14 * h) == 0
assert bot.paused_until([h, 2 * h], 3 * h) == 0
# Telegram '계속': no loss pause until the next Korea midnight, then the rule is back
import tempfile as _tk
_kd = _tk.mkdtemp()
real_kg, real_lf = bot.KEEP_GOING_FILE, bot.LOSSES_FILE
bot.KEEP_GOING_FILE, bot.LOSSES_FILE = os.path.join(_kd, "kg.txt"), os.path.join(_kd, "losses.txt")
now_k = utc(2026, 11, 27, 14, 0)  # 23:00 KST
assert bot.kst_midnight_after(now_k) == utc(2026, 11, 27, 15, 0)
loss3 = [now_k - 3 * h, now_k - 2 * h, now_k - h]
open(bot.LOSSES_FILE, "w").write("\n".join(map(str, loss3)))
assert bot.entries_paused(loss3, now_k) > 0 and "'계속'" in bot.pause_text(now_k + h)
assert bot.keep_going(now_k).startswith("▶️ 멈춤 풀었어요. 오늘(11-27)")
assert bot.entries_paused(loss3 + [now_k], now_k + 60) == 0          # a 4th loss today: still trading
assert bot.entries_paused(loss3, utc(2026, 11, 27, 15, 1)) > 0       # after midnight KST the pause rule is back
# Telegram '제한': undo '계속' at once - paused again when the losses say so
assert "'제한'" in bot.keep_going(now_k) and bot.entries_paused(loss3, now_k + 60) == 0
assert bot.stop_going(now_k + 60).startswith("⏹ '계속'을 취소했어요. 지금 24시간 안에 손절 3번")
assert bot.entries_paused(loss3, now_k + 60) > 0 and not os.path.exists(bot.KEEP_GOING_FILE)
assert bot.stop_going(now_k + 120).startswith("'계속'이 켜져 있지 않았어요.")
open(bot.LOSSES_FILE, "w").write(str(now_k - h))
assert bot.stop_going(now_k).endswith("24시간 안에 손절 3번이 되면 12시간 동안 신규 진입을 쉬어요.")
bot.KEEP_GOING_FILE, bot.LOSSES_FILE = real_kg, real_lf
assert bot.paused_until([0, 20 * h, 30 * h], 31 * h) == 0  # the first loss is over 24h old

# Telegram '넘겨 BTC': hand a manual position to the bot
man_ = ["BTCUSDT", "SOLUSDT"]
ad_ = lambda t, held: bot.position_request(t, bot.ADOPT_CMDS, held, "수동")
assert ad_("넘겨 btc", man_) == ("BTCUSDT", "")
assert ad_("/adopt $SOL", man_) == ("SOLUSDT", "")
assert ad_("인계", ["ETHUSDT"]) == ("ETHUSDT", "")  # the only one
assert ad_("넘겨", man_)[0] is None and "여러 개" in ad_("넘겨", man_)[1]
assert ad_("넘겨 XRP", man_)[1].startswith("XRPUSDT 수동 포지션이 없어요")
assert ad_("넘겨 BTC", [])[1] == "넘길 수동 포지션이 없어요."
assert ad_("넘겨줘서 고마워", man_) == (None, "")  # not the command
# Telegram '수동 BTC': a bot position back to the owner
rel_ = lambda t, held: bot.position_request(t, bot.RELEASE_CMDS, held, "봇")
assert rel_("수동 btc", ["BTCUSDT"]) == ("BTCUSDT", "") and rel_("/manual", ["SOLUSDT"]) == ("SOLUSDT", "")
assert rel_("수동 ETH", ["BTCUSDT"])[1] == "ETHUSDT 봇 포지션이 없어요. 지금 봇 포지션: BTCUSDT"
assert rel_("수동", [])[1] == "넘길 봇 포지션이 없어요."
# its exits, from the current price: beyond the 2h swing, >= 1.5 x 15m ATR, take-profit 2 x stop, before liquidation
r15_ = [[0, 100, 100.5, 99.5, 100, 1, 0] for _ in range(99)] + [[0, 100, 100.5, 98.0, 100, 1, 0]]
st_, tp_ = bot.adopt_plan("LONG", 100.0, r15_)
assert 2.0 < st_ < 2.2 and tp_ == round(2 * st_, 3), (st_, tp_)  # the 98 low + 0.1 ATR
st2_, _ = bot.adopt_plan("SHORT", 100.0, r15_)
assert abs(st2_ - 1.5 * bot.atr(*[[float(r[i]) for r in r15_] for i in (2, 3, 4)])) < 0.01  # swing close: ATR floor
assert bot.adopt_plan("LONG", 100.0, r15_, liq=97.0)[0] == 1.8  # 60% of the 3% to liquidation
# adopt(): the owner's exit orders are cancelled, then the bot's stop / take-profit close the whole short
from decimal import Decimal as _D
calls_, real_api_, real_write_ = [], bot.api, bot.write
bot.api = lambda m, p, params=None, signed=False, base=None: (
    [{"symbol": "SOLUSDT", "positionAmt": "-2", "markPrice": "100", "entryPrice": "101", "leverage": "15",
      "liquidationPrice": "105"}] if p == "/fapi/v2/positionRisk" else
    [{"orderType": "STOP_MARKET"}] if p == "/fapi/v1/openAlgoOrders" else r15_ + [[0] * 7])  # + the forming candle
bot.write = lambda m, p, params: calls_.append((m, p, dict(params))) or {}
rec_ = bot.adopt("SOLUSDT", {"SOLUSDT": ("0.01", "0.01", _D(5))})
bot.api, bot.write = real_api_, real_write_
st3_, tp3_ = bot.adopt_plan("SHORT", 100.0, r15_, 105.0)
assert (rec_["side"], rec_["lev"], rec_["strategy"], rec_["entry"]) == ("SHORT", 15, "수동→봇 인계", "101"), rec_
assert calls_[0][:2] == ("DELETE", "/fapi/v1/algoOpenOrders"), calls_
assert [(c[2]["type"], c[2]["side"], c[2]["closePosition"]) for c in calls_[1:]] == \
    [("STOP_MARKET", "BUY", "true"), ("TAKE_PROFIT_MARKET", "BUY", "true")], calls_
assert abs(float(calls_[1][2]["triggerPrice"]) - (100 + st3_)) < 0.011 and \
    abs(float(calls_[2][2]["triggerPrice"]) - (100 - tp3_)) < 0.011, (calls_, st3_, tp3_)

# short engine trend exit: a 15m close above EMA20 after the entry closes the short; candles before it do not count
up15_ = [[i * 900_000, 100, 100.2, 99.8, 100 + (0.5 if i == 99 else 0), 1, i * 900_000 + 899_999] for i in range(100)]
o_ = {"opened": 98 * 900_000, "side": "SHORT"}
assert bot.trend_turned(up15_, o_) and not bot.trend_turned(up15_, {**o_, "side": "LONG"})
assert not bot.trend_turned(up15_, {**o_, "opened": 99 * 900_000 + 899_999})  # that close came before the entry

# alerts: without a Telegram token notify() does nothing and never raises
bot.TG_TOKEN = ""
bot.notify("x")

# near-entry alert only once a coin passed trend and pullback checks
assert bot.near_entry("LONG: no fresh 5m close above 1.2") and bot.near_entry("SHORT: 15m RSI 41 out of band")
assert not bot.near_entry("LONG: 1h ADX 12 < 20") and not bot.near_entry("1m spike over 8%")
assert not bot.near_entry("LONG: no 15m pullback bounce at EMA50")

# daily alive alert: due once per KST day from 09:00 KST (00:00 UTC)
assert bot.heartbeat_due(utc(2026, 11, 26, 23, 59), "") == ""                       # 08:59 KST
assert bot.heartbeat_due(utc(2026, 11, 27, 0, 0), "") == "2026-11-27"              # 09:00 KST
assert bot.heartbeat_due(utc(2026, 11, 27, 5, 0), "2026-11-27") == ""              # already sent

# /today summary: totals by income type, realized PnL per symbol
inc = [{"incomeType": "REALIZED_PNL", "income": "3.5", "symbol": "AUSDT"},
       {"incomeType": "REALIZED_PNL", "income": "-1.5", "symbol": "BUSDT"},
       {"incomeType": "REALIZED_PNL", "income": "0.5", "symbol": "AUSDT"},
       {"incomeType": "COMMISSION", "income": "-0.2", "symbol": "AUSDT"},
       {"incomeType": "FUNDING_FEE", "income": "-0.01", "symbol": "BUSDT"}]
p, f, fu, by = bot.summarize_income(inc)
assert (p, f, fu) == (bot.Decimal("2.5"), bot.Decimal("-0.2"), bot.Decimal("-0.01"))
assert by == {"AUSDT": bot.Decimal("4.0"), "BUSDT": bot.Decimal("-1.5")}

# learner: paper trade settles on +1.5% (win), -2% (loss, also when one candle hits both) or after 24h
import learn
# learning keeps to the current market: last 7 days shown beside the kept 30, finished records past 30 days dropped
D_ = 86_400_000
rows_ = [{"t": 40 * D_, "res": "win", "r": 1.4}, {"t": 30 * D_, "res": "loss", "r": -2.1}]
assert learn._line("x", rows_, now=40 * D_ + 1) == "x: 2건, 승률 50%, 평균 -0.35% | 최근 7일 1건, 승률 100%, 평균 +1.40%"
assert learn._line("x", rows_[:1], now=40 * D_ + 1) == "x: 1건, 승률 100%, 평균 +1.40%"  # all recent: one stat
_lt = learn.Learner(os.path.join(_kd, "lt.json"))
now_ms_ = time.time() * 1000
_lt.rows = [{"t": now_ms_ - 31 * D_, "res": "win"}, {"t": now_ms_ - 31 * D_, "res": None}, {"t": now_ms_, "res": "loss"}]
_lt.save()
assert [r["res"] for r in _lt.rows] == [None, "loss"]  # an old finished record goes; an old open one stays
# research data rolls forward: new closed candles join, the ones leaving the 90 days move to the older window
import refresh_data as rd
ms15_ = rd.TF["15m"][0]
now_r = 200 * D_
b_ = now_r - 90 * D_
c15_ = lambda t: [t, 1, 1, 1, 1, 1, t + ms15_ - 1]
rec15_ = {"15m": [c15_(t) for t in range(b_ - 200 * ms15_, now_r - 10 * ms15_, ms15_)]}
old15_ = {"15m": [c15_(t) for t in range(b_ - 150 * D_, b_ - 150 * ms15_, ms15_)]}
rd.roll(rec15_, old15_, [c15_(t) for t in range(now_r - 10 * ms15_, now_r + ms15_, ms15_)], "15m", now_r)
assert rec15_["15m"][0][0] == b_ - 102 * ms15_ and rec15_["15m"][-1][0] == now_r - ms15_  # warm-up kept, forming dropped
assert old15_["15m"][0][0] >= b_ - 136 * D_ and old15_["15m"][-1][0] == b_ - ms15_
assert all(y[0] - x[0] == ms15_ for x, y in zip(old15_["15m"], old15_["15m"][1:]))  # no gap, no overlap
assert [r[0] for r in rd.roll_1m([[0], [60_000]], [[60_000], [120_000], [180_000]], 240_000)] == [0, 60_000, 120_000, 180_000]
rec = {"side": "LONG", "px": 100.0, "t": 1_000_000}
k5 = lambda hi, lo, close=100.0, t=1_000_000: [t, "100", str(hi), str(lo), str(close), "1", t + 299_999]
assert learn.resolve(rec, [k5(101, 99.5)]) is None
assert learn.resolve(rec, [k5(101, 99.5), k5(101.6, 100)]) == ("win", 1.4)
assert learn.resolve(rec, [k5(101.6, 97.9)]) == ("loss", -2.1)
assert learn.resolve({**rec, "side": "SHORT"}, [k5(100.5, 98.4)]) == ("win", 1.4)
assert learn.resolve(rec, [k5(101, 99.5, 100.5, 1_000_000 + 24 * 3600_000)])[0] == "timeout"
import os, tempfile
lp = os.path.join(tempfile.mkdtemp(), "l.json")
lr = learn.Learner(lp)
lr.add("AUSDT", {"side": "LONG"}, 1.0, 1, False)
lr.add("AUSDT", {"side": "LONG"}, 1.0, 2, False)  # same coin and side still open -> ignored
lr.save()
assert len(learn.Learner(lp).rows) == 1
done = [{"side": "LONG", "passed": True, "rsi": 40, "rsi_min": 30, "breakout": True, "adx": 25, "move24": 2,
         "res": "win", "r": 1.4}]
assert "승률 100%" in learn.report(done) and "끝난 1건" in learn.report(done)

# MFI: steady rise on equal volume -> 100, steady fall -> 0
upv = [float(i) for i in range(30)]
assert mfi([x + 1 for x in upv], [x - 1 for x in upv], upv, [1.0] * 30) == 100.0
assert mfi([x + 1 for x in upv[::-1]], [x - 1 for x in upv[::-1]], upv[::-1], [1.0] * 30) < 1

# max leverage read from Binance's bracket list
real_api, bot.api = bot.api, lambda *a, **kw: [{"symbol": "XUSDT", "brackets": [{"initialLeverage": 10}]}]
real_lev, bot.BOOST_LEVERAGE = bot.BOOST_LEVERAGE, 15
assert bot.max_leverage("XUSDT") == 10 and min(bot.leverage_for(bot.Decimal(20), "XUSDT"), bot.max_leverage("XUSDT")) == 10
bot.BOOST_LEVERAGE = real_lev
bot.api = real_api
# owner's choice: no lower leverage once the balance grows
assert bot.leverage_for(bot.Decimal(500), "SOLUSDT") == bot.leverage_for(bot.Decimal(20), "SOLUSDT") == bot.BOOST_LEVERAGE
assert bot.leverage_for(bot.Decimal(500), "BTCUSDT") == bot.MAJOR_BOOST_LEVERAGE

# Supertrend: steady rise -> up, steady fall -> down
from indicators import supertrend
assert supertrend([x + 1 for x in upv], [x - 1 for x in upv], upv) == 1
assert supertrend([x + 1 for x in upv[::-1]], [x - 1 for x in upv[::-1]], upv[::-1]) == -1

# /watch: grouped by reason, closest to entry first, Korean labels
w = bot.watch_report({"t": 0, "rows": [("AUSDT", "LONG: 1h ADX 12 < 20"), ("BUSDT", "SHORT: no fresh 5m close below 1"),
                                       ("CUSDT", "ENTRY SHORT"), ("DUSDT", "LONG: 15m ATR 2.0% not calm"),
                                       ("EUSDT", "NEAR SHORT 60"), ("EUSDT", "LONG: 1h ADX 9 < 20"),
                                       ("FUSDT", "LONG: long wicks: 5 15m wicks of 1+ ATR in 24h")]})
assert w.index("🟢 숏 C: 진입 신호") < w.index("🟡 숏 B: 5분봉 돌파만") < w.index("🟠 숏 E: 조건 통과, 점수만 부족 (60/70점)"), w
assert " A" not in w and " D" not in w and " F" not in w and "6개 중" in w and "쉬는 중" not in w
assert "지금은 없어요" in bot.watch_report({"t": 0, "rows": [("AUSDT", "LONG: 1h ADX 12 < 20")], "block": "뉴스"})

# /next: coins passing every rule now (minus the one held), or a clear "none"
sc_ = {"t": 0, "rows": [("AUSDT", "ENTRY LONG"), ("BUSDT", "SHORT: no fresh 5m close below 1"), ("HUSDT", "ENTRY SHORT")],
       "block": ""}
nx = bot.next_report(sc_, {"HUSDT": {}})
assert "1개" in nx and "롱 AUSDT" in nx and "HUSDT" not in nx and "쉬는 중" not in nx, nx
assert "없어요" in bot.next_report({**sc_, "rows": sc_["rows"][1:2]}, {})
assert "쉬는 중" in bot.next_report({**sc_, "block": "연속 손실로 쉬는 중"}, {})

# long-wick filter: 15m candles in the last 96 whose wick reaches one ATR
calm_ = [[0, 100, 101, 99.5, 100.5, 1, 0]] * 150  # wick 0.5, ATR ~1.5
assert strategy.wick_spikes(calm_) == 0
spiky_ = calm_[:140] + [[0, 100, 104, 99.5, 100.5, 1, 0]] * 3 + calm_[:7]  # 3.5 upper wicks
assert strategy.wick_spikes(spiky_) == 3 and strategy.wick_spikes(spiky_[:-50]) == 0
assert strategy.wick_spikes(calm_[:10] + [[0, 100, 104, 99.5, 100.5, 1, 0]] + calm_[:139]) == 0  # older than 24h

# EMA 9/21/50 stack, the trade's way (the pattern research's one live filter)
up_ = [[0, 0, 0, 0, 100 + i, 0, 0] for i in range(100)]
assert strategy.ema_stack(up_) and not strategy.ema_stack(up_, long=False)
assert strategy.ema_stack(up_[::-1], long=False) and not strategy.ema_stack(up_[::-1])
assert not strategy.ema_stack(up_[:30])  # too short for EMA50
# research detectors (patterns.py): Pattern Atlas double bottom = two lows within 3.5%, neckline 3%+ above, close over it
import patterns
w_ = [100, 98, 96, 94, 95, 97, 99, 101, 99, 97, 95, 94.5, 96, 98, 100, 102, 104, 105, 106]
rows_w = [[0, x, x + 0.2, x - 0.2, x, 1, 0] for x in w_]
db_ = patterns.double_bottoms(*[patterns.cols(rows_w)[i] for i in (1, 2, 3)], patterns.pivots(
    *[patterns.cols(rows_w)[i] for i in (1, 2)], 2, 2)[0])
assert db_.sum() == 1 and db_.argmax() == 15, db_  # first close over the 101.2 neckline
assert not patterns.double_bottoms(*[patterns.cols(rows_w, False)[i] for i in (1, 2, 3)], patterns.pivots(
    *[patterns.cols(rows_w, False)[i] for i in (1, 2)], 2, 2)[0]).any()  # no double top in a W

# /status: live PnL per position, real exchange exit orders, bot vs manual, then the coin scan
risk_ = [{"symbol": "HUSDT", "positionAmt": "-10", "entryPrice": "2.00", "markPrice": "1.98", "leverage": "15",
          "unRealizedProfit": "0.2"},
         {"symbol": "MUSDT", "positionAmt": "1", "entryPrice": "10", "markPrice": "9.9", "leverage": "5",
          "unRealizedProfit": "-0.1"},
         {"symbol": "ZUSDT", "positionAmt": "0", "entryPrice": "0", "markPrice": "3", "leverage": "20",
          "unRealizedProfit": "0"}]
algo_ = {"HUSDT": [{"orderType": "STOP_MARKET", "triggerPrice": "2.0010000"},
                   {"orderType": "TRAILING_STOP_MARKET", "callbackRate": "1.0"}]}
at_ = time.time() - 600
st_ = bot.status_report(sc_, {"HUSDT": {"opened": (at_ - 60) * 1000, "strategy": "숏 B"}}, risk_,
                        lambda s: algo_.get(s, []), "잔고 1 USDT")
assert time.strftime("%m-%d %H:%M", time.gmtime(at_ + 9 * 3600)) + " 진입 (한국시간)" in st_, st_
assert "🟢 숏 HUSDT · 15배\n손익  +0.20 USDT (+15.0%)\n진입  2\n현재  1.98 (가격 +1.00%)" in st_, st_
assert "손절  2.001\n추적  1.0% 되돌리면 청산" in st_ and "전략  숏 B" in st_ and "보유  10분" in st_ and st_.count("─" * 16) == 3
# close alert: hold time, USDT, % on margin and price move
o_ = {"opened": (time.time() - 3 * 3600 - 12 * 60 - 60) * 1000, "lev": 15, "side": "SHORT"}
ct_ = bot.close_text("LINKUSDT", o_, bot.Decimal("1.5"), bot.Decimal("150"), time.time(), "잔고 13.9 USDT")
assert ct_.startswith("💰 LINKUSDT 종료 · 숏 15배\n보유  3시간 12분\n손익  +1.50 USDT"), ct_
assert "수익  +15.0% (증거금 기준), 가격 +1.00%" in ct_ and ct_.endswith("💰 잔고 13.9 USDT")
ct2_ = bot.close_text("XUSDT", {"opened": time.time() * 1000, "lev": "?"}, bot.Decimal("-2"), None, time.time(), "w")
assert ct2_.startswith("🔴 XUSDT 종료 ·\n") and "수익" not in ct2_  # old record without side / fills: no %
assert "📈" not in bot.status_report(sc_, {}, [], lambda s: [], "잔고 1")  # owner's choice: no return line
assert bot.px("9.47629106") == "9.47629" and bot.px("2.0010000") == "2.001" and bot.px("65432.10") == "65432.1"
assert bot.px("0.00012345678") == "0.000123457" and bot.px("100") == "100" and bot.px(0) == "0"
assert bot.held(600) == "10분" and bot.held(173 * 60 + 5) == "2시간 53분" and bot.held(1500 * 60) == "1일 1시간 0분"
assert "🔴 롱 MUSDT" in st_ and "수동 포지션" in st_ and "손절·익절 주문 없음" in st_
assert "ZUSDT" not in st_ and "보고 있는 코인" not in st_ and st_.endswith("잔고 1 USDT")
assert "기다리는 중" in bot.status_report({"t": 0, "rows": []}, {}, risk_[2:], lambda s: [], "")

# trading universe: by volume, BTC/ETH first, minus wide spread, fresh listing, thin volume and abnormal movers
bot.LISTED.update({s: 0 for s in ("BTCUSDT", "ETHUSDT", "AUSDT", "BUSDT", "CUSDT", "DUSDT", "EUSDT")})
bot.LISTED["NEWUSDT"] = int(time.time() * 1000)
tk = [{"symbol": s, "quoteVolume": v, "priceChangePercent": p} for s, v, p in
      [("AUSDT", "9e8", "3"), ("BTCUSDT", "5e8", "1"), ("BUSDT", "8e8", "70"), ("CUSDT", "7e8", "2"),
       ("DUSDT", "6e8", "-1"), ("EUSDT", "1e6", "1"), ("NEWUSDT", "9e9", "5"), ("ETHUSDT", "4e8", "0")]]
rset = {"AUSDT", "BUSDT", "CUSDT", "DUSDT", "EUSDT", "NEWUSDT", "BTCUSDT", "ETHUSDT"}
sp = {"AUSDT": 0.01, "BTCUSDT": 0.001, "BUSDT": 0.01, "CUSDT": 0.5, "DUSDT": 0.02, "EUSDT": 0.01, "NEWUSDT": 0.01,
      "ETHUSDT": 0.001}
real_m, bot.UNIVERSE_MOVERS = bot.UNIVERSE_MOVERS, 0  # volume list alone: the +70% coin is set aside as abnormal (over 60%)
coins_, abn = bot.universe(rset, 0.8, tk, sp)
assert coins_ == ["BTCUSDT", "ETHUSDT", "AUSDT", "DUSDT"] and abn == ["BUSDT"], (coins_, abn)
bot.UNIVERSE_MOVERS = 1  # with the top gainer/loser added: the +70% coin comes back in as a mover
coins_, abn = bot.universe(rset, 0.8, tk, sp)
assert "BUSDT" in coins_ and abn == [], (coins_, abn)
bot.UNIVERSE_MOVERS = real_m
# thin coins: only while their volume spikes (HOT), other filters still apply
bot.UNIVERSE_MOVERS = 0
bot.HOT["EUSDT"] = time.time() + 60
assert "EUSDT" in bot.universe(rset, 0.8, tk, sp)[0]
bot.HOT["EUSDT"] = time.time() - 1
assert "EUSDT" not in bot.universe(rset, 0.8, tk, sp)[0]
bot.UNIVERSE_MOVERS = real_m
h_ = [[0, 0, 0, 0, 0, "10"]] * 25
assert bot.volume_spike({"1h": h_, "5m": [[0, 0, 0, 0, 0, "3"]] * 12})  # 36 in the last hour vs 10 avg
assert not bot.volume_spike({"1h": h_, "5m": [[0, 0, 0, 0, 0, "2"]] * 12})
assert not bot.volume_spike({"1h": h_[:10], "5m": [[0, 0, 0, 0, 0, "3"]] * 12})  # too new
# one position below 100 USDT, two from 100
assert bot.max_positions(bot.Decimal("14.6")) == 1 and bot.max_positions(bot.Decimal("100")) == 1
# positions file: new JSON format and the old one-position text line both load
import tempfile as _tf
of = os.path.join(_tf.mkdtemp(), "ours.txt")
real_of, bot.OURS_FILE = bot.OURS_FILE, of
open(of, "w").write("ELSAUSDT 1795740544726 0 15")
assert bot.load_ours() == {"ELSAUSDT": {"opened": 1795740544726, "lev": "15"}}
open(of, "w").write('{"AUSDT": {"opened": 1, "lev": 15}, "BUSDT": {"opened": 2, "lev": 10}}')
assert list(bot.load_ours()) == ["AUSDT", "BUSDT"]
bot.OURS_FILE = real_of

# momentum A: a 1m close through the 20-candle high on 3x volume, buyers in charge, RSI7 in 55-80, room left
import momentum
# rally paper rule: a quiet coin (24h < +3%) jumping 4%+ in 5 or 15 minutes -> two paper records, never an order
k5_ = [[0, 100, 100, 100, 100, 1]] * 2 + [[0, 100, 104.5, 99.9, 104.2, 1]]
k1h_ = [[0, 0, 0, 0, 103, 1]] * 25  # 24h ago 103 -> +1.2% now: quiet
assert [r["strategy"] for r in momentum.rally({"5m": k5_, "1h": k1h_})] == ["rally 4h hold", "rally TP5/SL2.5"]
assert momentum.rally({"5m": k5_, "1h": [[0, 0, 0, 0, 98, 1]] * 25}) == []      # already +6.3% in 24h: not quiet
assert momentum.rally({"5m": [[0, 100, 101, 99, 101, 1]] * 3, "1h": k1h_}) == []  # only +1%: no rally


def raw(c, h, l, v=1.0, buy=0.5, t=0):  # Binance kline row: quote volume at [7], taker buy quote at [10]
    return [t, str(c), str(h), str(l), str(c), str(v), t + 59_999, str(v * c), "0", "0", str(v * c * buy)]


quiet1 = [raw(100, 100.2, 99.8) for _ in range(24)]
quiet1[12] = raw(100, 100.2, 97.0)  # an older low inside the last 20 candles: the 20-candle range leaves room above the breakout
tail = [raw(c, c + 0.1, c - 0.1) for c in (99.8, 100.0, 99.7, 100.1, 100.2)]
k1m = quiet1 + tail + [raw(100.6, 100.7, 100.2, 3.0, 0.7)]
pa = momentum.breakout(k1m, 1)
assert pa and pa["strategy"] == "A breakout" and pa["tp_pct"] == round(2 * pa["stop_pct"], 3), pa
assert momentum.breakout(k1m, -1) is None
assert momentum.breakout(k1m[:-1] + [raw(100.6, 100.7, 100.2, 1.0, 0.7)], 1) is None  # no volume, no trade
lm2 = learn.Learner(os.path.join(_tf.mkdtemp(), "m.json"))
lm2.add("AUSDT", {"side": "LONG", "strategy": "A breakout"}, 1.0, 1, True)
lm2.add("AUSDT", {"side": "LONG", "strategy": "B volume"}, 1.0, 1, True)  # another strategy: tracked separately
assert len(lm2.rows) == 2
res_ = learn.resolve({"side": "LONG", "px": 100.0, "t": 0}, [[0, "100", "100.9", "99.9", "100.5", "1", 299_999]],
                     0.8, 0.5, 1)
assert res_[0] == "win" and abs(res_[1] - 0.7) < 1e-9  # a record's own +0.8% target

# market.py: CVD from taker-buy volume and session VWAP
import market


def mk(closes, vol=1.0, buy=0.5, t0=0, step=60_000):
    return {"o": [c * 0.999 for c in closes], "h": [c * 1.002 for c in closes], "l": [c * 0.998 for c in closes],
            "c": list(closes), "v": [vol] * len(closes), "qv": [vol * c for c in closes],
            "tbq": [vol * c * buy for c in closes], "t": [t0 + (i + 1) * step - 1 for i in range(len(closes))]}


k = mk([100.0] * 5, buy=0.7)
assert abs(market.cvd(k)[-1] - 5 * 0.4 * 100) < 1e-9
kv = mk([100.0, 102.0, 200.0], step=43_200_000)  # 12h candles: the third starts a new day
vw = market.vwap(kv)
assert abs(vw[1] - 101.0) < 0.01 and abs(vw[2] - 200.0) < 0.01

# indicators
assert ema([5.0] * 30, 10)[-1] == 5.0 and ema([1.0] * 5, 10)[-1] is None
rising = [float(i) for i in range(100)]
assert rsi(rising) == 100.0
assert rsi(rising[::-1]) < 1
assert abs(atr([2.0] * 30, [1.0] * 30, [1.5] * 30) - 1.0) < 1e-9
assert adx([i + 1.0 for i in range(100)], [float(i) for i in range(100)], [i + 0.5 for i in range(100)]) > 90
hs, ls = swings([1, 2, 5, 2, 1, 2, 6, 2, 1], [0, 1, 0.5, 1, 0, 1, 2, 1, 0], 2)
assert [i for i, _ in hs] == [2, 6] and [i for i, _ in ls] == [4]


def row(o, h, l, c, v=1.0):
    return [0, str(o), str(h), str(l), str(c), str(v)]


# strategy: an 8%+ one-minute candle blocks everything
flat = [row(100, 101, 99, 100)] * 300
k = {"4h": flat, "1h": flat, "15m": flat[:100], "5m": flat[:60], "1m": flat[:14] + [row(100, 109, 100, 108)]}
assert strategy.signal(k) == (None, "1m spike over 8%")

# strategy: a flat market has no trend, so it waits at a 1h check
k["1m"] = flat[:15]
side, why = strategy.signal(k)
assert side is None and ("1h" in why or "flat" in why), why

# learning: every live-rule signal is paper-settled with both take-profits, same stop (capped like the bot's)
class _L:
    def __init__(self): self.adds = []
    def add(self, sym, feats, px, t, passed): self.adds.append((sym, feats))
_l = _L()
bot.record_exits(_l, "AUSDT", "LONG", "눌림 돌파", 1.2, 0.4, "10", 15)
assert [(f["strategy"], f["tp"], f["sl"], f["hours"]) for _, f in _l.adds] == \
    [("눌림 돌파 / 익절 +1.5%", 1.5, 1.2, 24), ("눌림 돌파 / 익절 ATR 3배", 1.2, 1.2, 24)], _l.adds
bot.record_exits(_l, "AUSDT", "SHORT", "숏 엔진", 7.0, 0.5, "10", 15)
assert _l.adds[-1][1]["sl"] == 4.0 and _l.adds[-1][1]["tp"] == 1.5  # stop capped at the 15x safety stop

# break-even stop: entry +0.15% for a long, -0.15% for a short
assert bot.breakeven_price("LONG", 100000, "0.10") == "100150"
assert bot.breakeven_price("SHORT", 100000, "0.10") == "99850"

# RSI dip: a long needs RSI <= 45 within 8 bars and <= 60 now; a short mirrors it
falling = [100.0 - i for i in range(99)]
assert strategy.dipped(falling, True) and not strategy.dipped(falling, False)
assert strategy.dipped(rising, False) and not strategy.dipped(rising, True)
assert not strategy.dipped(falling[:-3] + [96.0, 98.0, 99.5], True)  # dipped, but RSI shot past 60 since

# 5m trigger: a swing high of 100.3 among quiet 5m bars, dip at 99 (15m low), then a 100.5 close on 3x volume
quiet = [row(100, 100.2, 99.8, 100, 1)] * 29
highs = [100 + 0.01 * i for i in range(21)] + [100.3] + [100.29 - 0.01 * j for j in range(7)]  # one clear peak
q = [row(100, h, 99.8, 100, 1) for h in highs]
t = strategy.trigger(q + [row(100, 100.6, 99.9, 100.5, 3)], [99.0] * 12, [101.0] * 12, True)
assert t["prior"] == 100.3 and t["fresh"] and t["vol"] == 3 and abs(t["chase"] - 1.52) < 0.01
assert t["stop_pct"] == 1.67  # 100.5 down to just under the 99 dip
t2 = strategy.trigger(q + [row(100, 100.6, 99.9, 100.5, 3)], [99.0] * 12, [101.0] * 12, True, 1.0)
# mid-candle: the closed 5m candles hold a 100.3 swing high; the 2nd minute of the next 5m period closes at 100.5
# on 2 + 2 volume (= 4 in 2 minutes vs a normal 1-per-5m pace) -> fresh break, volume 10x the pace
q5 = q + [row(100, 100.2, 99.9, 100.1, 1), row(100, 100.2, 99.9, 100.1, 1)]  # pivot has 2 lower bars after it
p = 3_000_000  # a 5m period start; the 30 quiet 1m candles before it, then its first two 1m candles
m1 = [[p - (30 - i) * 60_000, "100", "100.2", "99.95", "100.1", "0.2"] for i in range(30)]
m1 += [[p, "100.1", "100.25", "100", "100.2", "2"], [p + 60_000, "100.2", "100.6", "100.1", "100.5", "2"]]
tm = strategy.trigger(q5, [99.0] * 12, [101.0] * 12, True, 0.0, m1)
assert tm["prior"] == 100.3 and tm["fresh"] and tm["vol"] == 10, tm
assert t2["stop_pct"] == 1.77  # a 15m ATR of 1.0 puts the stop 0.25 below the dip, at 98.75
t = strategy.trigger(q + [row(100, 100.2, 99.9, 100.1, 1)], [99.0] * 12, [101.0] * 12, True)
assert not t["fresh"]  # no close above the swing high
tight = [row(100.5, 100.5, 100.45, 100.5, 1)] * 20 + [row(100.5, 100.55, 100.45, 100.5, 1)] + \
    [row(100.5, 100.5, 100.45, 100.5, 1)] * 8
t = strategy.trigger(tight + [row(100.5, 100.7, 100.5, 100.6, 3)], [100.5] * 12, [101.0] * 12, True)
assert t["stop_pct"] == strategy.MIN_STOP_PCT  # dip too close: stop kept at least 0.6% away

# BTC filter: a steady BTC uptrend agrees with longs only
btc_up = [row(100 + i, 101 + i, 99 + i, 100 + i) for i in range(299)]
assert strategy.btc_agrees(btc_up, 1) and not strategy.btc_agrees(btc_up, -1)

# take profit early: a 5m close under the 5m EMA 20 ends a long's push, not a short's
up = [row(100 + i, 101 + i, 99 + i, 100 + i) for i in range(59)]
assert not strategy.fading(up, "LONG") and strategy.fading(up, "SHORT")
assert strategy.fading(up[:-1] + [row(158, 158, 120, 120)], "LONG")
assert strategy.strength(up) > 50

# entry guard: a 15m close below EMA50 - 0.5 ATR blocks a long, not a short
assert not strategy.broken(flat[:100], "LONG", strategy.ENTRY_BREAK_ZONE)
dump = flat[:99] + [row(100, 100, 98, 98)]
assert strategy.broken(dump, "LONG", 0.5) and not strategy.broken(dump, "SHORT", 0.5)
# early exit needs a deeper break: EMA50 - 1.5 ATR
assert not strategy.broken(dump, "LONG")
assert strategy.broken(flat[:99] + [row(100, 100, 95, 95)], "LONG")

# order book walk: a market buy eats asks in order; with a limit it stops at the cap (an IOC order)
asks = [["100.0", "1"], ["100.1", "1"], ["100.5", "5"]]
assert market.walk_book(asks, 1.5, 1) == (1.5, (100 + 0.5 * 100.1) / 1.5)
assert market.walk_book(asks, 5, 1, 100.1) == (2.0, 100.05)
assert market.walk_book([["99.9", "2"], ["99.8", "2"]], 3, -1, 99.85) == (2.0, 99.9)  # sell side: bids

from decimal import Decimal

# real-time engine: CVD from real trades, provisional features, the 100-point score, gates, timing, paper fills
import realtime as rt

rc = rt.Coin("XUSDT")
rc.load([[i * 60_000, 100.0, 100.2, 99.8, 100.0, 10.0, i * 60_000 + 59_999, 1000.0, 1, 5.0, 500.0]
         for i in range(60)])
assert rc.ready and abs(rc.pv / rc.vv - 100.0) < 1e-9
rc.close([61 * 60_000] + [100.0] * 4 + [1.0, 0, 100.0, 1, 0.5, 50.0])  # minute 60 missing: reload
assert not rc.ready
rc.load([[i * 60_000, 100.0, 100.2, 99.8, 100.0, 10.0, i * 60_000 + 59_999, 1000.0, 1, 5.0, 500.0]
         for i in range(60)])
base = 3600  # second 3600 = minute 60, the forming candle
for sec in range(base - 180, base - 15):  # 3 quiet minutes, buyers and sellers even
    rc.on_trade(sec * 1000, 100.0, 0.05, False)
    rc.on_trade(sec * 1000 + 1, 100.0, 0.05, True)
for i, sec in enumerate(range(base - 15, base)):  # then 15 s of buyers lifting the price through the 100.2 high
    rc.on_trade(sec * 1000, 100.0 + 0.025 * i, 1.0 + 0.2 * i, False)
rc.cur = [base * 1000, 100.0, 100.4, 99.9, 100.35, 30.0, base * 1000 + 59_999, 3000.0, 50, 25.0, 2500.0]
rc.bids, rc.asks = [(100.34, 100.0)], [(100.36, 30.0), (100.37, 30.0)]
fx = rt.features(rc, base)
assert fx["cvd15"] > 0 and fx["chg5"] > 0 and fx["v60"] > 1.5 * fx["vavg"] and fx["obi"] > 0.55, fx
sc, hits = rt.score(fx, 1, 0.2)
assert sc >= rt.ENTER and "고점 돌파" in hits and "CVD 가속" in hits, (sc, hits)
assert rt.score(fx, -1, 0.2)[0] < rt.WATCH
assert rt.phase(fx, 1) == "돌파 순간"
st, tk = rt.exits(fx, 1, 15)
assert 0.6 < st < 0.65 and tk == 1.5  # 100.35 down to the 5-candle low 99.8 minus 0.2 ATR
assert rt.order_plan(fx, rc.asks, 1, 1.0)[0] == "MARKET"
assert rt.order_plan(fx, [(100.36, 0.2), (101.0, 9.0)], 1, 1.0)[:2] == ("IOC", 0.2)  # thin book: IOC part fill
bot.VOLUME_24H["XUSDT"] = 1e9
why, order = rt.gates(rc, fx, 1, 50.0, ("0.001", "0.01", Decimal(5)), {}, "")
assert why == "" and order[0] == "MARKET", why
assert rt.gates(rc, fx, 1, 50.0, ("0.001", "0.01", Decimal(5)), {"XUSDT": {}}, "")[0] == "이미 포지션 있음"
assert rt.gates(rc, fx, 1, 5000.0, ("0.001", "0.01", Decimal(5)), {}, "")[0] == "호가 얇음"
assert rt.timing(fx, 1, sc, st) == ""
assert rt.timing({**fx, "chg5": -0.01}, 1, sc, st) == "5초 가격 역행"
assert rt.timing({**fx, "px": fx["e9"] + 3 * fx["atr"]}, 1, 85, st) == "EMA9에서 너무 멂"  # RSI never checked
pp = rt.Paper(os.path.join(_tf.mkdtemp(), "rt.csv"))
pp.open["XUSDT"] = {"symbol": "XUSDT", "side": "LONG", "s": 1, "t_ms": 1000, "exp_px": 100.0, "mid": 99.99,
                    "stop_pct": 0.5, "take_pct": 1.5}
pp.on_trade("XUSDT", 1100, 99.0)  # inside the order latency: no fill yet
pp.on_trade("XUSDT", 1300, 99.9)  # fills, but never better than the book walk
assert pp.open["XUSDT"]["entry_px"] == 100.0
pp.on_trade("XUSDT", 2000, 99.4)  # through the 99.5 stop
assert not pp.open and "stop" in open(pp.path, encoding="utf-8").read()

# short engine: pivots, cloud, risk rules, state machine (pre-breakdown -> break entry -> cooldown -> retest), report
import short_engine as se

D_ = 86_400_000
h1r = [[9 * D_ + i * 3_600_000, "100", "110" if i == 5 else "105", "90" if i == 7 else "95", "100", "1", 0, "100", 0,
        "0", "50"] for i in range(24)] + [[10 * D_ + i * 3_600_000, "100", "101", "99", "100", "1", 0, "100", 0, "0",
                                           "50"] for i in range(3)]
assert se.pivots(se.cols(h1r)) == {"P": 100, "R1": 110, "R2": 120, "R3": 130, "S1": 90, "S2": 80, "S3": 70}
assert se.ichimoku([2.0] * 80, [1.0] * 80, 79) == (1.5, 1.5, 1.5, 1.5)
# the risk rules and state machine below are checked at the original stop settings; the live ones after
live_stops, (se.STOP_FLOOR_ATR, se.TP_R) = (se.STOP_FLOOR_ATR, se.TP_R), (0.5, None)
xs_ = {"px": 100.0, "a15": 0.4, "next_support": 97.0, "crashed": False, "move24": 3.0, "hi1h": 100.5}
assert se.plan({**xs_, "hi1h": 101.0}, "저항 거부 즉시", 100.5, 4.0)[1].startswith("늦음")  # 2.5 ATR off the high
assert se.plan({**xs_, "hi1h": 101.0}, "재테스트 실패", 100.5, 4.0)[0] == 0.5  # a failed retest may come late
assert se.plan({**xs_, "move24": 1.5}, "저항 거부 즉시", 100.5, 4.0)[1].startswith("변동성 부족")  # too calm a coin
assert se.plan(xs_, "저항 거부 즉시", 100.5, 4.0) == (0.5, None)
assert se.plan(xs_, "저항 거부 즉시", 101.0, 4.0)[1].startswith("순손익비")       # 1% stop: 1.36/1.14 < 1.5
assert se.plan({**xs_, "next_support": 99.5}, "저항 거부 즉시", 100.5, 4.0)[1] == "다음 지지선이 너무 가까움"
assert se.plan({**xs_, "crashed": True}, "이탈 직후", 100.5, 4.0)[1] == "이미 과도하게 하락 (관찰)"
assert se.plan({**xs_, "crashed": True}, "재테스트 실패", 100.5, 4.0)[0] == 0.5  # a failed retest is not a chase
assert "청산 안전선" in se.plan(xs_, "저항 거부 즉시", 110.0, 4.0)[1]
real_se = (se.context, se.ichimoku_setup, se.pivot_setup, se.supply_setup)
se.ichimoku_setup = se.pivot_setup = se.supply_setup = lambda x: (None, "없음")
bx = {"px": 99.5, "a15": 0.4, "low_break": True, "cvd_down": True, "sell_up": True, "sell_surge": False,
      "early_count": 5, "combo": False, "support": 99.0, "m1": {"c": [99.6, 99.6], "h": [99.7, 99.7]},
      "pivots": {"R2": 120.0, "R3": 130.0}, "hi1h": 99.55, "hi4h": 100.5, "hi24h": 101.0, "cloud_top": 103.0,
      "cloud_bot": 102.0, "e9_down": True, "down5": True, "rsi_div": True, "btc_down": True, "next_support": 97.0,
      "crashed": False, "drop30_pct": 0.5, "near_res": False, "move24": 3.0}
cur_x = dict(bx)
se.context = lambda k, b, oi=None: dict(cur_x)
T0 = 10 * D_
assert se.evaluate("SUSDT", {}, -0.1, 4.0, now=T0) is None and se.STATE["SUSDT"]["s"] == "PRE_BREAKDOWN"
cur_x.update(px=98.8, early_count=2, m1={"c": [99.5, 98.8], "h": [99.6, 98.85]})  # through the 99.0 support
ls_ = learn.Learner(os.path.join(_tf.mkdtemp(), "s.json"))
br = se.evaluate("SUSDT", {}, -0.1, 4.0, now=T0 + 60_000, learner=ls_, book_fn=lambda s: 0.6)  # 70: a real short
assert br["strategy"] == "숏 C 조기 붕괴 / 이탈 직후" and br["score"] == 70 and br["timing"] == "하락 확인 후", br
assert se.STATE["SUSDT"]["s"] == "ENTRY_READY"
se.pivot_setup = lambda x: ("저항 거부 즉시", 99.3, {"level": "R2"})  # plus an R2 rejection: 85
cur_x.update(px=98.95, m1={"c": [98.9, 98.95], "h": [98.9, 98.99]})
sh = se.evaluate("SUSDT", {}, -0.1, 4.0, "포지션 자리 없음", now=T0 + 120_000, learner=ls_)  # still returned, for /next
assert sh["strategy"] == "숏 B 피벗 R2/R3 / 저항 거부 즉시" and sh["score"] == 85 and sh["timing"] == "하락 전", sh
assert abs(sh["stop_pct"] - 0.354) < 1e-9 and se.STATE["SUSDT"]["s"] == "ENTRY_READY"
lc, lb = ls_.rows  # learning: every setup once per coin and strategy, with its case labels
assert lc["strategy"] == "C 조기 붕괴" and lc["gate"] == "통과" and lc["live"] and lc["ask_share"] == 0.6, lc
assert lb["strategy"] == "B 피벗 R2/R3" and lb["score"] == 85 and not lb["live"] and lb["sl"] == 0.354, lb
se.entered("SUSDT", sh, now=T0 + 120_000)
assert se.STATE["SUSDT"]["s"] == "SHORT_ENTRY"
nx2 = se.evaluate("SUSDT", {}, -0.1, 4.0, "이미 보유", now=T0 + 180_000)  # B cools down; C's failed retest fires
assert nx2["strategy"] == "숏 C 조기 붕괴 / 재테스트 실패" and nx2["stop_pct"] == 0.3, nx2
# SOLO strategies may fire below ENTER_SCORE (none now: A alone lost); checked by putting A in it for the test
real_solo, se.SOLO = se.SOLO, ("A 일목 구름",)
se.STATE.clear()
weak = {**bx, "low_break": False, "cvd_down": False, "sell_up": False, "sell_surge": False, "e9_down": False,
        "down5": False, "rsi_div": False, "btc_down": False, "early_count": 0}
cur_x.clear(); cur_x.update(weak)
se.ichimoku_setup = lambda x: ("구름 하향 이탈", x["px"] + 0.35, {})
se.pivot_setup = lambda x: (None, "없음")
solo = se.evaluate("TUSDT", {}, 0.0, 4.0, now=T0 + 10 * D_)
assert solo and solo["strategy"].startswith("숏 A 일목 구름") and solo["score"] < se.ENTER_SCORE, solo
se.ichimoku_setup = lambda x: (None, "없음")
se.supply_setup = lambda x: ("저항 거부 즉시", x["px"] + 0.35, {})
assert se.evaluate("UUSDT", {}, 0.0, 4.0, now=T0 + 10 * D_) is None  # D alone at a low score: still no
se.SOLO = real_solo
se.context, se.ichimoku_setup, se.pivot_setup, se.supply_setup = real_se
se.STOP_FLOOR_ATR, se.TP_R = live_stops
# live stops: at least 1.5 x 15m ATR, take-profit 2 x the stop (stops under ~0.7% fail the reward/risk rule)
assert (se.STOP_FLOOR_ATR, se.TP_R) == (1.5, 2.0)
assert se.plan({**xs_, "a15": 0.6}, "저항 거부 즉시", 100.5, 4.0) == (0.9, None) and se.tp_for(0.9) == 1.8
assert se.plan(xs_, "저항 거부 즉시", 100.5, 4.0)[1].startswith("순손익비")  # 0.6% stop, 1.2% target: not worth it
srep = se.report([{**lc, "res": "win", "r": 1.4}, {**lb, "res": "loss", "r": -0.454},
                  {**lc, "gate": "순손익비", "ask_share": 0.4, "res": "loss", "r": -0.5}])
assert "끝난 3건" in srep and "실거래 조건 통과: 2건, 승률 50%" in srep and "위험 규칙에 막힘: 순손익비: 1건" in srep, srep
assert "호가 매도 우위 55%+: 1건" in srep and "점수 85~100: 1건" in srep, srep

# 4h cloud strategy (cloud.py; matched research_cloud.py on all 378 cached 4h signals): an uptrend whose bands narrow
# to the end, then a close through the upper band. Short = the same chart inverted (1/price keeps % moves mirrored).
import cloud
cup_, prev_ = [], None
for i in range(299):
    c_ = 100 + 0.2 * i + 1.5 * (1 - i / 298) * (-1) ** i + (3 if i == 298 else 0)
    cup_.append([i * 14_400_000, prev_ or c_, c_ + 0.1, c_ - 0.1, c_, 1, i * 14_400_000 + 14_399_999])
    prev_ = c_
cdn_ = [[r[0], 1e4 / r[1], 1e4 / r[3], 1e4 / r[2], 1e4 / r[4], 1, r[6]] for r in cup_]
t_ = cup_[-1][6] + 60_000
sig_ = cloud.signal(cup_, cup_[-1][4], t_)
assert sig_["side"] == "LONG" and sig_["hold_min"] == 96 * 60 and abs(sig_["tp_pct"] - 2 * sig_["stop_pct"]) < 0.002, sig_
assert cloud.signal(cdn_, cdn_[-1][4], t_)["side"] == "SHORT"
assert cloud.signal(cup_, cup_[-1][4], t_ + 15 * 60_000) is None  # 16 minutes after the close: too late
assert cloud.signal(cup_[:-1], cup_[-2][4], cup_[-2][6] + 60_000) is None  # inside the bands: no break
assert cloud.signal(cup_, cup_[-1][4] * (1 + sig_["stop_pct"] / 100), t_) is None  # price ran: reward < risk now

# ---------- SUPERTREND / LONG_HUNTER engines (owner's specs 2026-11-28) ----------
import random as _rnd
import engines, long_hunter, paper, supertrend as stx, supertrend_engine as ste
M5 = 300_000


def kl_(closes, t0=0, wick=0.3):
    """Binance-shaped 5m rows: open = previous close."""
    rows, prev = [], closes[0]
    for i, c in enumerate(closes):
        t = t0 + i * M5
        rows.append([t, str(prev), str(max(prev, c) + wick), str(min(prev, c) - wick), str(c), "10", t + M5 - 1, "0", 0,
                     "6", "0", "0"])
        prev = c
    return rows


def tv_ref(c5, period, mult):
    """Independent TradingView-rule Supertrend for the check (SMA-seeded Wilder ATR, previous final band)."""
    _, _, h, l, c, _, _ = zip(*c5)
    tr = [h[0] - l[0]] + [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, len(c))]
    out, atr, up, dn, d = [], None, None, None, 1
    for i in range(len(c)):
        if i < period - 1:
            out.append(None)
            continue
        atr = sum(tr[:period]) / period if atr is None else (atr * (period - 1) + tr[i]) / period
        hl2 = (h[i] + l[i]) / 2
        u, w = hl2 - mult * atr, hl2 + mult * atr
        up1, dn1 = (u, w) if up is None else (up, dn)
        u = max(u, up1) if up is not None and c[i - 1] > up1 else u
        w = min(w, dn1) if dn is not None and c[i - 1] < dn1 else w
        if up is not None:
            d = 1 if d == -1 and c[i] > dn1 else -1 if d == 1 and c[i] < up1 else d
        up, dn = u, w
        out.append(d)
    return out


# 7. the live calculation equals an independent implementation (backtests import the same supertrend.series)
_rnd.seed(7)
walk_, x_ = [], 100.0
for _ in range(600):
    x_ *= 1 + _rnd.gauss(0, 0.004)
    walk_.append(round(x_, 4))
cw_ = stx.clean(kl_(walk_), M5, 10 ** 12)
for per_, mu_ in ((10, 3.0), (7, 2.0), (14, 4.0)):
    mine_ = [d for _, _, d in stx.series(cw_, per_, mu_)]
    ref_ = tv_ref(cw_, per_, mu_)
    assert all(a == b for a, b in zip(mine_, ref_) if a is not None), (per_, mu_)
    assert mine_[:3 * per_] == [None] * (3 * per_)  # warm-up: no direction yet
    # live sees only the last ENGINE_LIMIT - 1 closed candles; its directions match the full history the backtest uses
    win_ = [d for _, _, d in stx.series(cw_[-(bot.ENGINE_LIMIT - 1):], per_, mu_)]
    assert win_[-150:] == mine_[-150:], (per_, mu_)
# clean(): sorted, duplicates once, the forming candle dropped, short gaps filled flat, long gaps restart
rows_c = kl_([100, 101, 102, 103])
assert [r[0] for r in stx.clean(rows_c[::-1] + rows_c[1:2], M5, 4 * M5)] == [0, M5, 2 * M5, 3 * M5]
assert len(stx.clean(rows_c, M5, 4 * M5 - 1)) == 3  # the last candle has not closed
gap_ = stx.clean(rows_c[:1] + kl_([105], t0=3 * M5), M5, 10 ** 12)
assert [r[0] for r in gap_] == [0, M5, 2 * M5, 3 * M5] and gap_[1][4] == gap_[1][1] == 100.0
assert len(stx.clean(rows_c[:1] + kl_([105], t0=50 * M5), M5, 10 ** 12)) == 1

# 1 / 2. one SHORT at the turn down, one LONG at the turn up, checked candle by candle as the bot sees them
vee_ = [100 + i * 0.5 for i in range(60)] + [130 - i * 1.0 for i in range(40)] + [90 + i * 1.0 for i in range(40)]
rows_v = kl_(vee_)
cfg_ = {**ste.DEFAULTS, "long": True}
sigs_ = []
for n_ in range(40, len(rows_v) + 1):  # every moment right after a candle closed
    cands_ = stx.clean(rows_v[:n_], M5, n_ * M5)
    s_ = ste.evaluate(cands_, stx.series(cands_, 10, 3.0), cfg_, {})
    if s_:
        sigs_.append((n_, s_["side"]))
assert [s for _, s in sigs_] == ["SHORT", "LONG"], sigs_
assert ste.DEFAULTS["long"] is False and ste.INSTANCES["supertrend"] == {"long": True} and     ste.INSTANCES["supertrend_3m"] == {"timeframe": "3m", "long": True}
assert set(engines.NEW) == {"supertrend", "supertrend_3m", "supertrend_3m_bounce", "long_hunter", "combo_a", "combo_b", "combo_c", "combo_d", "combo_e", "combo_f", "combo_f_live", "combo_g", "combo_h", "tv_a", "tv_b", "btc_dip", "ml_short"}  # separate records
# 3. the candle still forming never gives a signal: the same rows a moment before the turning candle closes
n_short = sigs_[0][0]
cands_ = stx.clean(rows_v[:n_short], M5, n_short * M5 - 1)
assert ste.evaluate(cands_, stx.series(cands_, 10, 3.0), cfg_, {}) is None
# 4. no second entry in the same trend (same candle or later); a new turn may be traded again
cands_ = stx.clean(rows_v[:n_short], M5, n_short * M5)
st_ = stx.series(cands_, 10, 3.0)
s_ = ste.evaluate(cands_, st_, cfg_, {})
assert ste.evaluate(cands_, st_, cfg_, {s_["trend"]: True}) is None
assert s_["close"] < s_["line"] and s_["entry_type"] == "전환"
# confirmation 'next': the turn plus one more candle closing the same way
nxt_ = stx.clean(rows_v[:n_short + 1], M5, (n_short + 1) * M5)
assert ste.evaluate(nxt_, stx.series(nxt_, 10, 3.0), {**cfg_, "confirmation": "next"}, {})["side"] == "SHORT"
assert ste.evaluate(cands_, st_, {**cfg_, "confirmation": "next"}, {}) is None
# stops / take-profit from ATR, too-wide stops refused
assert ste.levels("SHORT", 100.0, 1.0, cfg_) == (102.0, None, 2.0)
assert ste.levels("LONG", 100.0, 1.0, {**cfg_, "tp_r": 2.0})[1] == 104.0
assert ste.levels("SHORT", 100.0, 3.0, cfg_) is None  # 6% > max_stop_pct 4%

# 5. opposite signal: the open short closes on the turn up first, only then can a long open (paper book)
pb_path = os.path.join(_kd, "pb.json")
pb_ = paper.PaperBook(pb_path)
pb_.open("XUSDT", "SHORT", 100.0, 0, 102.0, None, None, {"tf": "5m"})
n_long = sigs_[1][0]
cl_ = stx.clean(rows_v[:n_long], M5, n_long * M5)
assert ste.exit_now(cl_, stx.series(cl_, 10, 3.0), "SHORT")
rec_ = pb_.update("XUSDT", [], exit_at=(n_long * M5, 95.0))
assert rec_["why"] == "전략 청산" and round(rec_["net"], 2) == round(5.0 - 0.14, 2) and not pb_.open_pos
# paper book: stop first when one candle reaches both, trailing stop follows the best price, take-profit
pb_.open("YUSDT", "LONG", 100.0, 0, 98.0, 104.0, None, {})
assert pb_.update("YUSDT", [(0, 100, 105, 97, 100)])["why"] == "손절"
pb_.open("ZUSDT", "LONG", 100.0, 0, 98.0, None, 2.0, {})
assert pb_.update("ZUSDT", [(0, 100, 103, 99.5, 102.5)]) is None
assert pb_.update("ZUSDT", [(60_000, 102.5, 102.6, 100.9, 101)])["exit_px"] == 101.0  # 103 - 2 = 101 trailing stop
pb_.open("WUSDT", "SHORT", 100.0, 0, 102.0, 96.0, None, {})
assert pb_.update("WUSDT", [(0, 100, 100.5, 95.5, 96)])["why"] == "익절"
assert pb_.stats()["n"] == 4 and "최근 7일" in pb_.report("t")
# 6. restart: the traded trend is on disk, so the same trend is not entered again after a restart
pb_.trends["XUSDT"] = {s_["trend"]: True}
pb_.save()
assert ste.evaluate(cands_, st_, cfg_, paper.PaperBook(pb_path).trends["XUSDT"]) is None
# 6. an unclear order result is looked up, never ordered again; a clear rejection is not looked up
assert bot.uncertain(OSError("timed out")) and bot.uncertain(RuntimeError("POST /fapi/v1/order -> 503 x"))
assert not bot.uncertain(RuntimeError("POST /fapi/v1/order -> 400 {\"code\":-2019}"))
orders_, real_w_, real_a_, real_dry_ = [], bot.write, bot.api, bot.DRY_RUN
bot.DRY_RUN = False
def _w(m, p, params):
    orders_.append(p)
    if p == "/fapi/v1/order":
        raise OSError("timed out")
    return {}
bot.write = _w
bot.api = lambda m, p, params=None, signed=False, base=None: (
    {"status": "FILLED", "avgPrice": "10", "executedQty": "1"} if p == "/fapi/v1/order" else
    [{"orderType": "STOP_MARKET"}] if p == "/fapi/v1/openAlgoOrders" else {})
real_notify_ = bot.notify
bot.notify = lambda t: None
assert bot.open_position("QUSDT", "SHORT", 10, "1", ("1", "0.01", _D(5)), None, 10, 2.0, "t")
assert orders_.count("/fapi/v1/order") == 1  # the market order was sent once, then found
bot.api = lambda m, p, params=None, signed=False, base=None: (_ for _ in ()).throw(RuntimeError("-> 400 -2013 none"))
orders_.clear()
try:
    bot.open_position("QUSDT", "SHORT", 10, "1", ("1", "0.01", _D(5)), None, 10, 2.0, "t")
    raise AssertionError("must not continue without the order")
except RuntimeError as e_:
    assert "not retried" in str(e_) and orders_.count("/fapi/v1/order") == 1
# the stop must be listed on the exchange, else the position is closed right away
bot.write = lambda m, p, params: orders_.append((p, dict(params))) or {"status": "FILLED", "avgPrice": "10"}
bot.api = lambda m, p, params=None, signed=False, base=None: [] if p == "/fapi/v1/openAlgoOrders" else {}
orders_.clear()
try:
    bot.open_position("QUSDT", "LONG", 10, "1", ("1", "0.01", _D(5)), 2.0, 10, 2.0, "t")
    raise AssertionError("no stop listed must fail")
except RuntimeError:
    assert orders_[-1][1].get("reduceOnly") == "true"  # closed at once
bot.write, bot.api, bot.DRY_RUN, bot.notify = real_w_, real_a_, real_dry_, real_notify_
# exit prices without a take-profit
assert bot.exit_prices("SHORT", 100, "0.01", None, 2.0) == ("102", None)

# live engine exits: Supertrend turn after the entry, and the bot-kept ATR trailing stop
o_st = {"st_exit": {"tf": "5m", "period": 10, "mult": 3.0}, "side": "SHORT", "opened": 0}
assert bot.st_exit_due(rows_v[:n_long], o_st, n_long * M5)
assert not bot.st_exit_due(rows_v[:n_long], {**o_st, "opened": n_long * M5}, n_long * M5)  # turn came before entry
o_tr = {"side": "LONG", "trail": 2.0, "best": 100.0}
assert not bot.trail_hit(o_tr, 103.0) and o_tr["best"] == 103.0 and bot.trail_hit(o_tr, 100.9)

# LONG_HUNTER: weighted score, entry types, no chasing, with / without Supertrend
lh_ = {**long_hunter.DEFAULTS}
cl_ = [100 + i * 0.3 for i in range(117)]
cl_ += [cl_[-1] - 1.5, cl_[-1] - 2.0, cl_[-1] - 1.0]  # a dip to EMA 20 and a green candle back up
rows_lh = kl_(cl_, wick=1.0)
for i_, r_ in enumerate(rows_lh):  # volume 3x on the last candle
    r_[5], r_[9] = ("30", "18") if i_ == len(rows_lh) - 1 else ("10", "6")
cu_ = stx.clean(rows_lh, M5, 10 ** 12)
stu_ = stx.series(cu_, 10, 3.0)
sig_l, score_l, _ = long_hunter.evaluate(cu_, stu_, lh_)  # backtest form: no order book / OI, weights rescaled
assert (sig_l["entry_type"], score_l) == ("pullback", 76) and "supertrend" in sig_l["hits"], sig_l
assert long_hunter.evaluate(cu_, stu_, {**lh_, "chase_atr": 1.0})[2].startswith("추격 제한")  # 2.4 ATR over the line
assert long_hunter.evaluate(cu_, stu_, {**lh_, "rsi_max": 70})[2].startswith("추격 제한")
calls_ = []
ob_ = lambda: calls_.append("ob") or 0.6
oi_ = lambda: calls_.append("oi") or 1.0
assert long_hunter.evaluate(cu_, stu_, {**lh_, "enter_score": 101}, ob_, oi_)[0] is None and calls_ == []  # not fetched
assert long_hunter.evaluate(cu_, stu_, lh_, ob_, oi_)[1] == 80 and calls_ == ["ob", "oi"]  # 65 + 10 + 5 of 100
no_st = long_hunter.evaluate(cu_, stu_, {**lh_, "use_supertrend": False})
assert no_st[0]["entry_type"] == "pullback" and no_st[1] == 69 and "supertrend" not in no_st[0]["hits"]
assert long_hunter.evaluate(cu_, stu_, {**lh_, "use_supertrend": False,
                                        "entry_types": ["supertrend_flip", "supertrend_retest"]})[2] == "진입 유형 없음"

# switches: existing strategies stay live, new engines start in paper; live needs '확인'
real_dir_ = engines.DIR
engines.DIR = os.path.join(_kd, "engine_config")
assert engines.mode("pullback") == "live" and engines.mode("supertrend") == "paper"
assert engines.config("supertrend_3m")["timeframe"] == "3m" and engines.config("supertrend_3m")["long"]
assert os.path.exists(engines.path("supertrend"))
assert "확인" in bot.engine_command("엔진 supertrend live") and engines.mode("supertrend") == "paper"
assert bot.engine_command("엔진 supertrend off") == "✅ supertrend: 꺼짐" and engines.mode("supertrend") == "off"
assert "live/off" in bot.engine_command("엔진 cloud paper")  # existing strategies have no paper mode
assert bot.engine_command("엔진 supertrend live 확인").endswith("실거래") and engines.mode("supertrend") == "live"
# /status chart: a valid PNG with the levels drawn in their colours, and the caption for a short in profit
import chart, struct as _st, zlib as _zl
png_ = chart.render(cu_[-60:], [(cu_[-1][4], chart.UP, "T"), (None, chart.DOWN, "S")], stu_[-60:], entry_t=cu_[-10][0])
assert png_[:4] == bytes([0x89, 0x50, 0x4E, 0x47]) and _st.unpack(">II", png_[16:24]) == (chart.W, chart.H)
raw_ = _zl.decompress(png_[png_.index(b"IDAT") + 4:png_.index(b"IEND") - 8])
assert bytes(chart.UP) in raw_ and bytes(chart.BG) in raw_
real_rows_ = bot.engine_rows
bot.engine_rows = lambda sym, tf: rows_lh
png2_, cap_ = bot.position_chart({"symbol": "QUSDT", "positionAmt": "-3", "entryPrice": "134", "markPrice": "133",
                                  "leverage": "15"}, {"opened": cu_[-5][0]},
                                 [{"orderType": "STOP_MARKET", "triggerPrice": "136"}], 10 ** 12)
bot.engine_rows = real_rows_
assert png2_[:4] == bytes([0x89, 0x50, 0x4E, 0x47]) and cap_.startswith("🟢 숏 QUSDT · 15배 · 가격 +0.75%") and "진입 시각" in cap_, cap_
sent_ = []
real_url_, bot.urlopen = bot.urlopen, lambda req, timeout=0: sent_.append(req) or type("R", (), {"close": lambda self: None})()
real_tok_, real_chat_ = bot.TG_TOKEN, bot.TG_CHAT
bot.TG_TOKEN, bot.TG_CHAT = "x", "1"
bot.notify_photo(png2_, cap_)
bot.urlopen, bot.TG_TOKEN, bot.TG_CHAT = real_url_, real_tok_, real_chat_
assert sent_[0].full_url.endswith("/sendPhoto") and png2_ in sent_[0].data and "multipart/form-data" in sent_[0].headers["Content-type"]

# Binance 429: every request pauses for Retry-After instead of hammering on (that gets the IP banned)
import io as _io
from urllib.error import HTTPError as _HE
calls_429 = []
def _u429(req, timeout=0):
    calls_429.append(req)
    raise _HE(req.full_url, 429, "Too many", {"Retry-After": "30"}, _io.BytesIO(b'{"code":-1003}'))
real_url2_, bot.urlopen = bot.urlopen, _u429
for _ in range(2):
    try:
        bot.api("GET", "/fapi/v1/time")
    except RuntimeError as e_:
        last_e = str(e_)
assert len(calls_429) == 1 and "pause" in last_e and 25 < bot.BACKOFF[0] - time.time() <= 30
bot.urlopen, bot.BACKOFF[0] = real_url2_, 0.0

# 3m bounce long: only on a coin down 3.4%+ in 24h while BTC rose 0.24%+ in the last hour
cb_ = ste.INSTANCES["supertrend_3m_bounce"]
assert bot.context_ok(cb_, "LONG", 0.3, -5.0) and not bot.context_ok(cb_, "LONG", 0.2, -5.0)
assert not bot.context_ok(cb_, "LONG", 0.3, -2.0) and not bot.context_ok(cb_, "LONG", None, -5.0)
assert bot.context_ok({}, "SHORT", None, None)  # engines without filters pass
assert "supertrend_3m_bounce" in engines.NEW and cb_["short"] is False
k_ctx = {"1h": [[0, "0", "110", "90", "100"]] * 24, "5m": [[0, "0", "0", "0", "100"]] * 12, "1m": [[0, "0", "0", "0", "95"]]}
cx_ = bot.market_context(k_ctx, 0.5, {"atr": 0.5, "close": 95.0})
assert (cx_["move24h"], cx_["move1h"], cx_["range_pos"], cx_["btc_move1h"]) == (-5.0, -5.0, 0.25, 0.5), cx_
assert bot.context_ok(cb_, "LONG", cx_["btc_move1h"], cx_["move24h"])

# owner's rule: in profit but slow -> close (per strategy; off until set)
o_sp = {"engine": "pullback", "opened": 0}
assert not bot.slow_profit_due(o_sp, 1.0, 10 ** 9)  # off by default
cfg_pb = engines.config("pullback")
engines.save("pullback", {**cfg_pb, "slow_profit_min": 60, "slow_profit_pct": 0.3})
assert bot.slow_profit_due(o_sp, 0.5, 60_000 + 60 * 60_000) and not bot.slow_profit_due(o_sp, 0.5, 60 * 60_000)
assert not bot.slow_profit_due(o_sp, 0.2, 10 ** 9)  # not enough profit
assert bot.slow_profit_due({"strategy": "pullback", "opened": 0}, 0.5, 10 ** 9)  # an older record without the tag
assert not bot.slow_profit_due({"strategy": "수동→봇 인계", "opened": 0}, 5.0, 10 ** 9)  # hand-overs: never
open(engines.path("long_hunter"), "w").write("{broken")
assert engines.config("long_hunter")["mode"] == "paper"  # a broken file falls back to the defaults
engines.DIR = real_dir_

# 1m spike rule (owner 2026-11-28): any 1m candle ranging 6%+ in 24h -> no live entry on that coin
row_ = lambda t, o, h, l, n=60_000: [t, str(o), str(h), str(l), str(o), "1", t + n - 1]
now_ = 100 * 86_400_000
calm1h_ = [row_(now_ - (25 - i) * 3_600_000, 100, 101, 99, 3_600_000) for i in range(25)]
k_ = {"1m": [row_(now_ - 60_000 * (31 - i), 100, 100.5, 99.8) for i in range(31)], "1h": calm1h_,
      "5m": [row_(now_ - 300_000 * (6 - i), 100, 100.4, 99.9, 300_000) for i in range(6)]}
calls_ = []
real_api, bot.api = bot.api, lambda m, p, params=None, **kw: calls_.append(params) or [row_(0, 100, 107, 100)]
bot._SPIKE.clear()
assert bot.spike_1m("XUSDT", k_, now_) < 1 and not calls_  # calm: nothing fetched
k_["1h"] = calm1h_[:-3] + [row_(now_ - 3 * 3_600_000, 100, 108, 100, 3_600_000)] + calm1h_[-2:]
assert bot.spike_1m("XUSDT", k_, now_) >= 6 and len(calls_) == 1 and calls_[0]["limit"] == 60
bot.spike_1m("XUSDT", k_, now_)
assert len(calls_) == 1  # a closed candle is fetched once
bot._SPIKE.clear()
bot.api = lambda m, p, params=None, **kw: [row_(0, 100, 103, 100)]
assert bot.spike_1m("XUSDT", k_, now_) < 6  # the hour moved 8% but no single minute did
bot._SPIKE.clear()
bot.api = lambda m, p, params=None, **kw: (_ for _ in ()).throw(RuntimeError("429"))
assert bot.spike_1m("XUSDT", k_, now_) >= 6 and not bot._SPIKE  # API error: skip the coin, retry later
k_["1h"] = [row_(now_ - 26 * 3_600_000, 100, 108, 100, 3_600_000)] + calm1h_[1:]
assert bot.spike_1m("XUSDT", k_, now_) < 6  # older than 24h
k_["1m"][-1] = row_(now_ - 60_000, 100, 106.5, 100)
assert bot.spike_1m("XUSDT", k_, now_) >= 6  # the newest minutes count too
bot.api = real_api

# near-entry alerts (owner 2026-11-29): more than 10 in one scan -> one list message
sent_, real_notify = [], bot.notify
bot.notify = sent_.append
noted_ = {}
real_mute_file = bot.MUTE_FILE
bot.MUTE_FILE = __file__ + ".mute_test"  # never touch the owner's real setting
bot.send_watch([f"C{i}USDT LONG: 거의" for i in range(3)], noted_, 5.0)
assert len(sent_) == 3 and sent_[0] == "👀 진입 후보 C0USDT LONG: 거의" and noted_["C2USDT"] == 5.0
sent_.clear()
bot.send_watch([f"C{i}USDT SHORT: 거의" for i in range(6)], noted_, 6.0)
assert len(sent_) == 1 and sent_[0].startswith("👀 진입 후보 6개\nC0USDT SHORT") and noted_["C5USDT"] == 6.0
sent_.clear()
bot.send_watch([f"C{i}USDT SHORT: 거의" for i in range(5)], noted_, 6.0)
assert len(sent_) == 5
sent_.clear()
bot.send_watch([], noted_)
assert not sent_
# muting
T0 = 1_000_000.0
assert bot.mute_command("/status", T0) is None
assert "못 알아" in bot.mute_command("알림끄기 abc", T0) and not bot.mutes()
assert "못 알아" in bot.mute_command("알림끄기 25:00", T0) and "못 알아" in bot.mute_command("/mute -1h", T0)
assert bot.mute_until("30분", T0) == T0 + 1800 and bot.mute_until("3시간", T0) == T0 + 10800
assert bot.mute_until("2d", T0) == T0 + 172800 and bot.mute_until("", T0) == bot.FOREVER
at_ = bot.mute_until("23:00", T0)
assert T0 < at_ <= T0 + 86400 and (at_ + 9 * 3600) % 86400 == 23 * 3600
bot.mute_command("후보 끄기", bot.time.time())
noted2_ = {}
bot.send_watch(["XUSDT LONG: 거의"], noted2_)
assert not sent_ and not noted2_ and not bot.silenced("🟢 진입")
bot.mute_command("알림끄기 2일", bot.time.time())
assert bot.silenced("🟢 진입") and not bot.silenced("⚠️ 봇 오류")
bot.REPLY.on = True
assert not bot.silenced("📊 답장")
bot.REPLY.on = False
bot.mute_command("/unmute", bot.time.time())
assert not bot.mutes() and not bot.silenced("🟢 진입")
bot.os.remove(bot.MUTE_FILE)
bot.MUTE_FILE = real_mute_file
bot.notify = real_notify

# scan near Binance's weight limit waits for the next minute instead of taking a 429
slept_, real_sleep = [], bot.time.sleep
bot.time.sleep = slept_.append
bot.USED_WEIGHT[0] = 1500
bot.weight_room()
assert not slept_
bot.USED_WEIGHT[0] = 2100
bot.weight_room()
assert len(slept_) == 1 and 1 <= slept_[0] <= 61 and bot.USED_WEIGHT[0] == 0
bot.time.sleep = real_sleep

# Binance risk tags (owner 2026-11-29): Monitoring coins get no live entry, Seed coins stay tradable
import io, json
fetched_, real_urlopen = [], bot.urlopen
products_ = {"data": [{"b": "BLUR", "tags": ["Monitoring", "defi"]}, {"b": "PEPE", "tags": ["Monitoring", "Meme"]},
                      {"b": "WLFI", "tags": ["Seed"]},
                      {"b": "XRP", "tags": ["Layer1_Layer2"]}, {"b": "X", "tags": None}]}
bot.urlopen = lambda req, timeout=0: fetched_.append(1) or io.BytesIO(json.dumps(products_).encode())
bot.WARNED.update(at=0.0, assets={})
assert bot.binance_warning("BLURUSDT", 10 ** 6) == ["Monitoring"] and len(fetched_) == 1
assert bot.binance_warning("1000PEPEUSDT", 10 ** 6) == ["Monitoring"] and bot.binance_warning("XRPUSDT", 10 ** 6) == []
assert bot.binance_warning("WLFIUSDT", 10 ** 6) == []  # Seed: allowed
assert len(fetched_) == 1  # one list per 6 hours
bot.urlopen = lambda req, timeout=0: (_ for _ in ()).throw(OSError("down"))
assert bot.binance_warning("BLURUSDT", 10 ** 6 + 7 * 3600) == ["Monitoring"]  # failed refresh keeps the last list
assert bot.WARNED["at"] < 10 ** 6 + 7 * 3600 - 5 * 3600  # and retries in 10 minutes
bot.urlopen = real_urlopen
bot.WARNED.update(at=0.0, assets={})
print("ok")

# owner's rule 2026-11-29: a close the owner made (app/web or /exit) never counts toward the loss pause
_ra = bot.api
for cid, want in (("aos_I9uq8nzIlu", False), ("bot1795923425811", False), ("man1795923425811", True),
                  ("web_x1y2z3", True), ("WNDsq72rcle5wr", True)):
    bot.api = lambda m, p, params=None, signed=False, base=None, cid=cid: [
        {"status": "FILLED", "clientOrderId": "bot1", "updateTime": 1},
        {"status": "CANCELED", "clientOrderId": "bot9", "updateTime": 9},
        {"status": "FILLED", "clientOrderId": cid, "updateTime": 5}]
    assert bot.closed_by_owner("XUSDT", 0) is want, cid
bot.api = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("down"))
assert bot.closed_by_owner("XUSDT", 0) is False  # unknown: counted as before
bot.api = _ra
print("ok")

# combo engines (combo_engine.py): a big bullish 15m candle on 6x volume in a steady 1h uptrend -> combo_c only
import combo_engine as ce_
_T = 900_000
_c = [(i * _T, 100 + i * 0.1, 100 + i * 0.1 + 0.15, 100 + i * 0.1 - 0.05, 100 + i * 0.1 + 0.1, 10.0) for i in range(299)]
_p = _c[-1][4]
_h1 = [[i * 3_600_000, 0, 0, 0, 50 + i * 0.4, 0, i * 3_600_000 + 3_599_999] for i in range(80)]
_btc = [(i * _T, 1, 1, 1, 1, 1) for i in range(300)]
_sig = ce_.signals(_c + [(299 * _T, _p, _p + 3.05, _p - 0.01, _p + 3.0, 60.0)], _h1, _btc)
assert list(_sig) == ["combo_c"] and _sig["combo_c"]["side"] == "LONG", _sig
assert ce_.signals(_c + [(299 * _T, _p, _p + 3.05, _p - 0.01, _p + 3.0, 20.0)], _h1, _btc) == {}  # 2x volume: no
assert ce_.signals(_c[:200], _h1, _btc) == {}  # too little history
assert set(ce_.NAMES) <= set(engines.NEW) and all(engines.MODES[n][0] == "paper" for n in ce_.NAMES)
print("ok")

# '분석 SOL' (owner 2026-11-29): numbers summary; a held position adds PnL, liquidation distance and the adopt exits
_r15 = [[t, o, h, l, c, v, t + _T - 1] for t, o, h, l, c, v in _c]
_btc15 = [[i * _T, 1, 1, 1, 1 + i * 0.001, 1, i * _T + _T - 1] for i in range(299)]
_now = 299 * _T + 5
_txt = bot.analysis_text("XUSDT", _r15, _h1, _btc15, _p, 3.0, None, None, _now)
assert "상승" in _txt and "보유 중" not in _txt and "목록에 없음" in _txt, _txt
_pos = {"positionAmt": "2", "entryPrice": str(_p - 1), "leverage": "10", "liquidationPrice": str(_p - 10)}
_txt = bot.analysis_text("XUSDT", _r15, _h1, _btc15, _p, 3.0, _pos, "ENTRY LONG", _now)
assert "보유 중: 롱 10배" in _txt and "청산가" in _txt and "진입 신호" in _txt, _txt
print("ok")
assert "판단: 롱" in _txt and "추세 점수" in _txt, _txt  # live scan ENTRY LONG -> long verdict
_txt = bot.analysis_text("XUSDT", _r15, _h1, _btc15, _p, 3.0, None, "ENTRY SHORT: x", _now)
assert "판단: 숏" in _txt, _txt
assert bot.lean_score(1, 1, 30, 50, 0.5) == (5, ["1시간 추세 +2", "15분 추세 +1", "ADX 강한 추세 +1", "BTC 1시간 +1"])
assert bot.lean_score(0, 0, 10, 80, 0, ["SHORT"])[0] == -3
print("ok")

# TradingView engines (tv_engine.py): the pure-Python port equals the numpy research code on a random walk
import numpy as np_, tv_engine as te_, tv_indicators as tvi_, research_bigbeluga as bb_, research_many as rm_
_g = np_.random.default_rng(3)
_c = 100 * np_.exp(np_.cumsum(_g.normal(0, 0.004, 1600)))
_h, _l = _c * (1 + abs(_g.normal(0, 0.003, 1600))), _c * (1 - abs(_g.normal(0, 0.003, 1600)))
assert (bb_.vidya_trend(_h, _l, _c) == np_.array(te_.vidya_trend(list(_h), list(_l), list(_c)))).all()
assert (tvi_.qqe(rm_.rsi(_c)) == np_.array(te_.qqe(ce_._rsi(list(_c))))).all()
_w = tvi_.compute({"o": _c, "h": _h, "l": _l, "c": _c, "v": np_.ones(1600), "atr": rm_.atr(_h, _l, _c),
                   "e50": rm_.ema(_c, 50), "rsi": rm_.rsi(_c)})
assert np_.nanmax(abs(np_.array(te_.wavetrend(list(_h), list(_l), list(_c))[0]) - _w["wt1"])) < 1e-9
assert set(te_.NAMES) == {"tv_a", "tv_b"} and all(engines.MODES[n][0] == "paper" for n in te_.NAMES)
assert te_.signals([(i, 1, 1, 1, 1, 1) for i in range(100)]) == {}  # too little history
# BTC trend-start alerts (btc_signal.py): its ports equal the numpy research code (full check: 10/10 signal sets
# identical over 2020-now and in the bot's 3000-candle window, scratchpad btc_parity.py 2026-11-30)
import btc_signal as bs_
assert bs_.st_dir(list(_h), list(_l), list(_c)) == list(rm_.supertrend_dir(_h, _l, _c))
assert bs_.psar(list(_h), list(_l)) == list(tvi_.psar(_h, _l))
assert bs_.heikin(list(_c), list(_h), list(_l), list(_c)) == list(tvi_.heikin(_c, _h, _l, _c))
assert len(bs_.SIGNALS) == 10 and {s for _, s, _ in bs_.SIGNALS} == {1, -1}
print("ok")
# locked account protection (AUTONOMY_PLAN.md phase 0): today's settings pass, anything above the policy stops entries
import tempfile as tf_
_pf = os.path.join(tf_.mkdtemp(), "risk_policy.json")
_pol = {"max_leverage": 15, "max_major_leverage": 30, "max_positions": 1, "max_fund_pct": 95, "max_daily_loss_pct": 40}
json.dump(_pol, open(_pf, "w"))
bot.POLICY_FILE = _pf
assert bot.policy() == _pol and bot.policy_violation(bot.policy()) == ""
assert "레버리지 15 > 10" in bot.policy_violation({**_pol, "max_leverage": 10})
assert "일일 손실 한도" in bot.policy_violation({k: v for k, v in _pol.items() if k != "max_daily_loss_pct"})
bot.KEY, _k = "", bot.KEY
assert bot.policy_violation(None) == ""  # key-less dry run: no policy file needed (a live account: blocked)
bot.KEY = "x"
assert bot.policy_violation(None) == "보호 정책 파일 없음"
bot.KEY = _k
bot.KEY, _calls = "x", []
_w0, bot.write = bot.write, lambda *a: _calls.append(a)
assert not bot.open_position("BTCUSDT", "LONG", 100, "1", ("1", "0.1", _D(5)), None, 31) and not _calls
assert not bot.open_position("SOLUSDT", "LONG", 100, "1", ("1", "0.1", _D(5)), None, 20) and not _calls
bot.write, bot.KEY = _w0, _k
assert "정지 (/halt)" in bot.HELP_TEXT and "재개 (/resume)" in bot.HELP_TEXT
print("ok")
# AI analysis record of a closed trade (trade_costs): average fills, fees and funding from the exchange's own rows
_a0, _d0 = bot.api, bot.DRY_RUN
bot.DRY_RUN = False
bot.api = lambda m, p, params=None, signed=False, base=None: (
    [{"side": "SELL", "price": "10", "qty": "2", "commission": "0.01", "commissionAsset": "USDT"},
     {"side": "SELL", "price": "11", "qty": "2", "commission": "0.01", "commissionAsset": "USDT"},
     {"side": "BUY", "price": "9", "qty": "4", "commission": "0.02", "commissionAsset": "USDT"}]
    if p == "/fapi/v1/userTrades" else [{"income": "-0.05"}])
_tc = bot.trade_costs("XUSDT", 0, "SHORT")
assert _tc == {"fill_entry": 10.5, "fill_exit": 9.0, "qty": 4.0, "fee_usdt": -0.04, "funding_usdt": -0.05}, _tc
bot.api, bot.DRY_RUN = _a0, _d0
print("ok")
# AI reports: each new outbox report is sent once; the '리포트' command shows the newest
_ob = tf_.mkdtemp()
bot.AI_OUTBOX, bot.OUTBOX_SENT = _ob, os.path.join(tf_.mkdtemp(), "sent.json")
open(os.path.join(_ob, "report-2026-11-30.txt"), "w", encoding="utf-8").write("r1")
open(os.path.join(_ob, "report-2026-12-01.txt"), "w", encoding="utf-8").write("r2")
_sent, _n0 = [], bot.notify
bot.notify = _sent.append
bot.send_ai_reports()
bot.send_ai_reports()
bot.notify = _n0
assert _sent == ["r1", "r2"] and bot.latest_ai_report() == "r2", _sent
print("ok")
# phase 3 pullback exits: absent settings change nothing; tp_atr scales the signal's ATR take-profit, hold_hours sets it
_info = {"tp_pct": 1.8, "atr_pct": 0.6, "stop_pct": 1.0}
assert bot.pullback_exits(_info, _D("1.8"), {"mode": "live"}) == (_info, _D("1.8"))
_i2, _t2 = bot.pullback_exits(_info, _D("1.8"), {"tp_atr": 3.375, "hold_hours": 18.0})
assert _t2 == _D("2.025") and _i2["hold_min"] == 1080 and "hold_min" not in _info
assert "자동조정 (/auto)" in bot.HELP_TEXT
print("ok")
# phase 5: exactly one exchange stop per bot position; orphan exit orders; late market data; the watchdog's rules
_calls, _a0, _w0, _d0, _n0, _c0 = [], bot.api, bot.write, bot.DRY_RUN, bot.notify, bot.close_market
bot.DRY_RUN = False
bot.write = lambda m, p, params: _calls.append((m, p, params))
bot.close_market = lambda sym, amt, why, tag="bot": _calls.append(("close", sym, why))
_orders = []
bot.api = lambda m, p, params=None, signed=False, base=None: (
    list(_orders) if p == "/fapi/v1/openAlgoOrders" else [{"positionAmt": "0", "entryPrice": "1", "markPrice": "1"}])
_o = {"side": "LONG", "stop": 98.0}
_orders[:] = [{"orderType": "STOP_MARKET", "algoId": 1}, {"orderType": "TAKE_PROFIT_MARKET", "algoId": 2}]
assert bot.guard_exits("XUSDT", _o, _D(1), _D(100), "0.1") == "" and not _calls
_orders[:] = [{"orderType": "STOP_MARKET", "algoId": 1}, {"orderType": "STOP_MARKET", "algoId": 3}]
assert "여러 개" in bot.guard_exits("XUSDT", _o, _D(1), _D(100), "0.1") and not _calls  # reported once, never cancelled
assert bot.guard_exits("XUSDT", _o, _D(1), _D(100), "0.1") == ""
_orders[:] = [{"orderType": "TRAILING_STOP_MARKET", "algoId": 4}]  # the owner's own trailing stop protects it too
assert bot.guard_exits("XUSDT", _o, _D(1), _D(100), "0.1") == "" and not _calls
_orders[:] = []  # stop missing: placed again; the re-check still sees none -> closed, never held without a stop
assert bot.guard_exits("XUSDT", _o, _D(1), _D(100), "0.1") == ""
assert _calls[0][1] == "/fapi/v1/algoOrder" and _calls[0][2]["triggerPrice"] == "98" and _calls[1][0] == "close", _calls
_calls.clear()
assert bot.guard_exits("XUSDT", _o, _D(1), _D(97.5), "0.1") == "" and _calls[0][0] == "close"  # already past the stop
_calls.clear()
_orders[:] = [{"symbol": "AUSDT", "orderType": "STOP_MARKET"}, {"symbol": "BUSDT", "orderType": "STOP_MARKET"}]
assert bot.clean_orphans({"BUSDT": _D(1)}) == ["AUSDT"] and _calls == [("DELETE", "/fapi/v1/algoOpenOrders", {"symbol": "AUSDT"})]
bot.api, bot.write, bot.DRY_RUN, bot.notify, bot.close_market = _a0, _w0, _d0, _n0, _c0
assert bot.stale_data([[0, 0, 0, 0, 0, 0, 1_000_000]], 1_000_000 + 16 * 60_000) and not bot.stale_data([[0, 0, 0, 0, 0, 0, 1_000_000]], 1_000_000 + 60_000)
assert bot.stale_data([], 0)
import importlib.util as _iu
_spec = _iu.spec_from_file_location("watchdog", os.path.join(os.path.dirname(os.path.abspath(bot.__file__)), "ops", "watchdog.py"))
wd = _iu.module_from_spec(_spec)
_spec.loader.exec_module(wd)
_ok = {"service": "active", "heartbeat_age": 30, "uptime": 9999, "disk_gb": 30, "mem_mb": 1500, "failed_units": [],
       "ai_age": 600, "drift_ms": 20}
assert wd.checks(1e9, {}, _ok) == ("", [])
assert "멈춤" in wd.checks(1e9, {}, {**_ok, "heartbeat_age": 20 * 60})[0]
assert wd.checks(1e9, {}, {**_ok, "heartbeat_age": 20 * 60, "uptime": 120})[0] == ""  # just restarted: give it time
assert "failed" in wd.checks(1e9, {}, {**_ok, "service": "failed"})[0]
_r, _al = wd.checks(1e9, {}, {**_ok, "disk_gb": 1, "failed_units": ["coinai-hourly.service"], "drift_ms": -1500})
assert [k for k, _ in _al] == ["disk", "coinai-hourly.service", "clock"], _al
assert wd.checks(1e9, {"alerted": {"disk": 1e9 - 60}}, {**_ok, "disk_gb": 1})[1] == []  # once per 6 hours
print("ok")
# BTC leads (owner 2026-12-05): a 1%+ BTC 1m candle blocks trades against it, unless the coin barely follows BTC
_bt = [[i * 60_000, 100.0, 0, 0, 100.0 * (1 + 0.001 * (i % 3)), 0] for i in range(60)] + [[60 * 60_000, 100.0, 0, 0, 101.5, 0]]
_fol = [[r[0], 0, 0, 0, r[4] * 2, 0] for r in _bt]  # moves exactly with BTC
_ind = [[r[0], 0, 0, 0, 50 + (i * 7 % 5), 0] for i, r in enumerate(_bt)]  # its own path
assert "BTC 1분봉 +1.5%" in bot.btc_against("SHORT", _bt, _fol) and bot.btc_against("LONG", _bt, _fol) == ""
assert bot.btc_against("SHORT", _bt, _ind) == ""  # not BTC-driven: trades as usual
assert bot.btc_against("SHORT", _bt[:-1] + [[0, 100.0, 0, 0, 100.5, 0]], _fol) == ""  # BTC +0.5%: no block
_dn = _bt[:-1] + [[60 * 60_000, 100.0, 0, 0, 98.8, 0]]
_fdn = [[r[0], 0, 0, 0, r[4] * 2, 0] for r in _dn]
assert "BTC 1분봉 -1.2%" in bot.btc_against("LONG", _dn, lambda: _fdn) and bot.btc_against("SHORT", _dn, _fdn) == ""
_b5 = [[i * 300_000, 100.0, 0, 0, 100.0 - 0.1 * i, 0] for i in range(13)]  # BTC -1.2% over the last hour
_flat1 = _bt[:-1] + [[60 * 60_000, 100.0, 0, 0, 100.1, 0]]
assert "BTC 1시간 -1.2%" in bot.btc_against("LONG", _flat1, _fol, _b5) and bot.btc_against("SHORT", _flat1, _fol, _b5) == ""
assert bot.btc_against("LONG", _flat1, _ind, _b5) == "" and bot.btc_against("LONG", _flat1, _fol, _b5[:5]) == ""
# btc_dip: BTC -5% over 4h; an alt with beta 1 that fell only 1% fires, one that fell 5% does not, nor 10+ min late
import dip_engine as _de
_H = 3_600_000
_wig = [(1 if k % 2 else -1) * 0.004 for k in range(300)]
_px = lambda moves: [[k * _H, 0, 0, 0, p] for k, p in enumerate(__import__("itertools").accumulate([100.0] + moves, lambda a, m: a * (1 + m)))]
_btc = _px(_wig[:295] + [-0.0127] * 4)
_alt_ok, _alt_no = _px(_wig[:295] + [-0.0025] * 4), _px(_wig[:295] + [-0.0127] * 4)
_now = _btc[-1][0] + _H + 60_000
_s = _de.signal(_alt_ok, _btc, _now)
assert _s and _s["side"] == "LONG" and abs(_s["atr"] / _s["close"] - 0.05) < 1e-9, _s
assert _de.signal(_alt_no, _btc, _now) is None and _de.signal(_alt_ok, _btc, _now + 600_000) is None
assert bot.engines.config("btc_dip")["btc_rule"] is False and bot.engines.config("combo_a").get("btc_rule", True)
assert bot.engines.config("short_engine")["btc_rule"] is False and bot.engines.config("pullback")["btc_rule"] is True
# ml_short: the model's own picture of a short (low RSI, low ATR, up 24h, BTC up) scores above its cut, the opposite not;
# fixed exits take 1.5% / stop 2% through levels(); never a signal 10+ minutes after the candle closed
import ml_engine as _me
_f = dict(zip(_me.MODEL["feats"], [0.0] * 13))
_good = {**_f, "RSI": 30.0, "ATR%": 0.3, "24h": 8.0, "BTC 24h": 3.0, "베타": 2.0, "거래량 배수": 0.5}
_bad = {**_f, "RSI": 75.0, "ATR%": 3.0, "24h": -8.0, "BTC 24h": -3.0, "베타": 0.2, "거래량 배수": 4.0}
assert _me.predict(_good) >= _me.MODEL["cut"] > _me.predict(_bad), (_me.predict(_good), _me.predict(_bad))
_c = bot.engines.config("ml_short")
assert bot.supertrend_engine.levels("SHORT", 100.0, 2.0, _c)[:2] == (102.0, 98.5) and _c["btc_rule"] is False
assert _me.signal(_alt_ok, _btc, _now + 600_000) is None
print("ok")
