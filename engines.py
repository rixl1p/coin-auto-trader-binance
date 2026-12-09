"""Per-strategy switches and settings (owner's spec 2026-11-28): one JSON file per engine in engine_config/, created
with the defaults below on first use and read again on every scan, so an edit or a Telegram '엔진' command applies
within a minute without a restart. Modes: live = real orders, paper = paper trades only (engine_config/../paper_*),
off = not evaluated. The three existing strategies keep 'live' (their behaviour is unchanged); the new engines start
in 'paper' and go live only when the owner switches them."""
import json
import os

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine_config")
EXISTING = {"pullback": "눌림 돌파 롱·숏", "short_engine": "숏 엔진 (점수 70+)", "cloud": "구름 4h"}
NEW = {"supertrend": "SUPERTREND 5분봉", "supertrend_3m": "SUPERTREND 3분봉",
       "supertrend_3m_bounce": "3분봉 반등 롱 (24h 하락 코인 + BTC 상승)", "long_hunter": "LONG HUNTER 엔진",
       # combo engines (combo_engine.py, research_many_combo.py, owner 2026-11-29): paper first
       "combo_a": "조합A 숏 장대음봉 (오전)", "combo_b": "조합B 숏 장대음봉 + BTC 급락",
       "combo_c": "조합C 롱 장대양봉 + 거래량4배 + ADX", "combo_d": "조합D 숏 24h 급등 후 RSI 꺾임",
       "combo_e": "조합E 숏 24h 고점 거래량 폭발 윗꼬리 + BTC 하락",
       # owner 2026-12-03 (YouTube rule + research_combo2): same signal twice, one paper record and one to run live
       "combo_f": "조합F 롱 MACD 히스토+ MFI 20이하 + 거래량 0.3배 이하 + 변동성 (모의)",
       "combo_f_live": "조합F 롱 MACD 히스토+ MFI 20이하 + 거래량 0.3배 이하 + 변동성 (실거래용)",
       # research_prepump.py (owner 2026-12-03: "what shows up before alt pumps"): paper first
       "combo_g": "조합G 롱 급등 재개 (24h +9%↑, 고점 대비 12.6%↓, 1h RSI 68.6↑)",
       # freqtrade BbandRsi re-written (research_external.py ft_rules, owner 2026-12-03): paper first
       "combo_h": "조합H 롱 1h RSI 30↓ + 볼린저 하단 아래 (freqtrade BbandRsi)",
       # TradingView indicator engines (tv_engine.py, research_tv.py, owner 2026-11-30): paper first
       "tv_a": "TV-A 롱 VIDYA 상승 전환 + QQE 아직 하락", "tv_b": "TV-B 롱 WaveTrend 과매도 교차 + 3시간 2.8%↓",
       # dip_engine.py (research_btc_dip.py, owner 2026-12-05): paper first
       "btc_dip": "BTC 4h 4% 급락 때 덜 빠진 알트 롱 (12시간)",
       # ml_engine.py (research_10x_ml.py, owner 2026-12-05 "10x, anything goes"): paper first
       "ml_short": "ML 숏 (오르는 장에서 조용히 약해지는 코인, 익절 1.5% 손절 2% 12시간)"}
MODES = {**{k: ("live", "off") for k in EXISTING}, **{k: ("paper", "off", "live") for k in NEW}}
# slow_profit_min: a trade still open after this many minutes and at least slow_profit_pct (price %) in profit is
# closed (owner's rule 2026-11-28: "in profit but taking too long -> take it"); None = off
# btc_rule: bot.btc_against (no entry against a 1%+ BTC move) applies to this engine. Owner 2026-12-05: off where it
# cut profit - short_engine's blocked trades made +0.18R (557 learned, the rest +0.20R); pullback's lost -0.23R: kept
_DEFAULTS = {k: {"mode": "live", "slow_profit_min": None, "slow_profit_pct": 0.3, "btc_rule": k != "short_engine"}
             for k in EXISTING}


def register(name, defaults):
    _DEFAULTS[name] = defaults


def path(name):
    return os.path.join(DIR, f"{name}.json")


def config(name):
    """Defaults overlaid with the file (keys the file lacks come from the defaults); writes the file if missing."""
    d = json.loads(json.dumps(_DEFAULTS[name]))
    try:
        d.update(json.load(open(path(name), encoding="utf-8")))
    except FileNotFoundError:
        os.makedirs(DIR, exist_ok=True)
        save(name, d)
    except (OSError, ValueError):
        pass  # a broken file must not stop trading: defaults
    if d.get("mode") not in MODES[name]:
        d["mode"] = MODES[name][0]
    return d


def save(name, d):
    tmp = path(name) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path(name))


def mode(name):
    return config(name)["mode"]


def set_mode(name, new):
    if new not in MODES[name]:
        raise ValueError(f"{name}: {'/'.join(MODES[name])} 중 하나만 돼요")
    d = config(name)
    d["mode"] = new
    save(name, d)
