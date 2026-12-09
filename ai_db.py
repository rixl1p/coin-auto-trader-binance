"""Long-term memory of the AI improvement system (AUTONOMY_PLAN.md section 8): one SQLite file, owned by the AI
user (/srv/coinai/db/ai.db). Structured tables, not chat logs, so every job can search what was tried before."""
import json
import os
import sqlite3
import time
import urllib.request

DB = os.environ.get("AI_DB", "/srv/coinai/db/ai.db")
LIVE = os.environ.get("AI_LIVE", "/srv/coinai/live")  # 5-minute copy of the bot's state files (no .env)
OUTBOX = os.environ.get("AI_OUTBOX", "/srv/coinai/outbox")  # reports, requests and regime.json for the bot
SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (          -- live, paper and learning trades, one row each
  key TEXT PRIMARY KEY, source TEXT, engine TEXT, strategy TEXT, symbol TEXT, side TEXT,
  opened_ms INTEGER, closed_ms INTEGER, entry REAL, exit REAL, fill_entry REAL, fill_exit REAL, stop REAL, take REAL,
  lev INTEGER, qty REAL, pnl_usdt REAL, net_pct REAL, fee_usdt REAL, funding_usdt REAL, slip_pct REAL,
  mfe_pct REAL, mae_pct REAL, exit_why TEXT, rsi15 REAL, atr15_pct REAL, st15 INTEGER, trend1h INTEGER,
  trend4h INTEGER, regime TEXT, vol TEXT, loss_tag TEXT, enriched INTEGER DEFAULT 0, extra TEXT);
CREATE INDEX IF NOT EXISTS trades_src ON trades(source, engine, closed_ms);
CREATE TABLE IF NOT EXISTS regimes (         -- BTC market state per closed 1h candle
  hour_ms INTEGER PRIMARY KEY, trend TEXT, vol TEXT, reversal INTEGER, label TEXT, close REAL, ret24 REAL,
  adx REAL, atr_pct REAL, atr_rank REAL);
CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, job TEXT, started INTEGER, finished INTEGER, status TEXT,
  detail TEXT);
CREATE TABLE IF NOT EXISTS hypotheses (id INTEGER PRIMARY KEY, created INTEGER, source TEXT, text TEXT,
  status TEXT, evidence TEXT, result TEXT);
CREATE TABLE IF NOT EXISTS experiments (id INTEGER PRIMARY KEY, hypothesis_id INTEGER, created INTEGER, kind TEXT,
  params TEXT, backtest TEXT, paper TEXT, verdict TEXT);
CREATE TABLE IF NOT EXISTS changes (id INTEGER PRIMARY KEY, created INTEGER, kind TEXT, target TEXT, before TEXT,
  after TEXT, reason TEXT, expected TEXT, status TEXT, ref TEXT);
CREATE TABLE IF NOT EXISTS deployments (time TEXT, old TEXT, new TEXT, result TEXT, reason TEXT,
  PRIMARY KEY (time, new));
CREATE TABLE IF NOT EXISTS reports (day TEXT PRIMARY KEY, created INTEGER, text TEXT, data TEXT);
CREATE TABLE IF NOT EXISTS paths (key TEXT PRIMARY KEY, atr REAL, bars TEXT);  -- 30h of 5m candles after an entry
"""


def connect(path=None):
    db = sqlite3.connect(path or DB, timeout=30)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return db


class run:
    """with run(db, "market") as r: ... -> a runs row with status ok / error and r.detail."""

    def __init__(self, db, job):
        self.db, self.job, self.detail = db, job, ""

    def __enter__(self):
        self.id = self.db.execute("INSERT INTO runs (job, started, status) VALUES (?, ?, 'running')",
                                  (self.job, int(time.time()))).lastrowid
        self.db.commit()
        return self

    def __exit__(self, kind, err, tb):
        self.db.execute("UPDATE runs SET finished = ?, status = ?, detail = ? WHERE id = ?",
                        (int(time.time()), "error" if kind else "ok", f"{kind.__name__}: {err}" if kind else self.detail,
                         self.id))
        self.db.commit()
        return False


def klines(symbol, tf, limit=1500, start=None, end=None):
    """Binance futures klines (public, no key), closed candles only."""
    q = f"symbol={symbol}&interval={tf}&limit={limit}" + (f"&startTime={start}" if start else "") + (f"&endTime={end}" if end else "")
    rows = json.load(urllib.request.urlopen(urllib.request.Request(f"https://fapi.binance.com/fapi/v1/klines?{q}",
                                                                   headers={"User-Agent": "coinai"}), timeout=20))
    now = time.time() * 1000
    return [r for r in rows if int(r[6]) < now]
