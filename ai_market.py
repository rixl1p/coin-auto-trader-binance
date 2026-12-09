"""Market agent (AUTONOMY_PLAN.md, spec 2B): BTC's state for every closed 1h candle, stored in ai.db `regimes`.
  trend    강한 상승 / 약한 상승 / 횡보 / 약한 하락 / 강한 하락: votes of close vs EMA50, EMA50 vs EMA200 and the
           4h Supertrend (all three one way = trend; with ADX14 >= 25 and the 24h move >= 2% that way = strong)
  vol      고변동성 / 보통 / 저변동성: 1h ATR% rank in the last 30 days (top / bottom 20%)
  reversal 급격한 추세 전환: the last 6h moved 2%+ against a 2%+ move in the 24h before them
  label    "급격한 추세 전환" when reversal, else the trend; vol is kept separately."""
import json
import os
import time

import ai_db
import btc_signal
import combo_engine as ce
import tv_engine as te

H, H4 = 3_600_000, 14_400_000


def classify(k1, k4):
    """k1 / k4: closed BTC 1h / 4h klines, oldest first -> [(hour_ms, trend, vol, reversal, close, ret24, adx, atr%,
    atr rank)] for every 1h candle with enough history."""
    t = [int(r[0]) for r in k1]
    h, l, c = ([float(r[j]) for r in k1] for j in (2, 3, 4))
    e50, e200, adx, a = te.ema(c, 50), te.ema(c, 200), ce._adx(h, l, c), ce._atr(h, l, c)
    st4 = btc_signal.st_dir(*([float(r[j]) for r in k4] for j in (2, 3, 4)))
    close4 = [int(r[0]) + H4 for r in k4]
    out = []
    for i in range(max(230, 750), len(c)):
        j = btc_signal.at(close4, list(range(len(k4))), t[i] + H)
        s4 = st4[j] if j == j else 0
        votes = (c[i] > e50[i]) - (c[i] < e50[i]) + (e50[i] > e200[i]) - (e50[i] < e200[i]) + s4
        ret24 = (c[i] / c[i - 24] - 1) * 100
        if abs(votes) == 3:
            strong = adx[i] >= 25 and votes * ret24 >= 2
            trend = ("강한 " if strong else "약한 ") + ("상승" if votes > 0 else "하락")
        elif abs(votes) == 2:
            trend = "약한 " + ("상승" if votes > 0 else "하락")
        else:
            trend = "횡보"
        atrp = [a[x] / c[x] for x in range(i - 719, i + 1)]
        rank = sum(x <= atrp[-1] for x in atrp) / len(atrp)
        vol = "고변동성" if rank >= 0.8 else "저변동성" if rank <= 0.2 else "보통"
        r6, r_before = (c[i] / c[i - 6] - 1) * 100, (c[i - 6] / c[i - 30] - 1) * 100
        rev = int(abs(r6) >= 2 and abs(r_before) >= 2 and r6 * r_before < 0)
        out.append((t[i], trend, vol, rev, c[i], round(ret24, 3), round(adx[i], 2), round(atrp[-1] * 100, 4), round(rank, 3)))
    return out


def update(db):
    k1 = ai_db.klines("BTCUSDT", "1h", end=None)
    k1 = ai_db.klines("BTCUSDT", "1h", end=int(k1[0][0]) - 1) + k1  # ~125 days: 30-day ranks from day one
    k4 = ai_db.klines("BTCUSDT", "4h")
    rows = classify(k1, k4)
    db.executemany("INSERT OR REPLACE INTO regimes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   [(r[0], r[1], r[2], r[3], "급격한 추세 전환" if r[3] else r[1]) + r[4:] for r in rows])
    db.commit()
    return len(rows)


def publish(db, outbox):
    """The newest state for the bot's live entry filter (ai_apply.regime_blocked ignores it once 3h old)."""
    r = db.execute("SELECT hour_ms, label, vol FROM regimes ORDER BY hour_ms DESC LIMIT 1").fetchone()
    if r and os.path.isdir(outbox):
        path = os.path.join(outbox, "regime.json")
        with open(path + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(dict(r), fh, ensure_ascii=False)
        os.replace(path + ".tmp", path)


def at(db, ms):
    """The regime row of the 1h candle that was last closed at ms (None when unknown)."""
    return db.execute("SELECT * FROM regimes WHERE hour_ms <= ? - 3600000 ORDER BY hour_ms DESC LIMIT 1", (ms,)).fetchone()


if __name__ == "__main__":
    db = ai_db.connect()
    with ai_db.run(db, "market") as r:
        r.detail = f"{update(db)} hours"
        publish(db, ai_db.OUTBOX)
        print(r.detail, time.strftime("%H:%M"))
