"""Owner's request (2026-11-28): the market keeps changing, so research must use the latest data, not a fixed old
snapshot. Rolls history_cache forward to now (only the new candles are downloaded):
- {sym}_90d.json: the last 90 days (+ the indicator warm-up backtest.py keeps before them)
- {sym}_old90.json: the OLD_DAYS before that window; candles that leave the recent window move here, the oldest drop
- {sym}_1m_30d.json: the last 31 days of 1m candles (research_short*.py, research_hold.py)
Derived caches (events / features / results .npz .npy) are deleted so the research scripts rebuild them from the new
data. Runs daily as the Windows task 'COIN 학습 데이터 갱신', or by hand: python refresh_data.py"""
import glob, json, os, time

from backtest import TF, fetch, get

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_cache")
RECENT_DAYS, OLD_DAYS, ONE_MIN_DAYS = 90, 136, 31
DAY = 86_400_000


def roll(recent, old, new, tf, now):
    """recent / old: {tf: rows}; new: freshly fetched rows of tf. Returns the moved row count."""
    ms, cnt = TF[tf]
    rows = recent.get(tf, [])
    rows = rows + [r for r in new if r[6] < now and (not rows or r[0] > rows[-1][0])]  # closed candles only
    b = now - RECENT_DAYS * DAY
    recent[tf] = [r for r in rows if r[0] >= b - (cnt + 2) * ms]
    merged = {r[0]: r for r in old.get(tf, [])}
    moved = [r for r in rows if r[0] < b and r[0] not in merged]
    merged.update({r[0]: r for r in moved})
    old[tf] = [merged[t] for t in sorted(merged) if b - OLD_DAYS * DAY <= t < b]
    return len(moved)


def roll_1m(rows, new, now):
    rows = rows + [r for r in new if r[0] + 60_000 <= now and (not rows or r[0] > rows[-1][0])]
    return [r for r in rows if r[0] >= now - ONE_MIN_DAYS * DAY]


def save(path, data):
    tmp = path + ".tmp"
    json.dump(data, open(tmp, "w"))
    os.replace(tmp, path)


def one(path, now):
    sym = os.path.basename(path).split("_")[0]
    recent = json.load(open(path))
    old_path = os.path.join(CACHE, f"{sym}_old90.json")
    old = json.load(open(old_path)) if os.path.exists(old_path) else {}
    for tf, (ms, _) in TF.items():
        rows = recent.get(tf, [])
        roll(recent, old, fetch(sym, tf, rows[-1][0] + ms if rows else now - RECENT_DAYS * DAY, now), tf, now)
    save(path, recent)
    save(old_path, old)
    p1 = os.path.join(CACHE, f"{sym}_1m_30d.json")
    if os.path.exists(p1):
        rows = json.load(open(p1))
        new, start = [], (rows[-1][0] + 60_000 if rows else now - ONE_MIN_DAYS * DAY)
        while start < now:
            batch = get(f"/fapi/v1/klines?symbol={sym}&interval=1m&startTime={start}&limit=1000")
            if not batch:
                break
            new += [[r[0], *map(float, (r[1], r[2], r[3], r[4], r[5], r[10], r[7]))] for r in batch]
            start = batch[-1][0] + 60_000
            time.sleep(0.15)
        save(p1, roll_1m(rows, new, now))
    return sym


def main():
    now = int(time.time() * 1000)
    paths = sorted(glob.glob(os.path.join(CACHE, "*_90d.json")))
    t0 = time.time()
    for i, path in enumerate(paths, 1):  # one at a time: ~650 weight/min, room for tgquant on the same PC (2400 limit)
        try:
            sym = one(path, now)
        except Exception as e:  # one coin's network error must not stop the rest; it catches up tomorrow
            print(f"{os.path.basename(path)}: {type(e).__name__} {e}", flush=True)
            continue
        if i % 50 == 0:
            print(f"{i}/{len(paths)} {sym} ({time.time() - t0:.0f}s)", flush=True)
    gone = [p for p in glob.glob(os.path.join(CACHE, "*.np[yz]"))]
    for p in gone:
        os.remove(p)
    print(f"done: {len(paths)} coins up to {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(now / 1000))}, "
          f"{len(gone)} derived caches cleared ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
