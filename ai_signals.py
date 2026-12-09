"""Signal runner for the owner-approved AI strategies (AUTONOMY_PLAN.md phase 4). Every 15 minutes, as the AI user,
right after the 15m close. Runs only files in /srv/coinai/approved (written by the bot on the owner's '승인'; the AI
user cannot write there), each checked again against the sha256 in the bot's registry (ai_engines.json), in the
lab's limited child process. The bot never runs AI code: it only reads outbox/signals.json
  {"ms": run time, "engines": {id: {symbol: [side, signal open ms, close, ATR14]}}}
with the signals of the last closed 15m candle."""
import hashlib
import json
import os
import shutil
import tempfile
import time

import ai_db
import ai_lab

APPROVED = os.environ.get("AI_APPROVED", "/srv/coinai/approved")
ROWS = 1000


def run(live=ai_db.LIVE, outbox=ai_db.OUTBOX, now=None):
    now = now or time.time()
    try:
        registry = json.load(open(os.path.join(live, "ai_engines.json"), encoding="utf-8"))
    except (OSError, ValueError):
        registry = {}
    todo = {}
    for sid, info in registry.items():
        path = os.path.join(APPROVED, f"{sid}.py")
        if os.path.exists(path) and hashlib.sha256(open(path, "rb").read()).hexdigest() == info["sha256"]:
            todo[sid] = (path, info)
    out, notes = {}, []
    if todo:
        tmp = tempfile.mkdtemp(prefix="sig-")
        try:
            coins = ai_lab.universe()
            atr, last = {}, {}
            for sym in coins:
                rows = [[int(r[0])] + [float(x) for x in r[1:6]] for r in ai_db.klines(sym, "15m", ROWS)]
                json.dump(rows, open(os.path.join(tmp, f"{sym}.json"), "w"))
                h, l, c = ([r[j] for r in rows] for j in (2, 3, 4))
                atr[sym], last[sym] = ai_lab.atr14(h, l, c)[-1], (len(rows) - 1, rows[-1][0], c[-1])
                time.sleep(0.1)
            for sid, (path, info) in todo.items():
                try:
                    sigs = ai_lab.run_signals(path, coins, cuts=(), timeout=600, hist=tmp)
                except Exception as e:  # one broken strategy must not stop the others
                    notes.append(f"{sid}: {str(e)[:100]}")
                    continue
                allowed = ("LONG", "SHORT") if info["side"] == "BOTH" else (info["side"],)
                out[sid] = {sym: [side, last[sym][1], last[sym][2], atr[sym]] for sym, r in sigs.items()
                            for i, side in r["sig"] if i == last[sym][0] and side in allowed and atr[sym] == atr[sym]}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    path = os.path.join(outbox, "signals.json")
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump({"ms": int(now * 1000), "engines": out}, fh)
    os.replace(path + ".tmp", path)
    return f"{len(todo)} strategies, {sum(len(v) for v in out.values())} signals" + (f"; errors: {'; '.join(notes)}" if notes else "")


if __name__ == "__main__":
    db = ai_db.connect()
    with ai_db.run(db, "signals") as r:
        r.detail = run()
        print(r.detail)
