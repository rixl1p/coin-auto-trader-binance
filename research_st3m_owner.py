"""The owner's own trades scored with research_st3m.py's features (the 3m candle closed just before each entry), so
their winners and losers can be set against what the 3-minute study found.
Usage: python research_st3m_owner.py trades.json   (the round trips manual_trades.py printed)"""
import json, os, sys, time

import numpy as np

import research_st3m as r3

trades = [x for x in json.load(open(sys.argv[1])) if not x.get("bot") and x.get("close") and x["symbol"] != "FILUSDT"]
btc = r3.btc_context()
print("코인 방향 진입(KST) 보유 손익 | " + " ".join(f"{f:>9}" for f in r3.FEATS))
for x in sorted(trades, key=lambda q: -(q["pnl"] - q["fee"])):
    path = os.path.join(r3.CACHE, f"{x['symbol']}_3m.json")
    if not os.path.exists(path):
        continue
    cands = [tuple(r) for r in json.load(open(path))]
    ctx = r3.context(cands, btc)
    t = np.array([c[0] + r3.MS for c in cands])
    i = int(np.searchsorted(t, x["open"], "right")) - 1
    if i < 500:
        print(f"{x['symbol']}: 데이터 부족")
        continue
    s = 1 if x["side"] == "LONG" else -1
    f = r3.features(ctx, i, s)
    print(f"{x['symbol']:12} {x['side']:5} {time.strftime('%m-%d %H:%M', time.gmtime(x['open'] / 1000 + 9 * 3600))} "
          f"{(x['close'] - x['open']) / 60000:4.0f}m {x['pnl'] - x['fee']:+7.2f} | " + " ".join(f"{v:9.2f}" for v in f))
