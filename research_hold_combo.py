"""research_hold.py's short-engine replay with the live trend exit (15m EMA20) combined with the owner's 'in profit
but slow -> close' rule. Usage: python research_hold_combo.py   (UTF-8)"""
import research_hold as rh

rh.RULES = ["지금 실거래 (15분봉 EMA20 청산)", "+ 수익 중 1시간 넘으면 청산", "+ 수익 중 2시간 넘으면 청산",
            "수익 중 1시간만 (EMA20 청산 없이)"]


def _variants(one, e15, e5):
    return [one(e15=e15), one(e15=e15, slow=(60, 0.3)), one(e15=e15, slow=(120, 0.3)), one(slow=(60, 0.3))]


rh.variants = _variants  # module level, so the worker processes get it too

if __name__ == "__main__":
    rh.short()
