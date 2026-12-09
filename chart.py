"""Small candle charts for Telegram /status (owner's request 2026-11-28), drawn in pure Python and saved as PNG
(the server has no numpy / matplotlib and little memory; nothing is sent to outside chart services).
render(candles, levels, st=None, entry_t=None) -> PNG bytes:
- candles: [(open ms, o, h, l, c, ...)] oldest first; st: supertrend.series rows for them (line coloured by direction)
- levels: [(price, (r, g, b), label)] horizontal lines with their price written on the right; entry_t marks a column."""
import struct
import zlib

BG, AXIS = (22, 26, 32), (60, 66, 76)
UP, DOWN = (14, 203, 129), (246, 70, 93)
W, H, RIGHT, TOP, BOTTOM, LEFT = 720, 420, 140, 14, 14, 8

# 5x7 bitmap glyphs for price labels
FONT = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    " ": ["00000"] * 7,
}


class Canvas:
    def __init__(self, w, h, bg):
        self.w, self.h = w, h
        self.px = bytearray(bytes(bg) * (w * h))

    def set(self, x, y, c):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.px[i:i + 3] = bytes(c)

    def rect(self, x0, y0, x1, y1, c):
        x0, x1 = sorted((max(0, x0), min(self.w - 1, x1)))
        for y in range(max(0, min(y0, y1)), min(self.h - 1, max(y0, y1)) + 1):
            i = (y * self.w + x0) * 3
            self.px[i:i + (x1 - x0 + 1) * 3] = bytes(c) * (x1 - x0 + 1)

    def line(self, x0, y0, x1, y1, c):
        n = max(abs(x1 - x0), abs(y1 - y0), 1)
        for k in range(n + 1):
            self.set(round(x0 + (x1 - x0) * k / n), round(y0 + (y1 - y0) * k / n), c)

    def hline(self, x0, x1, y, c, dash=0):
        for x in range(x0, x1 + 1):
            if not dash or (x // dash) % 2 == 0:
                self.set(x, y, c)

    def text(self, x, y, s, c, scale=2):
        for ch in s:
            g = FONT.get(ch, FONT[" "])
            for r, row in enumerate(g):
                for col, bit in enumerate(row):
                    if bit == "1":
                        self.rect(x + col * scale, y + r * scale, x + col * scale + scale - 1, y + r * scale + scale - 1, c)
            x += 6 * scale

    def png(self):
        raw = b"".join(b"\x00" + bytes(self.px[y * self.w * 3:(y + 1) * self.w * 3]) for y in range(self.h))
        chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def fmt(p):
    """6 significant digits, no trailing zeros."""
    s = f"{p:.6g}"
    if "e" in s:
        s = f"{p:.10f}".rstrip("0").rstrip(".")
    return s


def render(candles, levels, st=None, entry_t=None):
    c = Canvas(W, H, BG)
    pw, ph = W - LEFT - RIGHT, H - TOP - BOTTOM
    prices = [x for k in candles for x in (k[2], k[3])] + [p for p, _, _ in levels if p]
    if st:
        prices += [s[1] for s in st if s[1] is not None]
    lo, hi = min(prices), max(prices)
    pad = (hi - lo) * 0.06 or hi * 0.01
    lo, hi = lo - pad, hi + pad
    y = lambda p: TOP + round((hi - p) / (hi - lo) * (ph - 1))
    n = len(candles)
    cw = pw / n
    xc = lambda i: LEFT + round(cw * i + cw / 2)
    c.hline(LEFT, LEFT + pw, TOP + ph, AXIS)
    for x in range(TOP, TOP + ph):
        c.set(LEFT + pw, x, AXIS)
    if entry_t is not None:
        for i, k in enumerate(candles):
            if k[0] <= entry_t < k[0] + (candles[1][0] - candles[0][0] if n > 1 else 1):
                for yy in range(TOP, TOP + ph, 4):
                    c.set(xc(i), yy, (150, 150, 160))
    body = max(1, int(cw * 0.6))
    for i, k in enumerate(candles):
        _, o, h_, l_, cl = k[:5]
        col = UP if cl >= o else DOWN
        c.line(xc(i), y(h_), xc(i), y(l_), col)
        c.rect(xc(i) - body // 2, y(o), xc(i) - body // 2 + body - 1, y(cl), col)
    if st:
        for i in range(1, n):
            (_, a, da), (_, b, db) = st[i - 1], st[i]
            if a is not None and b is not None and da == db and da is not None:
                col = (60, 220, 150) if db == 1 else (255, 110, 120)
                c.line(xc(i - 1), y(a), xc(i), y(b), col)
                c.line(xc(i - 1), y(a) + 1, xc(i), y(b) + 1, col)
    used = []
    for p, col, label in levels:
        if not p:
            continue
        yy = y(p)
        c.hline(LEFT, LEFT + pw, yy, col, dash=6)
        ty = min(max(yy - 7, TOP), TOP + ph - 14)
        while any(abs(ty - u) < 16 for u in used):  # keep labels from overlapping
            ty += 16
        used.append(ty)
        txt = f"{label} {fmt(p)}"
        c.text(LEFT + pw + 6, ty, txt[:16], col, scale=2 if len(txt) * 12 <= RIGHT - 8 else 1)
    return c.png()
