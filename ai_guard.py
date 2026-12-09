"""Static check of an AI-written strategy file (AUTONOMY_PLAN.md phase 4), used by the lab, the signal runner and the
bot before it accepts an approval. The strategy runs only as the AI user, never inside the bot; this check keeps it
a pure computation anyway: imports only math / ai_ta, no file / network / process access, no dunder tricks.
Required: NAME (str), LANE ('A'..'D'), SIDE ('LONG' / 'SHORT' / 'BOTH'), EXIT dict, def signals(c)."""
import ast

ALLOWED_IMPORTS = {"math", "ai_ta"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
                   "delattr", "input", "breakpoint", "memoryview", "help", "exit", "quit", "dir", "type", "object",
                   "classmethod", "staticmethod", "super", "property", "print"}
EXIT_LIMITS = {"stop_atr": (0.5, 5.0), "tp_r": (0.5, 8.0), "trail_atr": (0.5, 6.0), "hold_hours": (2, 72)}
MAX_BYTES = 30_000


def check(source):
    """'' when the file is acceptable, else why not."""
    if len(source.encode("utf-8")) > MAX_BYTES:
        return "파일이 너무 큼"
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return f"문법 오류: {e}"
    consts = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if a.name not in ALLOWED_IMPORTS]
            if bad:
                return f"허용 안 된 import: {', '.join(bad)}"
        elif isinstance(node, ast.ImportFrom):
            if node.module not in ALLOWED_IMPORTS or node.level:
                return f"허용 안 된 import: {node.module}"
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return f"금지된 이름: {node.id}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return f"금지된 속성: {node.attr}"
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await, ast.ClassDef, ast.Try,
                               ast.With, ast.Yield, ast.YieldFrom)):  # lambda is fine: no more than a def
            return f"허용 안 된 문법: {type(node).__name__}"
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                consts[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue  # a docstring
        elif not isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.Assign)):
            return f"모듈 최상위에 허용 안 된 문장: {type(node).__name__}"
    if not any(isinstance(n, ast.FunctionDef) and n.name == "signals" for n in tree.body):
        return "signals(c) 함수 없음"
    return meta_problem(consts)


def meta_problem(m):
    if not isinstance(m.get("NAME"), str):
        return "NAME 없음 (문자열 하나로)"
    if not 3 <= len(m["NAME"]) <= 100:
        return f"NAME 길이 {len(m['NAME'])}자: 3~100자로"
    if m.get("LANE") not in ("A", "B", "C", "D"):
        return "LANE 오류"
    if m.get("SIDE") not in ("LONG", "SHORT", "BOTH"):
        return "SIDE 오류"
    ex = m.get("EXIT")
    if not isinstance(ex, dict) or set(ex) != set(EXIT_LIMITS):
        return f"EXIT는 {', '.join(EXIT_LIMITS)} 네 개 필요 (안 쓰면 None)"
    for k, (lo, hi) in EXIT_LIMITS.items():
        v = ex[k]
        if v is None and k in ("tp_r", "trail_atr"):
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            return f"EXIT {k}={v!r} 범위 밖 ({lo}~{hi})"
    return ""


def meta(source):
    """NAME / LANE / SIDE / EXIT of an already checked file."""
    out = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("NAME", "LANE", "SIDE", "EXIT"):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out
