"""Strategy competition (AUTONOMY_PLAN.md phase 4, owner's features 1 and 3). As the AI user, back to back
(`--loop`, owner 2026-11-30: "run until the usage limit"), one lane per attempt:
  A Supertrend 중심   B RSI + 거래량   C 다중 시간봉 추세   D 변동성 돌파
  1. WRITER   the free AIs, Gemini CLI and Qwen Code (owner's logins), taking turns; Claude only when none is up. It sees only the FIND period
              through one fixed lab command, the lane's earlier attempts (from both AIs) and the indicator library.
              Files only in its workspace; never the logins, ai.db, the outbox or the repos; no web
  2. JUDGE    ai_lab.py, fixed code, evaluates FIND + the two CHECK periods the writer never saw, with the luck
              baseline. The more attempts in 30 days, the higher the bar (many tries -> some pass by luck)
  3. REVIEWER Claude (else another free AI, else a fresh session of the writer), read-only, sees only the file
              and the numbers (not the writer's reasoning), and answers approve / reject in JSON
  4. passed both -> committed to the AI repo, approve-<id>.json in the outbox; the bot asks the owner on Telegram.
     Approved strategies run as PAPER engines; only '엔진 ai_<id> live 확인' would ever trade them.
An AI that gives no answer (usage limit, logged out) rests 30 min, doubling up to 4 h; the other goes on.
Every attempt is recorded in ai.db (experiments)."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import ai_db
import ai_guard
import ai_lab

HERE = os.path.dirname(os.path.abspath(__file__))
TOKEN_FILE = os.environ.get("AI_CLAUDE_TOKEN", os.path.expanduser("~/.claude_token"))
CLAUDE = os.environ.get("AI_CLAUDE", os.path.expanduser("~/.local/bin/claude"))
CREDENTIALS = os.environ.get("AI_CLAUDE_CREDENTIALS", os.path.expanduser("~/.claude/.credentials.json"))
GEMINI = os.environ.get("AI_GEMINI", os.path.expanduser("~/.local/node/bin/gemini"))
GEMINI_CREDENTIALS = os.environ.get("AI_GEMINI_CREDENTIALS", os.path.expanduser("~/.gemini/gemini-credentials.json"))
WORK = os.environ.get("AI_WORK", "/srv/coinai/work/dev")
REPO = os.environ.get("AI_REPO", "/srv/coinai/repo.git")
# free-tier Gemini: the default model often answers 429 / 503; the first of these that answers the check is used
QWEN = os.environ.get("AI_QWEN", os.path.expanduser("~/.local/node/bin/qwen"))
GEMINI_MODELS = ("gemini-3-flash-preview", "gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-3.8-flash", "gemini-2.5-pro")
# Qwen Code runs free OpenRouter models (owner's key in ~/.qwen/settings.json; Qwen's own free login was removed).
# Free models come and go on OpenRouter: these answered on 2026-12-01; each must be listed in that settings file
QWEN_SETTINGS = os.environ.get("AI_QWEN_SETTINGS", os.path.expanduser("~/.qwen/settings.json"))
# openrouter/free (OpenRouter picks a free model that is up) answered fastest; a slow first model made the check
# time out and Qwen rest for hours
QWEN_MODELS = ("openrouter/free", "nvidia/nemotron-3-ultra-550b-a55b:free", "google/gemma-4-31b-it:free")
STATE = os.environ.get("AI_DEV_STATE", os.path.join(os.path.dirname(ai_db.DB), "dev_state.json"))
LANES = {"A": "Supertrend 중심 (Supertrend 방향 전환, 되돌림 후 재확인, 기간·배수 조합, 필터)",
         "B": "RSI + 거래량 (RSI 과열·과매도·다이버전스와 거래량 급증의 조합)",
         "C": "다중 시간봉 추세 (ai_ta.higher로 1시간·4시간 추세를 보고 15분봉에서 진입 시점)",
         "D": "변동성 돌파 (볼린저 수축 후 확장, ATR 급증, 고점·저점 돌파)"}
WRITER_MIN, REVIEW_MIN, MAX_TURNS = 40, 10, 60
COOL_MIN, COOL_MAX = 30 * 60, 4 * 3600
SECRET_MARKS = ("sk-ant-", "ya29.", "1//0", "sk-or-")  # Claude / Google / OpenRouter secrets: never stored or published
# the writer's only command: the lab from the deployed code (read-only for the AI user), FIND period only
LAB_CMD = f"python3 {os.path.join(HERE, 'ai_lab.py')} find strategy.py"
# never readable / writable by a Claude session: the logins, the memory, the outbox, the repos
PRIVATE = ["~/**", "//srv/coinai/db/**", "//srv/coinai/outbox/**", "//srv/coinai/repo.git/**", "/" + WORK + "/repo/**"]

TEMPLATE = '''import ai_ta

NAME = "lane X: short description"
LANE = "X"
SIDE = "BOTH"  # "LONG", "SHORT" or "BOTH"
EXIT = {"stop_atr": 2.0, "tp_r": None, "trail_atr": 2.0, "hold_hours": 24}  # ATR14 of 15m candles


def signals(c):
    """c: dict of lists over closed 15m candles, oldest first: t (open ms), o, h, l, c, v, btc (BTC close).
    Return a list of the same length: "LONG" / "SHORT" / None for each candle, deciding at its close using
    candles 0..i only. The trade opens at the next candle's open."""
    out = [None] * len(c["c"])
    return out
'''

WRITER_PROMPT = """당신은 코인 선물 자동매매 봇의 전략 연구원입니다. 이번 과제는 레인 {lane}: {brief}.

할 일: 이 폴더의 strategy.py 하나를 완성하세요. 형식은 strategy.py에 이미 있는 틀과 GUIDE.md를 따릅니다.
- import는 ai_ta와 math만 됩니다. 지표 목록과 사용법은 ai_ta_reference.py를 읽으세요.
- signals(c)는 i번째 값을 정할 때 0..i 캔들만 써야 합니다. 미래 캔들을 쓰면 실험실이 잡아내고 탈락합니다.
- 평가는 `{lab}` 명령으로만 할 수 있습니다. 40개 코인 15분봉의 앞쪽 60% 기간(탐색 기간)만 보여줍니다.
  나머지 40%(검증 기간 둘)는 당신이 볼 수 없고, 끝난 뒤 고정된 코드가 따로 평가합니다.
- 합격 기준(세 기간 모두): 거래 수(탐색 100건+, 검증 각 40건+), 평균 > 0, PF >= 1.1, 같은 수의 무작위 진입보다
  나은 정도 탐색 95%+, 검증 90%+ (최근 시도가 많으면 더 높아짐). 비용 0.14% 포함.
- 과최적화하지 마세요. 파라미터는 적게, 숫자는 둥글게, 이유가 설명되는 규칙만. 탐색 기간 숫자를 끝까지
  짜내면 검증 기간에서 떨어집니다. 평가는 최대 {runs}번까지만 돌리세요(한 번에 1~3분).
- 이 레인의 이전 시도(다른 AI 것 포함)는 HISTORY.md에 있습니다. 같은 아이디어를 반복하지 마세요.
- 끝나면 strategy.py만 남기고, 마지막 답에 전략을 한 줄로 설명하세요."""

REVIEW_PROMPT = """당신은 독립 검토자입니다. 다른 AI가 만든 매매 전략 strategy.py와, 고정된 평가 코드가 낸 결과 metrics.json이
이 폴더에 있습니다. 만든 쪽의 설명은 없습니다. REVIEW.md의 기준으로 검토하세요. 파일은 읽기만 하세요.
답은 마지막에 다음 형식의 JSON 한 줄만: {"approve": true 또는 false, "reasons": ["...", "..."]}
한국어로, 이유는 3개 이내로 짧게."""

REVIEW_GUIDE = """# 검토 기준
1. 미래 데이터: signals(c)의 i번째 값이 i보다 뒤의 값(c[...][i+k], 전체 길이 기준 정규화, 전체 평균 등)을 쓰는가
2. 과최적화: 이유 없는 정밀한 숫자, 조건이 너무 많음, 상위 5건 비중이 큰데 그게 전부인 결과
3. 결과의 일관성: 탐색과 검증 A·B의 평균·PF·롱숏 구성이 비슷한가, 한쪽 방향이나 한 기간에만 기대는가
4. 실제 매매 가능성: 거래 수가 너무 많아 비용에 민감하지 않은가, 청산 설정이 말이 되는가
5. 코드: 읽기 쉬운가, 예외 상황(값이 NaN, 길이 부족)에서 None을 돌려주는가
하나라도 심각하면 approve false."""


# ---------- the AIs ----------
def token():
    """The long-lived token from TOKEN_FILE (sk-ant-...), '' when Claude Code's own stored login is used instead
    (the owner ran `claude` and logged in as this user), None when neither exists."""
    try:
        t = "".join(open(TOKEN_FILE).read().split())
        if t.startswith("sk-ant-"):
            return t
    except OSError:
        pass
    return "" if os.path.exists(CREDENTIALS) else None


def _env(extra=None):
    return {"PATH": f"{os.path.dirname(GEMINI)}:/usr/bin:/bin", "HOME": os.path.expanduser("~"), "LANG": "C.UTF-8",
            "DISABLE_AUTOUPDATER": "1", "DISABLE_TELEMETRY": "1", "NO_BROWSER": "true", **(extra or {})}


def claude(prompt, cwd, tools, minutes, tok):
    """Headless Claude Code run -> final text ('' on failure). Only the listed tools, no web, no MCP servers."""
    cmd = [CLAUDE, "-p", prompt, "--output-format", "json", "--max-turns", str(MAX_TURNS), "--strict-mcp-config",
           "--allowedTools", *tools,
           "--disallowedTools", "WebFetch", "WebSearch", "Task", "NotebookEdit",
           *[f"{tool}({path})" for path in PRIVATE for tool in ("Read", "Edit")]]
    try:
        p = subprocess.run(cmd, cwd=cwd, env=_env({"CLAUDE_CODE_OAUTH_TOKEN": tok} if tok else {}), capture_output=True,
                           text=True, timeout=minutes * 60)
        return json.loads(p.stdout).get("result", "") if p.stdout.strip() else ""
    except (subprocess.TimeoutExpired, ValueError, OSError):
        return ""


def gemini(prompt, cwd, minutes, write, model=None, binary=None, home=".gemini", edit="auto_edit"):
    """Headless Gemini CLI run -> final text ('' on failure). Its file tools stay inside cwd (the CLI's own rule),
    web tools and MCP servers are off (workspace settings), the only shell command it may run is the lab
    (write=True); write=False is its read-only plan mode, for reviews."""
    os.makedirs(os.path.join(cwd, home), exist_ok=True)
    with open(os.path.join(cwd, home, "settings.json"), "w", encoding="utf-8") as fh:
        json.dump({"tools": {"exclude": ["web_fetch", "google_web_search", "save_memory"]}, "mcpServers": {}}, fh)
    cmd = [binary or GEMINI, "-p", prompt, "-o", "json"] + (["-m", model] if model else []) + (
        ["--approval-mode", edit, "--allowed-tools", f"run_shell_command({LAB_CMD})"] if write
        else ["--approval-mode", "plan"])
    try:
        # trusted, or the CLI ignores the workspace settings (web tools off) and the approval mode
        p = subprocess.run(cmd, cwd=cwd, env=_env({"GEMINI_CLI_TRUST_WORKSPACE": "true"}), capture_output=True, text=True,
                           timeout=minutes * 60,
                           stdin=subprocess.DEVNULL)
        return final_text(p.stdout)
    except (subprocess.TimeoutExpired, ValueError, OSError):
        return ""


def final_text(stdout):
    """The answer in a CLI's JSON output: Gemini prints one object {"response"}, Qwen a list of events whose last
    has "result". Anything before the JSON (warnings) is skipped."""
    starts = [i for i in (stdout.find("["), stdout.find("{")) if i >= 0]
    if not starts:
        return ""
    out = json.loads(stdout[min(starts):])
    if isinstance(out, list):
        out = next((e for e in reversed(out) if isinstance(e, dict) and "result" in e), {})
    return str(out.get("response") or out.get("result") or "")


class Claude:
    name = "claude"

    def __init__(self):
        self.tok = token()

    def ready(self):
        return self.tok is not None

    def ask(self, prompt, cwd, minutes, write):
        tools = ["Read", "Write", "Edit", f"Bash({LAB_CMD})"] if write else ["Read"]
        return claude(prompt, cwd, tools, minutes, self.tok)


class Gemini:
    name = "gemini"
    tok = None
    model = None

    def ready(self):
        return os.path.exists(GEMINI) and os.path.exists(GEMINI_CREDENTIALS)

    models = GEMINI_MODELS

    def check(self, cwd):
        """The first model that answers (free tiers: some models are out of quota or overloaded at times)."""
        for m in self.models:
            self.model = m
            if "OK" in self.ask("Reply with exactly: OK", cwd, 3, False):
                return True
        return False

    def ask(self, prompt, cwd, minutes, write):
        return gemini(prompt, cwd, minutes, write, self.model)


class Qwen(Gemini):
    """Qwen Code: a Gemini CLI fork with the same flags and file rules (its own login and settings folder)."""
    name = "qwen"

    models = QWEN_MODELS

    def ready(self):
        try:
            return os.path.exists(QWEN) and "OPENROUTER_API_KEY" in open(QWEN_SETTINGS).read()
        except OSError:
            return False

    def ask(self, prompt, cwd, minutes, write):
        return gemini(prompt, cwd, minutes, write, self.model, binary=QWEN, home=".qwen", edit="auto-edit")


# owner 2026-12-01: "use less Claude, give the work to the other AIs": the free AIs write and Claude reviews (rare:
# only what the fixed judge passed); Claude writes only while no free AI is up
WRITERS = [Gemini, Qwen]  # owner 2026-12-05: Claude off for now (neither writes nor reviews); add Claude back here


def _state():
    try:
        return json.load(open(STATE))
    except (OSError, ValueError):
        return {}


def rest(name, now):
    """The AI gave no answer (most likely its usage limit): it rests 30 min, doubling up to 4 h."""
    st = _state()
    wait = min(COOL_MAX, max(COOL_MIN, 2 * st.get(name, {}).get("wait", 0)))
    st[name] = {"until": now + wait, "wait": wait}
    with open(STATE + ".tmp", "w") as fh:
        json.dump(st, fh)
    os.replace(STATE + ".tmp", STATE)


def available(now, check=True):
    """Logged-in AIs not resting, each checked with a one-word answer (a usage limit fails it)."""
    out = []
    for cls in WRITERS:
        ai = cls()
        if not ai.ready() or now < _state().get(ai.name, {}).get("until", 0):
            continue
        empty = os.path.join(WORK, "check")  # an empty folder: the check must not look at other files
        os.makedirs(empty, exist_ok=True)
        ok = not check or not hasattr(ai, "check") or ai.check(empty)  # Claude is not pinged: it only reviews
        if not ok:
            rest(ai.name, now)
            continue
        st = _state()
        if st.pop(ai.name, None) is not None:
            with open(STATE + ".tmp", "w") as fh:
                json.dump(st, fh)
            os.replace(STATE + ".tmp", STATE)
        out.append(ai)
    return out


# ---------- one attempt ----------
def gate(db, now):
    """The more strategies tried in 30 days, the higher the bar: with many tries some pass by luck alone."""
    n = db.execute("SELECT COUNT(*) FROM experiments WHERE kind = 'strategy' AND created >= ?",
                   (int(now) - 30 * 86400,)).fetchone()[0]
    g = dict(ai_lab.GATE)
    if n > 50:
        g.update(find_rank=0.97, check_rank=0.98)
    elif n > 10:
        g.update(check_rank=0.95)
    return g, n


def _last(db):
    r = db.execute("SELECT params FROM experiments WHERE kind = 'strategy' ORDER BY id DESC LIMIT 1").fetchone()
    return json.loads(r["params"]) if r else {}


def next_lane(db):
    order, last = list(LANES), _last(db).get("lane")
    return order[(order.index(last) + 1) % 4] if last in order else "A"


def next_writer(db, ais):
    """Take turns between the available AIs."""
    names, prev = [a.name for a in ais], _last(db).get("writer", "claude")
    return ais[(names.index(prev) + 1) % len(ais)] if prev in names else ais[0]


def history(db, lane):
    rows = db.execute("SELECT created, params, backtest, verdict FROM experiments WHERE kind = 'strategy' ORDER BY id").fetchall()
    out = []
    for r in rows:
        p, b = json.loads(r["params"]), json.loads(r["backtest"] or "{}")
        if p["lane"] != lane:
            continue
        f = (b.get("periods") or {}).get("find", {})
        out.append(f"- {time.strftime('%m-%d', time.gmtime(r['created']))} [{p.get('writer', 'claude')}] {p.get('name', '?')}: "
                   f"{p.get('idea', '')} | 탐색 {f.get('n', 0)}건 평균 {f.get('mean', 0):+.3f}% PF {f.get('pf', 0)} | 결과 {r['verdict']}")
    return "\n".join(out[-20:]) or "(이전 시도 없음)"


def workspace(run_id, lane, db):
    d = os.path.join(WORK, run_id)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "strategy.py"), "w", encoding="utf-8").write(TEMPLATE.replace('"X"', f'"{lane}"'))
    shutil.copy(os.path.join(HERE, "ai_ta.py"), os.path.join(d, "ai_ta_reference.py"))
    open(os.path.join(d, "HISTORY.md"), "w", encoding="utf-8").write(f"# 레인 {lane} 이전 시도\n{history(db, lane)}\n")
    open(os.path.join(d, "GUIDE.md"), "w", encoding="utf-8").write(
        ai_guard.__doc__ + "\n\nEXIT 범위: " + json.dumps(ai_guard.EXIT_LIMITS) + "\n\n" + ai_lab.__doc__)
    return d


def review(src, result, reviewer, run_id):
    d = os.path.join(WORK, run_id + "-review")
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "strategy.py"), "w", encoding="utf-8").write(src)
    open(os.path.join(d, "metrics.json"), "w", encoding="utf-8").write(json.dumps(result, ensure_ascii=False, indent=1))
    open(os.path.join(d, "REVIEW.md"), "w", encoding="utf-8").write(REVIEW_GUIDE)
    text = reviewer.ask(REVIEW_PROMPT, d, REVIEW_MIN, False)
    try:
        j = json.loads(text[text.rindex("{"):text.rindex("}") + 1])
        return bool(j.get("approve")), [str(x)[:200] for x in j.get("reasons", [])][:3]
    except ValueError:
        return False, ["검토자 응답을 읽을 수 없음"]


def publish(src, lane, result, reasons, db, now):
    """Commit the strategy to the AI repo and ask the owner (outbox)."""
    n = 1 + db.execute("SELECT COUNT(*) FROM experiments WHERE kind = 'strategy' AND verdict = 'proposed'").fetchone()[0]
    sid = f"{lane.lower()}{n}"
    clone = os.path.join(WORK, "repo")
    if not os.path.isdir(os.path.join(clone, ".git")):
        subprocess.run(["git", "clone", "-q", REPO, clone], check=True)
    git = lambda *a: subprocess.run(["git", "-C", clone, *a], check=True, capture_output=True, text=True).stdout.strip()
    branches = git("ls-remote", "--heads", "origin", "ai/strategies")
    if branches:
        git("fetch", "-q", "origin")
    git("checkout", "-q", "-B", "ai/strategies", *(["origin/ai/strategies"] if branches else []))
    path = f"ai_strategies/{sid}.py"
    os.makedirs(os.path.join(clone, "ai_strategies"), exist_ok=True)
    open(os.path.join(clone, path), "w", encoding="utf-8", newline="\n").write(src)
    git("add", path)
    git("-c", "user.name=coinai", "-c", "user.email=coinai@localhost", "commit", "-q", "-m",
        f"AI strategy {sid}: {result['name']}\n\n{ai_lab.describe(result)}\n\nReviewer: {'; '.join(reasons)}")
    git("push", "-q", "origin", "ai/strategies")
    sha = git("rev-parse", "HEAD")
    req = {"id": sid, "lane": lane, "name": result["name"], "commit": sha, "path": path,
           "sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(), "summary": ai_lab.describe(result),
           "review": reasons, "exit": result["exit"], "side": result["side"]}
    out = os.path.join(ai_db.OUTBOX, f"approve-{sid}.json")
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(req, fh, ensure_ascii=False)
    os.replace(out + ".tmp", out)
    return sid


def run(db, now=None, ais=None):
    """One attempt: the next lane, written by the next available AI, reviewed by another one when there is one."""
    now = now or time.time()
    ai_lab.update()  # the candle cache is kept fresh even before any login
    ais = available(now) if ais is None else ais
    # owner 2026-12-01: the free AIs write; when none of them is up, Claude takes over
    writers = [a for a in ais if a.name != "claude"] or [a for a in ais if a.name == "claude"]
    if not writers:
        return "전략 경쟁: 쓸 수 있는 AI 없음 (로그인이 없거나 모두 사용 한도·과부하로 쉬는 중)"
    lane, writer = next_lane(db), next_writer(db, writers)
    reviewer = next((a for a in ais if a.name == "claude"), None) or         next((a for a in writers if a.name != writer.name), writer)  # each call is a fresh session
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now)) + f"-{writer.name}-{lane}"
    d = workspace(run_id, lane, db)
    idea = writer.ask(WRITER_PROMPT.format(lane=lane, brief=LANES[lane], runs=8, lab=LAB_CMD), d, WRITER_MIN, True)
    src = open(os.path.join(d, "strategy.py"), encoding="utf-8").read()
    secret = lambda text: (writer.tok and writer.tok in text) or any(m in text for m in SECRET_MARKS)
    idea = "" if secret(idea) else idea
    params = {"lane": lane, "run": run_id, "writer": writer.name, "reviewer": reviewer.name,
              "idea": idea.strip().splitlines()[-1][:200] if idea.strip() else ""}

    def record(verdict, backtest=None, extra=None):
        db.execute("INSERT INTO experiments (created, kind, params, backtest, paper, verdict) VALUES (?, 'strategy', ?, ?, ?, ?)",
                   (int(now), json.dumps({**params, "name": (backtest or {}).get("name", "")}, ensure_ascii=False),
                    json.dumps(backtest or {}, ensure_ascii=False), json.dumps(extra or {}, ensure_ascii=False), verdict))
        db.commit()

    label = f"전략 경쟁 레인 {lane} ({writer.name})"
    if secret(src) or src.strip() == TEMPLATE.replace('"X"', f'"{lane}"').strip():
        record("no_strategy")
        if not idea.strip():
            rest(writer.name, now)  # no answer at all: most likely its usage limit
        return f"{label}: 전략을 만들지 못함"
    g, tries = gate(db, now)
    try:
        result = ai_lab.evaluate(os.path.join(d, "strategy.py"))
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        record("lab_error", extra={"error": str(e)[:300]})
        return f"{label}: 평가 실패 ({str(e)[:80]})"
    saved, ai_lab.GATE = ai_lab.GATE, g
    try:
        result["passed"], result["why"] = ai_lab.verdict(result)
    finally:
        ai_lab.GATE = saved
    result["gate"] = {"tries_30d": tries, **g}
    if not result["passed"]:
        record("failed", result)
        return f"{label}: {result['name']} 탈락 ({result['why']})"
    ok, reasons = review(src, result, reviewer, run_id)
    if not ok:
        record("review_rejected", result, {"review": reasons})
        return f"{label}: {result['name']} 숫자는 통과, 검토자({reviewer.name}) 반대 ({'; '.join(reasons)[:120]})"
    sid = publish(src, lane, result, reasons, db, now)
    record("proposed", result, {"review": reasons, "id": sid})
    return f"{label}: {result['name']} 통과, 검토자({reviewer.name}) 찬성, 주인 승인 요청 (ai_{sid})"


def loop(pause=60, idle=600):
    """Back to back until stopped: the logged-in AIs take turns; one at its usage limit rests and the others go on;
    with none available it checks again every 10 minutes."""
    while True:
        db = ai_db.connect()
        with ai_db.run(db, "dev") as r:
            r.detail = run(db)
            print(r.detail, flush=True)
        db.close()
        time.sleep(idle if "쓸 수 있는 AI 없음" in r.detail else pause)


if __name__ == "__main__":
    if "--loop" in sys.argv:
        loop()
    db = ai_db.connect()
    with ai_db.run(db, "dev") as r:
        r.detail = run(db)
        print(r.detail)
