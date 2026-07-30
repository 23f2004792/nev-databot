"""Data-analyst Telegram bot — TDS Project 1.

An LLM agent that answers data-analysis questions sent over Telegram.
Replies to every message with exactly one JSON object:
    {"answer": <shaped as the question asks>, "log_url": "<public JSONL log>"}

Architecture:
  - FastAPI app serves /health and /run.jsonl (the public agent log).
  - A background thread long-polls Telegram getUpdates (offset persisted to
    disk so a host restart never re-delivers/re-answers old updates).
  - Each incoming message runs an agentic loop (OpenAI-compatible chat with a
    run_python tool) until the model produces the final JSON answer.
  - A keep-warm thread pings our own public URL so a free host never idles out.
"""

import ast
import io
import json
import os
import re
import threading
import time
import traceback
import contextlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests
from fastapi import FastAPI
from fastapi.responses import FileResponse, PlainTextResponse

from dotenv import load_dotenv
load_dotenv()

# ---------------------------------------------------------------- config
BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
AIPIPE_TOKEN = os.environ.get("AIPIPE_TOKEN", "")
MODEL = os.environ.get("MODEL", "gpt-4o")                     # gpt-4o-mini gets facts wrong — use frontier
MODEL_BASE_URL = os.environ.get("MODEL_BASE_URL", "https://aipipe.org/openai/v1")
BASE_URL = os.environ.get("BASE_URL", "http://localhost:8000").rstrip("/")
LOG_PATH = os.environ.get("LOG_PATH", "run.jsonl")            # relative — works locally (Windows) and on Render
OFFSET_PATH = os.environ.get("OFFSET_PATH", "tg_offset.txt")  # survives process restarts within the same instance
LOG_URL = f"{BASE_URL}/run.jsonl"
TG_API = f"https://api.telegram.org/bot{BOT_TOKEN}"

MAX_AGENT_STEPS = 15
PY_TIMEOUT = 60          # seconds for one run_python call
ANSWER_BUDGET = 210      # wall-clock seconds before we force a final answer (per message; timeout budget is 300s)

_log_lock = threading.Lock()
_offset_lock = threading.Lock()
_histories: dict[int, list[dict]] = {}   # chat_id -> chat-completion messages
_hist_lock = threading.Lock()


# ---------------------------------------------------------------- logging
def log_event(**fields):
    fields["ts"] = datetime.now(timezone.utc).isoformat()
    line = json.dumps(fields, ensure_ascii=False, default=str)
    with _log_lock:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# ---------------------------------------------------------------- offset persistence
def load_offset() -> int:
    try:
        return int(open(OFFSET_PATH, "r", encoding="utf-8").read().strip())
    except Exception:
        return 0


def save_offset(offset: int):
    with _offset_lock:
        tmp = OFFSET_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(str(offset))
        os.replace(tmp, OFFSET_PATH)


# ---------------------------------------------------------------- tools
_ns_lock = threading.Lock()
_namespaces: dict[str, dict] = {}   # run_id -> persistent exec globals (REPL-like)


def get_namespace(run_id) -> dict:
    """One long-lived exec namespace per QUESTION, so variables persist between
    run_python calls within a single agent loop the way the model expects in a
    REPL (without this the agent burns steps on NameError and re-pastes whole
    scripts) — but are NOT shared across questions. The grader sends every
    question to the same chat, so chat-scoped state would let a stale df/table
    from an earlier question silently contaminate a later answer."""
    with _ns_lock:
        ns = _namespaces.get(run_id)
        if ns is None:
            ns = {"__name__": "__main__"}
            _namespaces[run_id] = ns
        return ns


def drop_namespace(run_id):
    with _ns_lock:
        _namespaces.pop(run_id, None)


def run_python(code: str, run_id=None) -> str:
    """Execute Python code, return captured stdout (or the error).

    Namespace persists per question-run, and a trailing bare expression is
    echoed (like a notebook cell) so the model needn't retry with print()."""
    out = io.StringIO()
    env = get_namespace(run_id) if run_id is not None else {"__name__": "__main__"}

    def target():
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                try:
                    tree = ast.parse(code)
                except SyntaxError:
                    exec(code, env)  # re-raises with a proper traceback below
                    return
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    head = ast.Module(body=tree.body[:-1], type_ignores=[])
                    tail = ast.Expression(body=tree.body[-1].value)
                    exec(compile(head, "<agent>", "exec"), env)
                    value = eval(compile(tail, "<agent>", "eval"), env)
                    if value is not None:
                        # Unwrap numpy/pandas scalars so the model sees plain
                        # Python (np.float64(44.0) -> 44) and doesn't transcribe
                        # a float where the grader expects an int.
                        item = getattr(value, "item", None)
                        if callable(item) and getattr(value, "ndim", None) == 0:
                            try:
                                value = value.item()
                            except Exception:
                                pass
                        if isinstance(value, float) and value.is_integer():
                            value = int(value)
                        print(repr(value))
                else:
                    exec(compile(tree, "<agent>", "exec"), env)
        except Exception:
            out.write("\n" + traceback.format_exc(limit=4))

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(PY_TIMEOUT)
    if t.is_alive():
        return "ERROR: code timed out after %ss" % PY_TIMEOUT
    text = out.getvalue()
    return text[-8000:] if text else "(no output — use print())"


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Run Python code on the server and get its output. "
                "pandas, numpy, requests, bs4, openpyxl are installed and the "
                "network is available (download public datasets with requests). "
                "STATE PERSISTS between calls while you work on THIS question: "
                "variables, imports and objects you defined in earlier steps are "
                "still available, so write short incremental follow-up snippets "
                "instead of re-pasting the whole script. State is cleared when a "
                "new question starts, so never rely on data from an earlier question. "
                "A trailing bare expression is echoed like a notebook cell; "
                "print() also works."
            ),
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Python source to execute"}},
                "required": ["code"],
            },
        },
    }
]

SYSTEM_PROMPT = """You are an expert data-analyst agent answering questions sent to a Telegram bot.

Rules:
1. Work out the answer to the user's LATEST message. Earlier messages in the chat are context for multi-turn tasks.
2. The message may embed data inline, or reference a public dataset (MOSPI, data.gov.in, Wikipedia, etc.). Use the run_python tool to fetch data and compute — do not guess numeric or dataset-specific results you can compute.
2a. If a tool call errors or returns unexpected output (e.g. a parser found no table, a request 404s, a selector matched nothing), you MUST debug and retry with corrected code — print intermediate values (e.g. page structure, available table classes, response status) to diagnose it. Do not give up after one failed attempt while you still have steps remaining.
2b. Only fall back to answering from your own knowledge, without a successful tool result, as an absolute last resort when you are almost out of steps/time AND every reasonable fetch/parse approach has failed — and even then, prefer this only for genuinely well-known, stable facts (e.g. capital cities), never for a specific numeric statistic the question is clearly asking you to compute from a named dataset.
2c. When parsing numbers scraped from web tables (areas, populations, currency, etc.), always strip thousands-separator commas (and footnote markers in parentheses/brackets) before converting to int/float — do not rely on a bare digit-regex on unstripped text, since "342,239" will silently truncate to "342". Before finalizing an answer derived from scraped data, sanity-check its plausibility (e.g. print the full sorted list of values, not just the max, and confirm the winner isn't implausibly small/large for the domain) rather than trusting the first result that runs without an exception.
3. The message usually spells out the exact JSON shape it wants, e.g. Reply with ONLY {"answer": {"state": "<state>"}, "log_url": "..."}.
4. When you are ready to answer, reply with ONLY that JSON object — no prose, no markdown fences. Use a placeholder like "LOG_URL" for the log_url value; the harness substitutes the real URL. Match the requested shape for "answer" EXACTLY (keys, nesting, types: numbers as numbers unless a string is asked for).
5. If the message does not specify a shape, reply {"answer": <your concise answer>, "log_url": "LOG_URL"}.
6. If a mid-conversation message is only setup/context ("I will send data next"), still reply with {"answer": "ok", "log_url": "LOG_URL"} unless it asks something.
7. Round numbers as instructed; if unspecified, give reasonable precision. Never add keys that were not asked for inside "answer".
8. You MUST reply to every single message you receive, even setup/context-only ones — never stay silent on a turn.
"""


# ---------------------------------------------------------------- llm
def chat_completion(messages, use_tools=True):
    body = {"model": MODEL, "messages": messages, "temperature": 0}
    if use_tools:
        body["tools"] = TOOLS
    r = requests.post(
        f"{MODEL_BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {AIPIPE_TOKEN}",
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (data-analyst-bot)",
        },
        json=body,
        timeout=180,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]


def extract_json(text: str):
    """Pull the first balanced JSON object out of model text."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.M)
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if esc:
            esc = False
            continue
        if c == "\\":
            esc = True
            continue
        if c == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def normalize_numbers(value):
    """Turn whole-number floats into ints recursively (44.0 -> 44).

    The grader compares answers exact-match, so a float where an int was
    expected scores zero. numpy/pandas results frequently arrive as floats."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, list):
        return [normalize_numbers(v) for v in value]
    if isinstance(value, dict):
        return {k: normalize_numbers(v) for k, v in value.items()}
    return value


def solve(chat_id: int, question: str) -> str:
    """Run the agent loop; return the final JSON reply text."""
    run_id = f"{chat_id}:{time.time()}:{threading.get_ident()}"
    with _hist_lock:
        history = _histories.setdefault(chat_id, [])
        history.append({"role": "user", "content": question})
        del history[:-20]  # keep the last 20 turns
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + list(history)

    log_event(event="question", chat_id=chat_id, text=question)

    final_text = None
    deadline = time.time() + ANSWER_BUDGET
    for step in range(MAX_AGENT_STEPS):
        out_of_time = time.time() > deadline
        if out_of_time:
            messages.append({
                "role": "user",
                "content": "Time is up. Reply NOW with only your best final JSON object.",
            })
        try:
            msg = chat_completion(messages, use_tools=not out_of_time)
        except Exception as e:
            log_event(event="llm_error", chat_id=chat_id, error=str(e))
            time.sleep(2)
            try:
                msg = chat_completion(messages, use_tools=True)
            except Exception as e2:
                log_event(event="llm_error_final", chat_id=chat_id, error=str(e2))
                break
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            messages.append(msg)
            for tc in tool_calls:
                try:
                    code = json.loads(tc["function"]["arguments"]).get("code", "")
                except json.JSONDecodeError:
                    code = tc["function"]["arguments"]
                log_event(event="tool_call", chat_id=chat_id, step=step, code=code[:4000])
                output = run_python(code, run_id)
                log_event(event="tool_result", chat_id=chat_id, step=step, output=output[:4000])
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": output})
            continue
        final_text = msg.get("content") or ""
        break

    obj = extract_json(final_text) if final_text else None
    drop_namespace(run_id)   # free per-question exec state
    if obj is None:
        obj = {"answer": (final_text or "unable to determine").strip()[:1000]}
    if "answer" not in obj:
        obj = {"answer": obj}
    obj["answer"] = normalize_numbers(obj["answer"])
    obj["log_url"] = LOG_URL
    reply = json.dumps(obj, ensure_ascii=False)

    with _hist_lock:
        _histories.setdefault(chat_id, []).append({"role": "assistant", "content": reply})
    log_event(event="answer", chat_id=chat_id, reply=reply)
    return reply


# ---------------------------------------------------------------- telegram
def tg(method, **params):
    r = requests.post(f"{TG_API}/{method}", json=params, timeout=65)
    return r.json()


def handle_update(upd, offset_after):
    msg = upd.get("message") or upd.get("edited_message")
    try:
        if msg:
            text = msg.get("text") or msg.get("caption") or ""
            chat_id = msg["chat"]["id"]
            if text:
                try:
                    reply = solve(chat_id, text)
                except Exception:
                    log_event(event="agent_crash", chat_id=chat_id, error=traceback.format_exc())
                    reply = json.dumps({"answer": "internal error", "log_url": LOG_URL})
                tg("sendMessage", chat_id=chat_id, text=reply)
    finally:
        # Persist offset AFTER attempting to answer, so a crash mid-reply causes
        # a retry on restart rather than a silently skipped question.
        save_offset(offset_after)


def poll_loop():
    log_event(event="startup", base_url=BASE_URL, model=MODEL)
    offset = load_offset()
    pool = ThreadPoolExecutor(max_workers=6)
    while True:
        try:
            resp = requests.get(
                f"{TG_API}/getUpdates",
                params={"offset": offset, "timeout": 50},
                timeout=65,
            ).json()
            for upd in resp.get("result", []):
                offset = upd["update_id"] + 1
                pool.submit(handle_update, upd, offset)
        except Exception as e:
            log_event(event="poll_error", error=str(e))
            time.sleep(5)


def keepwarm_loop():
    """Ping our own public URL so a free host never spins down."""
    while True:
        time.sleep(600)
        try:
            requests.get(f"{BASE_URL}/health", timeout=30)
        except Exception:
            pass


# ---------------------------------------------------------------- web app
app = FastAPI()


@app.on_event("startup")
def _start():
    if not os.path.exists(LOG_PATH):
        log_event(event="log_created")
    threading.Thread(target=poll_loop, daemon=True).start()
    threading.Thread(target=keepwarm_loop, daemon=True).start()


@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    return {"ok": True, "model": MODEL, "log_url": LOG_URL}


@app.get("/run.jsonl")
def run_log():
    if os.path.exists(LOG_PATH):
        return FileResponse(LOG_PATH, media_type="application/jsonl; charset=utf-8", filename="run.jsonl")
    return PlainTextResponse("", media_type="application/jsonl")


@app.get("/")
def root():
    return {"service": "data-analyst-telegram-bot", "log_url": LOG_URL}