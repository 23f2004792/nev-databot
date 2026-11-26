# nev-databot

**A data-analyst agent you can talk to on Telegram.** Send it a question, with the data inline or a link to a public dataset. It writes and runs Python until it has the answer, then replies with a single JSON object and a link to a public log of every step it took.

Built for IIT Madras *Tools in Data Science*, Project 1.

```
You:  Which Indian state had the highest GSDP growth in 2022-23 per MOSPI?
      Reply with ONLY {"answer": {"state": "<state>"}, "log_url": "..."}
Bot:  {"answer": {"state": "..."}, "log_url": "https://<host>/run.jsonl"}
```

---

## How it works

```mermaid
flowchart LR
    TG[Telegram] -- long-poll getUpdates --> P[poll_loop<br/>ThreadPool x6]
    P --> S[solve: agent loop]
    S -- chat + tools --> LLM[(OpenAI-compatible<br/>LLM · gpt-4o)]
    LLM -- tool_call: run_python --> PY[Python sandbox<br/>per-question namespace]
    PY -- stdout / traceback --> S
    S -- final JSON --> TG
    S -. every step .-> LOG[(run.jsonl)]
    LOG --> API[FastAPI<br/>/run.jsonl · /health]
```

Each message goes through a **tool-calling agent loop**:

1. The question goes to the model along with the last 20 turns of that chat, so multi-turn tasks work.
2. The model can call one tool, `run_python`. It runs the code on the server with `pandas`, `numpy`, `requests`, `bs4` and `openpyxl` available, plus network access to fetch datasets.
3. The output or traceback goes back to the model. It debugs and retries until it has an answer.
4. The final reply is parsed into JSON, numbers are cleaned up (`44.0 → 44`), the real log URL is filled in, and the reply is sent.

## Engineering details worth noting

| Problem | What the bot does |
|---|---|
| Agents waste steps re-pasting whole scripts after a `NameError` | **Variables persist between `run_python` calls within one question.** Each question gets its own namespace, so data from an earlier question can never leak into a later answer. |
| Models forget to `print()` | A trailing bare expression is **echoed like a notebook cell** (via `ast`), and numpy/pandas scalars are unwrapped to plain Python. |
| Runaway loops and slow tools | Hard limits: **15 agent steps**, a **60 s timeout per tool call**, and a **210 s budget per answer**. When time runs out, tools are taken away and the model is told to answer now. |
| Models guess instead of computing | The system prompt makes the model compute rather than guess numbers from a named dataset, debug failed scrapes by printing the page structure, strip thousands separators (`"342,239"` must not become `342`), and sanity-check results before answering. |
| Host restarts re-answering old messages | The Telegram offset is written to disk atomically (`os.replace`) **after** each answer is attempted, so a crash leads to a retry, never a skipped question. |
| Free hosting tiers going to sleep | A keep-warm thread pings the bot's own `/health` endpoint every 10 minutes. |
| "Show your work" | Every question, tool call, tool result, error and answer is written to `run.jsonl` and served publicly at `/run.jsonl`. |

## Running it

```bash
git clone https://github.com/23f2004792/nev-databot.git
cd nev-databot
pip install -r requirements.txt
cp .env.example .env        # then fill in the values below
uvicorn bot:app --host 0.0.0.0 --port 8000
```

| Variable | Purpose |
|---|---|
| `BOT_TOKEN` | Telegram bot token from @BotFather |
| `AIPIPE_TOKEN` | API key for the OpenAI-compatible endpoint |
| `MODEL` | Default `gpt-4o` (gpt-4o-mini got facts wrong too often) |
| `MODEL_BASE_URL` | Default `https://aipipe.org/openai/v1` |
| `BASE_URL` | The bot's public URL, used to build `log_url` and for keep-warm |

### After it's running

1. Open `http://localhost:8000/health`. You should see `{"ok": true, "model": "...", "log_url": "..."}`.
2. Message your bot on Telegram, for example: *"What is the median of 3, 9, 4, 12, 7? Reply with ONLY {"answer": <number>, "log_url": "..."}"*.
3. Open `http://localhost:8000/run.jsonl` to watch the agent's trace (`question → tool_call → tool_result → answer`).
4. To deploy (for example on Render), set the same environment variables in the dashboard, set `BASE_URL` to the service URL, and use `uvicorn bot:app --host 0.0.0.0 --port $PORT` as the start command.

> ⚠️ `run_python` executes model-written code on the host. Deploy it in an isolated container, not on a machine that holds anything you care about.

## Stack

Python · FastAPI · OpenAI-compatible function calling · Telegram Bot API · pandas / BeautifulSoup
