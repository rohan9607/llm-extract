# llm-extract

Turn messy customer emails into clean, validated JSON, using a **local LLM** (Llama 3.2 3B via Ollama),
**schema-constrained decoding**, **Pydantic validation** and an automatic **retry loop**.

**Input** (a real-world-style email):
```text
hi there, this is priya sharma, my order #48213 never arrived!!
you can reach me at priya.s@example.com. pls fix asap
```

**Output** (a typed Python object, validated against a schema):
```text
name='Priya Sharma' email='priya.s@example.com' order_id=48213
```

---

## Why I built this

I'm learning to build **production-style AI systems**, not just call a model in a notebook.
This repo is part of a 19-week AI engineering roadmap. The goal was to take one LLM task (information
extraction) and wrap it the way a real team would: typed, logged, validated, linted and version-controlled.

Things I learned building it:
- **How LLMs generate text:** logits → temperature → softmax → top-k / top-p sampling, and why `temperature=0`
  gives repeatable output for extraction tasks.
- **Structured output:** asking for JSON in the prompt isn't enough. Passing a **JSON schema** to the model
  (`format=`) constrains decoding, so the output always has the right shape.
- **Validation and retries:** never trust model output. Validate it with Pydantic, and if it fails, send the
  model its own answer plus the error and try again, with a cap on attempts.
- **Engineering basics:** a `uv` package with a src layout, type hints checked by **mypy**, **logging** with
  levels instead of `print`, **ruff** for lint and format, **pre-commit** hooks, and Git/GitHub over SSH.

## How it works

```text
extract_order(email)
   │
   ├─ 1. Build the prompt: a fixed instruction template plus the email text
   ├─ 2. Call llama3.2:3b via Ollama
   │       format = Order JSON schema   (constrained decoding)
   │       temperature = 0              (deterministic)
   ├─ 3. Validate the reply with Pydantic → Order(name, email, order_id)
   │       ├─ valid   → return the Order
   │       └─ invalid → log a warning, append the reply + error to the chat, retry
   └─ 4. After max_attempts failures → log an error, return None
```

```python
class Order(BaseModel):
    name: str
    email: str
    order_id: int

def extract_order(email: str, max_attempts: int = 3) -> Order | None: ...
```

Logging shows each step (set the level to `DEBUG` to also see the raw model output):
```text
INFO  __main__: Attempt 1 of 3
DEBUG __main__: Raw model output: {"name": "Priya Sharma", "email": "priya.s@example.com", "order_id": 48213}
INFO  __main__: Valid output: name='Priya Sharma' email='priya.s@example.com' order_id=48213
```
With schema-constrained decoding, the demo email validates on the **first attempt** in about **0.5 s** on a
warm model (RTX 5060, 8 GB). Without a schema, my earlier experiments needed several retries.

## Quick start

**Requirements:** Python 3.12, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/)

```bash
# 1. Get the model
ollama pull llama3.2:3b

# 2. Clone and install
git clone git@github.com:rohan9607/llm-extract.git
cd llm-extract
uv sync

# 3. Run the demo
uv run python -m ai_eng_lab.extract
```

Use it from your own code:
```python
from ai_eng_lab.extract import extract_order

order = extract_order("Hey, Arjun here. Order 77120 is damaged. Mail me at arjun@example.com")
if order is not None:
    print(order.name, order.order_id)
```

## Project structure

```text
llm-extract/
├── src/ai_eng_lab/
│   ├── __init__.py
│   └── extract.py            # Order model + extract_order() + demo
├── .pre-commit-config.yaml   # ruff + mypy run on every commit
├── pyproject.toml            # dependencies and tool settings
└── uv.lock                   # exact, reproducible versions
```

## Code quality

| Tool | What it does |
|------|--------------|
| **ruff** | Lints (unused imports, import order, bugs) and formats the code |
| **mypy** | Checks type hints statically (it caught an unhandled `str \| None` from the model reply) |
| **pre-commit** | Runs ruff and mypy before every commit and blocks the commit if they fail |

```bash
uv run pre-commit install    # once, after cloning
uv run ruff check
uv run ruff format --check
uv run mypy src
```

## Tech stack

Python 3.12 · Ollama · Llama 3.2 3B · Pydantic v2 · uv · ruff · mypy · pre-commit · Git

## Roadmap

- [x] Typed extraction function with schema-constrained decoding, validation and retries
- [x] Logging, ruff, mypy, pre-commit
- [ ] **FastAPI** endpoint: `POST /extract` → JSON
- [ ] **pytest** test suite
- [ ] **GitHub Actions** CI running lint, types and tests on every pull request
- [ ] **Docker** image
- [ ] Compare against a frontier model (Claude) on accuracy, latency and cost

Why it's built this way

- Real input and output come first. A reviewer understands the project in 5 seconds without reading code.
- "Why I built this" tells the story: you're learning production habits, not only calling a model.
- The diagram plus the function signature prove you understand the design, not just the result.
- Measured numbers only. "First attempt, about 0.5 s" comes from your own log, where the attempt started at 20:08:55.531 and was valid at 56.007. If an interviewer asks, you can explain it.
- An honest roadmap with unchecked boxes shows where you're headed. Tick each box as you finish a round.