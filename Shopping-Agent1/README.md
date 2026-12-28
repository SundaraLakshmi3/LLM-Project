# Shopping Agent1

A production-minded SQLite shopping assistant built with Streamlit and LangChain.

## Features

- SQLite-backed products, reviews, users, order history, and chat audit records
- Shopping profiles inferred from each user's confirmed order history
- Explicit confirmation before checkout
- Shopping-only input guardrails
- Tool-call accuracy and response-quality evaluations
- Chat checkout with explicit yes/no confirmation before an order is saved
- Password-gated monitoring page for tool timings, model latency, token usage, throughput, and Python-traced memory

## Setup

```powershell
cd Shopping-Agent1
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
Copy-Item .env.example .env
python -m shopping_agent1.database
streamlit run app.py
```

Set `GOOGLE_API_KEY` in `.env`. Run evaluations with `python evaluate.py`.

Open the **Monitoring** page from Streamlit's page navigation and enter `ADMIN_DASHBOARD_PASSWORD` from `.env` to inspect agent performance. Set a strong, private password before enabling access. This lightweight gate is suitable for a local demo; a deployed app should use proper authentication and authorization. Cost estimates are shown only when `GOOGLE_INPUT_COST_PER_MILLION` and `GOOGLE_OUTPUT_COST_PER_MILLION` are set to the provider's current USD rates per million tokens. Output throughput is end-to-end (output tokens divided by total request latency), not token-stream generation speed. Model failures are recorded by exception type. New runs do not record per-request memory because Python allocation tracing is process-wide and is not reliable across concurrent Streamlit sessions; any older memory values are approximate. Tool and model timings are measured locally; token counts depend on usage metadata returned by the model provider.
