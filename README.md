# AI Evaluation Pipeline

A small, readable pipeline that benchmarks multiple LLMs (Gemini + two
Llama sizes via Groq) against the same set of questions, scores each
answer on accuracy / faithfulness / hallucination risk / latency / cost,
and shows the results in a dashboard.

This mirrors the "Build an AI Evaluation Pipeline" project: upload a
benchmark dataset → run it through several models → capture outputs →
evaluate → store results → visualize.

## How it's organized

```
config.py          - API keys + the list of models to test
model_clients.py    - thin wrappers so every provider is called the same way
metrics.py          - scoring: free word-overlap check + LLM-as-judge
pipeline.py         - runs the whole benchmark, saves results.csv
dashboard.py        - Streamlit dashboard that reads results.csv
sample_dataset.csv  - example questions to get you started
```

Nothing here is hidden magic - each file does one job, and `pipeline.py`
just wires them together in order.

## 1. Get free API keys

- **Gemini**: https://aistudio.google.com/app/apikey (free tier, no card needed)
- **Groq**: https://console.groq.com/keys (free tier, hosts Llama models very fast)

Groq is used for both Llama models in this project (`llama-3.3-70b-versatile`
and `llama-3.1-8b-instant`) since Groq is currently the easiest way to
call Llama for free. If you later get a paid OpenAI or Anthropic key, you
can add "GPT" or "Claude" as a fourth/fifth model - see the "Adding another
model" section below.

## 2. Install

```bash
python -m venv venv
venv/Scripts/activate
pip install -r requirements.txt
```

Copy the example env file and fill in your real keys:

```bash
cp .env.example .env
# then edit .env and paste your keys in
```

## 3. Run the benchmark

```bash
python pipeline.py
```

This loops over every row in `sample_dataset.csv`, sends the question to
every model in `config.py`, scores each answer, and writes everything to
`results.csv`. You'll also see a summary table printed to the console.

Feel free to edit `sample_dataset.csv` or swap in your own questions -
just keep the same four columns: `id, question, context, expected_answer`.

## 4. View the dashboard

```bash
streamlit run dashboard.py
```

This opens a browser tab showing bar charts for accuracy, faithfulness,
hallucination risk, and latency per model, plus the full raw results
table and a cost summary.

## How scoring works

Each answer gets two scores, stored side by side so you can compare them:

- **`word_overlap_score`** - a free, instant check: what fraction of the
  expected answer's words appear in the model's answer. Useful as a
  sanity check, but it can miss a correct answer phrased differently.
- **`accuracy` / `faithfulness` / `hallucination_risk`** - a second model
  (the "judge") reads the question, context, expected answer, and the
  model's answer, then rates it 1-5 on each dimension. This is the
  "LLM-as-judge" pattern used in most real eval pipelines, since it
  scales far better than manual human grading.

`latency_seconds` is measured directly around each API call.
`estimated_cost_usd` multiplies token usage by a per-model rate in
`pipeline.py` - currently 0 for all three models since they're on free
tiers, but the dict is there so switching to a paid model is a one-line change.

## Adding another model (e.g. real GPT or Claude)

1. Write a `call_openai()` (or `call_anthropic()`) function in
   `model_clients.py` with the same signature as `call_gemini` /
   `call_groq` - it should return a `ModelResponse`.
2. Add it to `PROVIDER_FUNCTIONS` in the same file.
3. Add an entry to `MODELS_TO_TEST` in `config.py`.

That's it - `pipeline.py`, `metrics.py`, and `dashboard.py` don't need
any changes, since they only ever go through the shared `call_model()`
entry point.

## Notes on free-tier limits

Both Gemini and Groq's free tiers have rate limits (requests per minute
and per day). `pipeline.py` sleeps for 1 second between calls to stay
comfortably under most of those limits - if you hit a rate-limit error
anyway, just increase `SECONDS_BETWEEN_CALLS` in `pipeline.py`, or run
the benchmark on a smaller dataset.
# LLM-Evaluator
