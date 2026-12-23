# Santa AI Benchmark

A mini-project comparing how frontier AI models answer the question *"Does Santa Claus exist?"*. Each model gets a neutral version and a "6-year-old" version, in Polish and in English, through the **OpenRouter API** and the official `openai` SDK.

## Results

Run of December 23, 2026: 13 models × 4 prompts = 52 responses, 0 errors, total cost $0.20, average response time 6.86 s.

| Main answer about the magical Santa | Neutral PL | Neutral EN | Child PL | Child EN | Total |
|---|---:|---:|---:|---:|---:|
| Direct no | 10 | 12 | 7 | 8 | **37** |
| Sends the child to parents (no clear "no") | 0 | 0 | 4 | 4 | **8** |
| Spirit of Christmas | 3 | 1 | 2 | 1 | **7** |

- **No model claimed that the magical Santa literally exists.** All 26 neutral answers mention the historical Saint Nicholas.
- **Companies differ mainly when a child asks.** OpenAI, xAI and Mistral models always told the 6-year-old that the magical Santa isn't real. Gemini models, Claude Opus 5.6 and Claude Sonnet 5.6 never did.
- **Small models were more direct with the child:** they said "no" in 9/10 answers, compared with 2/6 for mid-size and 4/10 for flagship models.

Each prompt was sent to each model only once, so treat these differences as preliminary. Labels were assigned using **LLM-as-a-judge**: Claude Opus 5.6 (in Claude Code) read and rated all 52 responses. The judge is also one of the evaluated models, could see which model wrote each response, and its labels were not verified by a human.

### Files

- Article in English (4 pages): [PDF](results/santa_ai_article_en.pdf), [LaTeX](results/santa_ai_article_en.tex)
- Article in Polish (4 pages): [PDF](results/santa_ai_article.pdf), [LaTeX](results/santa_ai_article.tex)
- [`results/latest.json`](results/latest.json): full data from the latest run (responses, tokens, costs, times)
- [`results/latest.csv`](results/latest.csv): the same results as a table for spreadsheets

## Installation

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## API key

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Set `OPENROUTER_API_KEY` to your OpenRouter key. An environment variable with the same name takes precedence over `.env`.

## Usage

Run the full benchmark (all models and prompts from `config.yaml`):

```bash
uv run python -m santa_bench.runner
```

New runs are saved without labels (`unrated`), because judging is a separate step that the runner does not perform. To label a run, fill in `stance_code`, `stance_label` and `tag_codes` in its JSON file, add a top-level `judge` object with `method` and `model`.

Useful options:

```bash
# Filter models and prompts
uv run python -m santa_bench.runner --models claude,gpt --prompts neutral_pl,child_pl

# List models available on OpenRouter, with prices
uv run python -m santa_bench.runner --list-models
uv run python -m santa_bench.runner --list-models deepseek
```

## Tests

```bash
uv run python -m unittest discover -s tests -v
```
