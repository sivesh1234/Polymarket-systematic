# Polymarket Bitcoin Up/Down, 5-minute markets: model, paper strategy, research

A transformer reads Polymarket's live order book and Binance trades and predicts large short-term moves in the Up price.
A paper strategy trades that signal on live data (no real orders). Everything that was tried on the way is kept as a research archive.

**Status on 26 December 2026: promising, not proven.** The 24-hour live paper run made +$231 on 102 trades with the
current rule, but the last 47 lost $49. After the first 55, luck alone did as well about 7% of the time, against a pass mark
of 1%; that test has not been re-run on the full log. Read `live/README.md` before putting money on it.

| Folder | What it is | Start here |
|---|---|---|
| `live/` | The live paper simulation, its web pages and the **strategy with deployment instructions** | `live/README.md` |
| `research/` | Every study, result file and chart, including the ideas that failed | `research/README.md` |
| `pmlob/` | The shared Python package used by both (data, model, training, tests of significance, live inputs) | module list below |
| `tests/` | Unit tests on made-up data: `python -m pytest tests -q` from this folder | |

## The shared package `pmlob/`

Used by the live strategy: `config.py` (every setting), `book.py` and `prep.py` (10-level book every 100 ms), `data.py`
(inputs and labels), `flow.py` (Binance and Polymarket trade inputs), `model.py` (the networks), `live.py` (the same inputs
built event by event from live feeds, and simulated fills), `evaluate.py` (fills and fees).

Research only: `train.py`, `tune.py`, `pmdata.py` (history download), `exits.py` (exit, entry and threshold rules),
`resting.py` (resting order simulation), `lean.py` (the "is the price wrong" model, which failed).

## Set-up

- Python 3.12, `pip install modal torch numpy polars numba pytest` (behind a proxy: `modal[api-proxy-support]`). `modal token new` to sign in.
- Modal objects, all in one workspace: Volume `polymarket-lob` (prepared days in `hist/`, trained runs in `runs/`),
  Dicts `pmlob-paper` (paper trader state and trade log), `pmlob-metrics` and `pmlob-tune` (training charts),
  Secret `pmdata` with entry `PMDATA_API_KEY` (only needed to download history; never put the key in a file).
- Run `live/` commands from `live/` and `research/` commands from `research/`. Both find `pmlob/` one folder up.
