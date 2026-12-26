# Code map and set-up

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
