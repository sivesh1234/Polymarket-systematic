"""PMData's paid archive (api.pmdata.dev): one ZIP of per-market files for each day of Bitcoin 5-minute markets."""
from __future__ import annotations

import io
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from .book import COLUMNS
from .flow import flow_arrays
from .prep import assemble, feeds_for

API = "https://api.pmdata.dev/v1"


def download(path: str, dest: Path, key: str) -> bool:
    """Fetch one file; False if the archive does not have it."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    import requests
    for attempt in range(4):
        try:
            with requests.get(API + path, headers={"api_key": key}, stream=True, timeout=600) as r:
                if r.status_code == 404:
                    return False
                r.raise_for_status()
                with open(dest, "wb") as f:
                    shutil.copyfileobj(r.raw, f, 1 << 20)
            return True
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def fetch_day(day: str, tmp: Path, key: str, coin: str = "btc") -> None:
    date = day.replace("-", "/")
    for kind in ("l2", "trades"):
        if not download(f"/polymarket/{kind}/{date}/{coin}-5m.zip", tmp / f"{kind}.zip", key):
            raise FileNotFoundError(f"no {kind} bundle for {day}")
    for k in (-1, 0, 1):
        d = str(np.datetime64(day) + k)
        for table, name in (("chainlink_streams", "streams"), ("chainlink_streams_twap60s", "streams_twap60s")):
            download(f"/chainlink/{name}/{d.replace('-', '/')}/{coin.upper()}USD.parquet", tmp / table / f"date={d}" / f"{coin.upper()}USD.parquet", key)


def prepare_bundle(tmp: Path, day: str, coin: str = "btc", qty_scale: float = 1.0) -> dict[str, np.ndarray]:
    """Book samples, outcomes and the Binance and trade inputs for one day, in ``prepare_day``'s format plus ``flow``."""
    first = int(np.datetime64(day, "s").astype(np.int64))
    markets = [(f"{coin}-updown-5m-{first + 300 * k}", (first + 300 * k) * 1_000_000) for k in range(288)]
    won = np.full(len(markets), -1, np.int8)
    with zipfile.ZipFile(tmp / "l2.zip") as z:
        names = set(z.namelist())

        def load(i, slug):
            if slug + ".parquet" not in names:
                return None
            d = pl.read_parquet(io.BytesIO(z.read(slug + ".parquet")), columns=COLUMNS + ["winning_outcome"])
            result = d["winning_outcome"].drop_nulls()
            if len(result) and result[0] in ("yes", "no"):
                won[i] = result[0] == "yes"
            return d.sort("local_timestamp", maintain_order=True).select(COLUMNS)

        out = assemble(feeds_for(tmp, day, coin.upper() + "USD"), markets, load)
    with zipfile.ZipFile(tmp / "trades.zip") as z:
        cols = ["market_slug", "local_timestamp", "outcome", "side", "size"]
        trades = pl.concat([pl.read_parquet(io.BytesIO(z.read(n)), columns=cols) for n in z.namelist()])
    return {**out, "won": won, "flow": flow_arrays(day, markets, trades, symbol=coin.upper() + "USDT", qty_scale=qty_scale), "files": np.array(len(names))}
