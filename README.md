# LOBformer: a transformer that reads Polymarket's order book

**[Read the full paper (PDF, 12 pages)](docs/LOBformer.pdf)**

**This project asks two questions:**

1. Can a transformer infer any signal from limit order book data?
2. How good are AI models at quantitative trading research? Claude, an AI model, wrote the code and ran the studies here under the author's direction, on 25 and 26 December 2026.
   The yardstick is the author's own [final-year project at Oxford](#how-good-is-ai-at-this-kind-of-research), which took six months.

We tested the first on Polymarket, which runs a new market every five minutes on whether Bitcoin will end higher or lower than it started.
LOBformer is a small transformer inspired by [DeepLOB](https://arxiv.org/abs/1808.03668). It tries to spot when the price of "Up" is about to jump.

> **The answer to the first, so far: yes, there is a signal, but we have not shown it makes money.**
>
> - **Signal:** on 21 unseen days it predicted the direction of 30-second moves better than chance (p = 0.0001). When the price did move by more than 10c, it leaned the right way 59% of the time. That signal was strong up to 13 December and no longer clear afterwards.
> - **Money:** in 24 hours of paper trading it made +$231 on 102 trades. Random traders did as well 14% to 28% of the time, against a pass mark of 1%.
> - **Not from the book alone:** the model also sees Bitcoin's price and recent trades, and part of the signal came from Binance moving first.
>
> No real orders were ever sent. This is research, not financial advice.

## How the model works

<img src="docs/model.png" alt="Four steps: 100 order book snapshots, one token each plus a context token, six transformer layers, then the chance of a fall, flat or rise" width="600">

*The heat strip and attention weights are drawn for illustration.*

- **Input.** The 10 best buy and sell prices and their sizes, plus trades on Binance and Polymarket. The context token holds seven numbers about right now, such as the time left and how far Bitcoin is from its opening price.
- **Output.** The chance that "Up" moves by more than 10c in the next 30 seconds, each way.
- **Size.** 1.2 million parameters, 6 layers, 8 attention heads. Trained on 97 days of markets (14 August to 18 November 2026).

### What changed from DeepLOB

<img src="docs/deeplob_vs_transformer.png" alt="DeepLOB uses convolutions, an inception block and an LSTM. LOBformer uses a linear embedding, positions and six transformer layers" width="600">

DeepLOB reads the book with convolutions and an LSTM. In LOBformer, attention replaces both, so any moment can be compared with any other directly.
On 21 unseen days it had a slightly lower 30-second loss than our DeepLOB-style version with the book and context but no trade data (0.881 against 0.886).

## From signal to trade

1. Every half second, take the signal: chance of a rise minus chance of a fall.
2. If it is strong enough, buy "Up" (positive) or "Down" (negative). The bar is 0.3 for a side under 70c, 0.5 from 70c to 85c and 0.7 above that.
3. Stake about $40, once per market, and hold until the market settles at $1 or $0.

Fills are simulated 0.3 seconds after the signal, at the prices then on offer, with Polymarket's fee. Exact rules: [`live/README.md`](live/README.md).

## Results in live paper trading

25 to 26 December 2026, live prices, simulated orders:

| Trades | Won | Profit after fees | Return on money staked |
|---|---|---|---|
| 102 | 72% | +$231 | +5.3% |

<img src="research/charts/paper_running_profit.png" alt="Running profit of the model over 102 trades, inside the band that covers nine in ten random traders" width="600">

**Is that skill or luck?** We compared it with 50,000 random traders. Each buys whichever side the market already favours, at random
moments in the same real markets, with the same stake and fees. The first chart has them buy in the final minute, the second in the final two minutes,
which is when most of the model's trades happen. The grey band above uses the final two minutes too.

<img src="research/charts/paper_vs_random_favourite_full_run.png" alt="The model's +$231 against the spread of random traders: they do as well 14% of the time in the final minute and 28% in the final two minutes" width="600">

The model beat the average random trader, but well within the range of luck. Its first 55 trades made $280 and the last 47 lost $49.

**On past data the picture is also mixed.** Over 3 to 23 December, with an earlier trading rule, the model called direction better than chance but made only
+$345 on 3,370 trades, which is not significant (p = 42%). It earned $3,054 up to 13 December and lost $2,709 after, when the market's spread
narrowed and quotes became faster.

**What the numbers leave out.** One day is a small sample. The 14 trades made under earlier rules that evening lost $102 and are not counted above.
Simulated fills assume every share on offer is ours, and only real orders can test that.

## How good is AI at this kind of research?

The author's final-year report at Oxford, dated 2020, asked a similar question of a different market. Side by side:

| | Oxford project | LOBformer |
|---|---|---|
| **Question** | Can an LSTM find trends in prices and trade them? | Can a transformer find a signal in order books? |
| **Data** | Daily share prices, half-hour currency prices | Order books and trades, 132 days of 5-minute markets |
| **Model** | Two-layer LSTM, then portfolio optimisation | Transformer, 1.2 million parameters |
| **Costs in the test** | Trading fees ignored | Spread, fee, depth and delay charged |
| **Main result** | +201% over 3,000 trading days, p = 0.0004 | Direction p = 0.0001, profit p = 0.42 |
| **Time** | Six months | Under 6 hours to the main test, about 30 with the live run |

- **Speed is the clear difference.** The AI went from first request to a tested model in an afternoon.
- **The results can't be ranked.** The markets differ and the tests were not equally strict, so the p-values don't compare.
- **It was not the AI alone.** The author chose the question, the larger price moves to aim for, the transformer and the random-favourite benchmark.

## Explore the code

| Folder | What it is |
|---|---|
| [`live/`](live/README.md) | The paper trader, its web pages and the exact strategy |
| [`research/`](research/README.md) | Every study, result and chart, including the ideas that failed |
| `pmlob/` | Shared code: data, model, training, significance tests |
| [`docs/LOBformer.pdf`](docs/LOBformer.pdf) | The research paper; its LaTeX source is in [`docs/paper/`](docs/paper/lobformer.tex) |
| [`docs/SETUP.md`](docs/SETUP.md) | Code map and how to run it |

**Data.** Order books come from [PMData](https://pmdata.dev) (its [free sample](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data) is CC BY 4.0)
and Bitcoin trades from Binance. The paid archive is not included here, only charts and statistics made from it.

**Reference.** Zhang, Zohren and Roberts, *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books*, [arXiv:1808.03668](https://arxiv.org/abs/1808.03668).
