\# Stock Price Analyser



A Python command-line tool that pulls historical stock price data from Yahoo Finance, performs technical analysis with pandas, and displays a summary report with charts.



\## Features



\- Fetches live historical OHLCV data via `yfinance`

\- Calculates key technical indicators: SMA 20/50, EMA 12, daily returns, annualised volatility

\- Prints a colour-coded terminal summary report per ticker

\- Simple bullish/bearish signal based on SMA crossover

\- Price chart with moving averages and daily returns panel

\- Normalised comparison chart for multiple tickers

\- CLI interface — no source code editing required

\- Test suite with 20+ unit tests using synthetic data (no live network calls)



\## Tech Stack



\- \*\*yfinance\*\* — live market data

\- \*\*pandas\*\* — data manipulation and indicator calculations

\- \*\*matplotlib\*\* — charting

\- \*\*numpy\*\* — numerical operations

\- \*\*pytest\*\* — unit tests



\## Installation



\*\*1. Clone the repo\*\*

```bash

git clone https://github.com/zaratul774/stock-price-analyser

cd stock-price-analyser

```



\*\*2. Create a virtual environment\*\*

```bash

python -m venv venv

source venv/bin/activate  # Windows: venv\\Scripts\\activate

```



\*\*3. Install dependencies\*\*

```bash

pip install -r requirements.txt

```



\## Usage



\*\*Analyse a single ticker\*\*

```bash

python analyser.py --tickers AAPL

```



\*\*Analyse multiple tickers\*\*

```bash

python analyser.py --tickers AAPL TSLA MSFT

```



\*\*Change time period\*\*

```bash

python analyser.py --tickers NVDA --period 6mo

```

Valid periods: `1mo`, `3mo`, `6mo`, `1y`, `2y`, `5y`



\*\*Compare multiple tickers on a normalised chart\*\*

```bash

python analyser.py --tickers AAPL TSLA MSFT --period 1y --compare

```



\*\*Print summary only, no charts\*\*

```bash

python analyser.py --tickers AAPL --no-charts

```



\## Example Output



```

──────────────────────────────────────────────────

&nbsp; AAPL — Price Analysis Report

&nbsp; 2024-03-13 to 2025-03-13 (252 trading days)

──────────────────────────────────────────────────

&nbsp; Current Price  : $198.15

&nbsp; Period High    : $237.23

&nbsp; Period Low     : $164.08

&nbsp; Total Return   : ▲ 12.4%

──────────────────────────────────────────────────

&nbsp; Avg Daily Return : 0.0521%

&nbsp; Best Day         : +7.12%

&nbsp; Worst Day        : -6.43%

&nbsp; Volatility (ann) : 24.3%

──────────────────────────────────────────────────

&nbsp; SMA 20  : $195.40

&nbsp; SMA 50  : $191.80

&nbsp; Signal  :  BULLISH — SMA20 above SMA50

──────────────────────────────────────────────────

```



\## Running Tests



```bash

pytest tests/ -v

```



\## Technical Indicators



| Indicator | Description |

|-----------|-------------|

| SMA 20 | 20-day simple moving average |

| SMA 50 | 50-day simple moving average |

| EMA 12 | 12-day exponential moving average |

| Daily Return | Day-over-day percentage change |

| Volatility (ann) | 20-day rolling std deviation annualised |



\## Project Structure



```

stock-price-analyser/

├── analyser.py          # Main analysis script and CLI

├── requirements.txt     # Dependencies

├── tests/

│   ├── \_\_init\_\_.py

│   └── test\_analyser.py # Unit tests with synthetic data

└── README.md

```



\## License



MIT

