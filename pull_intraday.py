#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════
  ALPACA INTRADAY DATA PULLER
  Pulls 5-minute bars for SPY, QQQ, IWM from Alpaca
  Reads API keys from environment — never hardcoded
═══════════════════════════════════════════════════════════════

  SETUP (one time):
    pip install alpaca-py pandas

  USAGE:
    python pull_intraday.py                    # pull all tickers
    python pull_intraday.py --ticker SPY       # single ticker
    python pull_intraday.py --bars 15          # 15-min bars
    python pull_intraday.py --years 3          # last 3 years only
"""

import os
import argparse
import datetime
import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────
TICKERS      = ['SPY', 'QQQ', 'IWM']
BAR_MINUTES  = 5
YEARS_BACK   = 9
OUTPUT_DIR   = 'data/intraday'


def get_keys():
    key    = os.environ.get('ALPACA_API_KEY')
    secret = os.environ.get('ALPACA_SECRET_KEY')
    if not key or not secret:
        print("\n  [ERROR] API keys not found in environment.")
        print("  Run these in Terminal first:")
        print('  echo \'export ALPACA_API_KEY="your_key"\' >> ~/.zprofile')
        print('  echo \'export ALPACA_SECRET_KEY="your_secret"\' >> ~/.zprofile')
        print('  source ~/.zprofile\n')
        raise SystemExit(1)
    return key, secret


def pull_bars(client, ticker, bar_minutes, years_back):
    end   = datetime.datetime.now(datetime.timezone.utc)
    start = end - datetime.timedelta(days=365 * years_back)

    print(f"\n  Pulling {ticker} {bar_minutes}-min bars...")
    print(f"  Range: {start.date()} → {end.date()}")

    tf = TimeFrame(bar_minutes, TimeFrameUnit.Minute)

    request = StockBarsRequest(
        symbol_or_symbols = ticker,
        timeframe          = tf,
        start              = start,
        end                = end,
        feed               = 'iex',       # free tier feed
    )

    bars = client.get_stock_bars(request).df

    if bars.empty:
        print(f"  [WARNING] No data returned for {ticker}")
        return pd.DataFrame()

    # Clean up multi-index if present
    if isinstance(bars.index, pd.MultiIndex):
        bars = bars.reset_index()
        bars = bars[bars['symbol'] == ticker].drop(columns=['symbol'])
    else:
        bars = bars.reset_index()

    bars = bars.rename(columns={
        'timestamp': 'DateTime',
        'open':      'Open',
        'high':      'High',
        'low':       'Low',
        'close':     'Close',
        'volume':    'Volume',
        'trade_count': 'Trades',
        'vwap':      'VWAP',
    })

    bars['DateTime'] = pd.to_datetime(bars['DateTime'])
    bars = bars.sort_values('DateTime').reset_index(drop=True)

    print(f"  ✅ {len(bars):,} bars pulled "
          f"| {bars['DateTime'].min()} → {bars['DateTime'].max()}")

    return bars


def main():
    parser = argparse.ArgumentParser(description='Alpaca Intraday Data Puller')
    parser.add_argument('--ticker', type=str, default=None,
                        help='Single ticker (default: all)')
    parser.add_argument('--bars',  type=int, default=BAR_MINUTES,
                        help='Bar size in minutes (default: 5)')
    parser.add_argument('--years', type=int, default=YEARS_BACK,
                        help='Years of history (default: 5)')
    parser.add_argument('--output', type=str, default=OUTPUT_DIR,
                        help='Output directory')
    args = parser.parse_args()

    tickers = [args.ticker.upper()] if args.ticker else TICKERS

    print("\n" + "=" * 56)
    print("  ALPACA INTRADAY DATA PULLER")
    print(f"  Tickers : {', '.join(tickers)}")
    print(f"  Bar size: {args.bars} minutes")
    print(f"  History : {args.years} years")
    print(f"  Output  : {args.output}/")
    print("=" * 56)

    # Connect
    key, secret = get_keys()
    client = StockHistoricalDataClient(key, secret)
    print("\n  ✅ Connected to Alpaca")

    os.makedirs(args.output, exist_ok=True)

    results = {}
    for ticker in tickers:
        bars = pull_bars(client, ticker, args.bars, args.years)
        if bars.empty:
            continue

        # Save to CSV
        fname = f"{args.output}/{ticker}_{args.bars}min.csv"
        bars.to_csv(fname, index=False)
        print(f"  Saved → {fname}")
        results[ticker] = bars

    print(f"\n  Done. {len(results)}/{len(tickers)} tickers saved.")
    print(f"  Files in: {args.output}/\n")

    return results


if __name__ == '__main__':
    main()
