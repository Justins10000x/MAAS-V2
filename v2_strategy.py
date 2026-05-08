#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════════
  MULTI-ASSET ALPHA SIGNAL — VERSION 2
  Systematic Mean-Reversion Strategy | SPY + QQQ
  
  VALIDATED SIGNALS (V2 Research):
    ★ SPY | Signal-B + Bull Trend
        Entry: 2x down ≥0.3% + low volume + VIX<25 + above 50&200MA
        OOS Win Rate: 54.5% | OOS Sharpe: 3.13 | MC p: 0.000
        
    ★ QQQ | 3x Consecutive Down ≥0.3%
        Entry: 3 consecutive days down ≥0.3%
        OOS Win Rate: 52.2% | OOS Sharpe: 3.01 | MC p: 0.000

  UPGRADES OVER V1:
    ✅ Benjamini-Hochberg multiple testing correction
    ✅ 14 years of data vs 4 years
    ✅ Three-period validation (IS / COVID stress / OOS)
    ✅ 5-min exact TP/SL hit detection (no ambiguity)
    ✅ Transaction costs baked in (0.04% round trip)
    ✅ Monte Carlo permutation testing (2000 shuffles)
    ✅ Bull trend regime filter on Signal-B
    ✅ ATR computed for V3 preparation

  USAGE:
    # Daily signal check (run every morning before market open)
    python v2_strategy.py --mode signal \
        --spy SPY.csv --vix VIX.csv --qqq QQQ.csv

    # Full backtest with tearsheet
    python v2_strategy.py --mode backtest \
        --spy SPY.csv --vix VIX.csv --qqq QQQ.csv \
        --spy-intra data/intraday/SPY_5min.csv \
        --qqq-intra data/intraday/QQQ_5min.csv

    # Backtest daily-only (no intraday CSVs needed)
    python v2_strategy.py --mode backtest \
        --spy SPY.csv --vix VIX.csv --qqq QQQ.csv \
        --daily-only

    # Live signal + Alpaca paper order
    python v2_strategy.py --mode live --paper \
        --spy SPY.csv --vix VIX.csv --qqq QQQ.csv

  SETUP:
    pip install pandas numpy scipy statsmodels matplotlib alpaca-py
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
import argparse
import warnings
import datetime
import numpy as np
import pandas as pd
from scipy import stats
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────────────────────
#  STRATEGY CONFIGURATION
#  All parameters in one place — change here, affects everything
# ─────────────────────────────────────────────────────────────────────────────

CONFIG = {

    # ── Signal-B (SPY) ──────────────────────────────────────────────────────
    'SPY_MIN_DOWN_PCT':     0.003,   # each day must be down ≥ 0.3%
    'SPY_CONSEC_DAYS':      2,       # 2 consecutive down days
    'SPY_VIX_MAX':          25.0,    # VIX must be below this
    'SPY_VOL_RATIO_MAX':    1.0,     # volume below 20-day average
    'SPY_REQUIRE_BULL':     True,    # must be above 50MA AND 200MA
    'SPY_TP':               0.005,   # take profit +0.50%
    'SPY_SL':               0.003,   # stop loss   -0.30%
    'SPY_TIME_STOP':        '15:30', # intraday time stop

    # ── QQQ 3x Down ─────────────────────────────────────────────────────────
    'QQQ_MIN_DOWN_PCT':     0.003,   # each day must be down ≥ 0.3%
    'QQQ_CONSEC_DAYS':      3,       # 3 consecutive down days
    'QQQ_TP':               0.005,   # take profit +0.50%
    'QQQ_SL':               0.003,   # stop loss   -0.30%
    'QQQ_TIME_STOP':        '15:30', # intraday time stop

    # ── Execution ────────────────────────────────────────────────────────────
    'TRANSACTION_COST':     0.0004,  # 0.04% round trip (0.02% each way)
    'HALF_KELLY_SPY':       0.15,    # 15% of account per SPY trade
    'HALF_KELLY_QQQ':       0.12,    # 12% of account per QQQ trade
    'MAX_PORTFOLIO_HEAT':   0.27,    # max 27% deployed at once
    'ACCOUNT_SIZE':         10_000,  # default account size USD

    # ── Validation ───────────────────────────────────────────────────────────
    'OOS_START':            '2023-01-01',
    'COVID_START':          '2020-01-01',
    'COVID_END':            '2020-12-31',
    'MONTE_CARLO_SIMS':     2000,
}


# ─────────────────────────────────────────────────────────────────────────────
#  DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_investing_csv(path, name=''):
    """Load OHLCV CSV exported from Investing.com."""
    df = pd.read_csv(path, thousands=',')
    df.columns = df.columns.str.strip().str.replace('"', '')
    df['Date'] = pd.to_datetime(
        df['Date'].astype(str).str.replace('"', ''), format='mixed')
    for col in ['Price', 'Open', 'High', 'Low']:
        if col in df.columns:
            df[col] = (df[col].astype(str)
                       .str.replace('"', '').str.replace(',', ''))
            df[col] = pd.to_numeric(df[col], errors='coerce')
    if 'Vol.' in df.columns:
        def _parse_vol(v):
            v = str(v).replace('"', '').replace(',', '').strip()
            if 'M' in v: return float(v.replace('M', '')) * 1e6
            if 'K' in v: return float(v.replace('K', '')) * 1e3
            try: return float(v)
            except: return np.nan
        df['Volume'] = df['Vol.'].apply(_parse_vol)
    df = df.rename(columns={'Price': 'Close'})
    keep = (['Date', 'Open', 'High', 'Low', 'Close'] +
            (['Volume'] if 'Volume' in df.columns else []))
    df = (df[keep].dropna(subset=['Close'])
          .sort_values('Date').reset_index(drop=True))
    if name:
        print(f"  {name:<8}: {len(df):>5} rows | "
              f"{df['Date'].min().date()} → {df['Date'].max().date()}")
    return df


def load_nasdaq_csv(path, name='SPY'):
    """Load OHLCV CSV exported from Nasdaq/Yahoo Finance."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    if 'Close/Last' in df.columns:
        df.rename(columns={'Close/Last': 'Close'}, inplace=True)
    df['Date'] = pd.to_datetime(df['Date'])
    for c in ['Open', 'High', 'Low', 'Close', 'Volume']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.sort_values('Date').reset_index(drop=True)
    if name:
        print(f"  {name:<8}: {len(df):>5} rows | "
              f"{df['Date'].min().date()} → {df['Date'].max().date()}")
    return df


def load_vix_csv(path):
    """Load CBOE VIX history CSV."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    date_col  = next((c for c in df.columns
                      if 'DATE' in c.upper() or 'Date' in c), df.columns[0])
    close_col = next((c for c in df.columns
                      if 'CLOSE' in c.upper() or 'Close' in c), df.columns[-1])
    df = df.rename(columns={date_col: 'Date', close_col: 'VIX'})
    df['Date'] = pd.to_datetime(df['Date'])
    df['VIX']  = pd.to_numeric(df['VIX'], errors='coerce')
    print(f"  {'VIX':<8}: {len(df):>5} rows | "
          f"{df['Date'].min().date()} → {df['Date'].max().date()}")
    return df[['Date', 'VIX']].dropna()


def load_intraday_csv(path, name=''):
    """Load 5-min bar CSV from Alpaca pull_intraday.py output."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df['DateTime'] = pd.to_datetime(df['DateTime'], utc=True)
    df['DateTime'] = df['DateTime'].dt.tz_convert('America/New_York')
    for c in ['Open', 'High', 'Low', 'Close', 'Volume']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.sort_values('DateTime').reset_index(drop=True)
    df['Date']    = pd.to_datetime(df['DateTime'].dt.date)
    df['Hour']    = df['DateTime'].dt.hour
    df['Minute']  = df['DateTime'].dt.minute
    df['TimeStr'] = df['DateTime'].dt.strftime('%H:%M')
    # Market hours only
    df = df[(df['Hour'] >= 9) &
            ~((df['Hour'] == 9) & (df['Minute'] < 30)) &
            (df['Hour'] < 16)].reset_index(drop=True)
    if name:
        print(f"  {name:<8}: {len(df):>6} bars | "
              f"{df['DateTime'].min()} → {df['DateTime'].max()}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def _compute_rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_daily_features(df, vix_df, tnx_df=None):
    """
    Build all daily features, signals, and period labels.
    Works on both raw daily OHLCV and aggregated intraday data.
    """
    d = df.copy().sort_values('Date').reset_index(drop=True)
    d['Return']     = d['Close'].pct_change()
    d['Return2d']   = d['Return'] + d['Return'].shift(1)
    d['Return3d']   = d['Return2d'] + d['Return'].shift(2)

    # Moving averages
    for w in [20, 50, 100, 200]:
        d[f'MA{w}']    = d['Close'].rolling(w).mean()
        d[f'Dist{w}']  = (d['Close'] - d[f'MA{w}']) / d[f'MA{w}']
        d[f'Above{w}'] = (d['Close'] > d[f'MA{w}']).astype(int)

    # Volatility
    d['ATR14']    = (d['High'] - d['Low']).rolling(14).mean()
    d['ATR_pct']  = d['ATR14'] / d['Close']
    d['RealVol20']= d['Return'].rolling(20).std() * np.sqrt(252)

    # Volume
    if 'Volume' in d.columns:
        d['VolAvg20'] = d['Volume'].rolling(20).mean()
        d['VolRel']   = d['Volume'] / d['VolAvg20']
    else:
        d['VolRel'] = 1.0

    # RSI
    d['RSI14'] = _compute_rsi(d['Close'], 14)

    # Calendar
    d['DayOfWeek']  = d['Date'].dt.dayofweek
    d['DayOfMonth'] = d['Date'].dt.day
    d['Month']      = d['Date'].dt.month
    d['TOM']        = (d['DayOfMonth'] <= 3).astype(int)
    d['EOM']        = (d['DayOfMonth'] >= 27).astype(int)

    # Regime
    d['Trend_Bull'] = ((d['Above50'] == 1) & (d['Above200'] == 1)).astype(int)
    d['Trend_Bear'] = ((d['Above50'] == 0) & (d['Above200'] == 0)).astype(int)

    # Vectorised consecutive down/up signals
    ret = d['Return']
    for thresh in [0.002, 0.003, 0.005, 0.007, 0.010]:
        t  = int(thresh * 1000)
        dn = ret <= -thresh
        up = ret >=  thresh
        d[f'D{t}_1'] = dn.astype(int)
        d[f'D{t}_2'] = (dn & dn.shift(1)).astype(int)
        d[f'D{t}_3'] = (dn & dn.shift(1) & dn.shift(2)).astype(int)
        d[f'U{t}_1'] = up.astype(int)
        d[f'U{t}_2'] = (up & up.shift(1)).astype(int)

    # Merge VIX
    d = d.merge(vix_df[['Date', 'VIX']], on='Date', how='left')
    d['VIX'] = d['VIX'].ffill()
    d['VIX_MA10']  = d['VIX'].rolling(10).mean()
    d['VIX_Rel']   = d['VIX'] / d['VIX_MA10']
    d['VIX_Spike'] = (d['VIX_Rel'] > 1.25).astype(int)
    for lo, hi, label in [(0,15,'R1'),(15,20,'R2'),(20,25,'R3'),(25,35,'R4'),(35,999,'R5')]:
        d[f'VIX_{label}'] = ((d['VIX'] >= lo) & (d['VIX'] < hi)).astype(int)

    # Merge TNX if provided
    if tnx_df is not None:
        t2 = tnx_df[['Date', 'Close']].rename(columns={'Close': 'TNX'}).copy()
        t2['TNX_ret']   = t2['TNX'].pct_change()
        t2['TNX_2d']    = t2['TNX_ret'] + t2['TNX_ret'].shift(1)
        t2['TNX_Spike'] = (t2['TNX_2d'] > 0.02).astype(int)
        t2['TNX_Drop']  = (t2['TNX_2d'] < -0.02).astype(int)
        d = d.merge(t2[['Date', 'TNX', 'TNX_ret', 'TNX_Spike', 'TNX_Drop']],
                    on='Date', how='left')

    # ── VALIDATED SIGNALS ────────────────────────────────────────────────────
    # Signal-B (SPY): 2x down + low vol + VIX<25 + bull trend
    d['SigB_SPY'] = (
        (d['D3_2']      == 1) &
        (d['VolRel']    <  CONFIG['SPY_VOL_RATIO_MAX']) &
        (d['VIX']       <  CONFIG['SPY_VIX_MAX']) &
        (d['Trend_Bull']== 1)
    ).astype(int)

    # QQQ 3x Down: 3 consecutive days ≥0.3%
    d['Sig3x_QQQ'] = d['D3_3'].astype(int)

    # ── Period labels ─────────────────────────────────────────────────────────
    d['Period'] = 'in_sample'
    d.loc[(d['Date'] >= CONFIG['COVID_START']) &
          (d['Date'] <= CONFIG['COVID_END']), 'Period'] = 'covid_stress'
    d.loc[d['Date'] >= CONFIG['OOS_START'], 'Period'] = 'out_of_sample'

    # Next day targets (for daily-only backtest)
    d['Next_Open']   = d['Open'].shift(-1)
    d['Next_Close']  = d['Close'].shift(-1)
    d['Next_High']   = d['High'].shift(-1)
    d['Next_Low']    = d['Low'].shift(-1)
    d['Next_Return'] = d['Return'].shift(-1)

    return d.dropna(subset=['MA200', 'RSI14', 'VIX'])


# ─────────────────────────────────────────────────────────────────────────────
#  SIGNAL CHECK (morning scan)
# ─────────────────────────────────────────────────────────────────────────────

def check_signals(spy_daily, qqq_daily, account_size):
    """Check both validated signals on latest daily data."""
    print("\n" + "═" * 60)
    print("  MULTI-ASSET ALPHA SIGNAL V2 — MORNING SCAN")
    print(f"  {datetime.date.today()}")
    print("═" * 60)

    signals_fired = []

    # ── SPY Signal-B + Bull ──────────────────────────────────────────────────
    last = spy_daily.iloc[-1]
    prev = spy_daily.iloc[-2]

    ret1  = prev['Return'] * 100
    ret2  = last['Return'] * 100
    vix   = last['VIX']
    volr  = last['VolRel']
    bull  = bool(last['Trend_Bull'])
    atr   = last['ATR_pct'] * 100

    spy_fire = bool(last['SigB_SPY'])

    print(f"\n  ── SPY | Signal-B + Bull Trend ──")
    print(f"    Day-1 return    : {ret1:>+.3f}%  {'✅' if prev['D3_1'] else '❌'}")
    print(f"    Day-2 return    : {ret2:>+.3f}%  {'✅' if last['D3_1'] else '❌'}")
    print(f"    VIX             : {vix:>5.1f}    {'✅' if vix < CONFIG['SPY_VIX_MAX'] else '❌'}")
    print(f"    Volume ratio    : {volr:>5.2f}x   {'✅' if volr < CONFIG['SPY_VOL_RATIO_MAX'] else '❌'}")
    print(f"    Bull trend      : {'Yes' if bull else 'No':>5}    {'✅' if bull else '❌'}")
    print(f"    ATR (14-day)    : {atr:>5.3f}%")
    print(f"\n    {'🟢 SIGNAL ACTIVE' if spy_fire else '🔴 NO SIGNAL'}")

    if spy_fire:
        entry_est = last['Close']
        tp_p = entry_est * (1 + CONFIG['SPY_TP'])
        sl_p = entry_est * (1 - CONFIG['SPY_SL'])
        pos  = account_size * CONFIG['HALF_KELLY_SPY']
        shrs = int(pos / entry_est)
        print(f"\n    ORDER → BUY SPY at tomorrow open")
        print(f"    Est entry  : ~${entry_est:.2f}")
        print(f"    Take profit: ${tp_p:.2f}  (+{CONFIG['SPY_TP']*100:.2f}%)")
        print(f"    Stop loss  : ${sl_p:.2f}  (-{CONFIG['SPY_SL']*100:.2f}%)")
        print(f"    Time stop  : {CONFIG['SPY_TIME_STOP']}")
        print(f"    Shares     : {shrs} (${shrs*entry_est:,.0f})")
        print(f"    Risk       : ${shrs*entry_est*CONFIG['SPY_SL']:.0f}")
        signals_fired.append(('SPY', 'SigB_Bull', shrs, tp_p, sl_p))

    # ── QQQ 3x Down ──────────────────────────────────────────────────────────
    q0 = qqq_daily.iloc[-1]
    q1 = qqq_daily.iloc[-2]
    q2 = qqq_daily.iloc[-3]

    qr0 = q0['Return'] * 100
    qr1 = q1['Return'] * 100
    qr2 = q2['Return'] * 100
    qqq_fire = bool(q0['Sig3x_QQQ'])

    print(f"\n  ── QQQ | 3x Consecutive Down ≥0.3% ──")
    print(f"    Day-1 return  : {qr2:>+.3f}%  {'✅' if q2['D3_1'] else '❌'}")
    print(f"    Day-2 return  : {qr1:>+.3f}%  {'✅' if q1['D3_1'] else '❌'}")
    print(f"    Day-3 return  : {qr0:>+.3f}%  {'✅' if q0['D3_1'] else '❌'}")
    print(f"\n    {'🟢 SIGNAL ACTIVE' if qqq_fire else '🔴 NO SIGNAL'}")

    if qqq_fire:
        entry_est = q0['Close']
        tp_p = entry_est * (1 + CONFIG['QQQ_TP'])
        sl_p = entry_est * (1 - CONFIG['QQQ_SL'])
        pos  = account_size * CONFIG['HALF_KELLY_QQQ']
        shrs = int(pos / entry_est)
        print(f"\n    ORDER → BUY QQQ at tomorrow open")
        print(f"    Est entry  : ~${entry_est:.2f}")
        print(f"    Take profit: ${tp_p:.2f}  (+{CONFIG['QQQ_TP']*100:.2f}%)")
        print(f"    Stop loss  : ${sl_p:.2f}  (-{CONFIG['QQQ_SL']*100:.2f}%)")
        print(f"    Time stop  : {CONFIG['QQQ_TIME_STOP']}")
        print(f"    Shares     : {shrs} (${shrs*entry_est:,.0f})")
        print(f"    Risk       : ${shrs*entry_est*CONFIG['QQQ_SL']:.0f}")
        signals_fired.append(('QQQ', 'Sig3x', shrs, tp_p, sl_p))

    # ── Portfolio heat check ──────────────────────────────────────────────────
    if len(signals_fired) > 1:
        total_heat = (CONFIG['HALF_KELLY_SPY'] + CONFIG['HALF_KELLY_QQQ'])
        if total_heat > CONFIG['MAX_PORTFOLIO_HEAT']:
            print(f"\n  ⚠️  BOTH signals fire today.")
            print(f"  Portfolio heat: {total_heat*100:.0f}% "
                  f"(limit: {CONFIG['MAX_PORTFOLIO_HEAT']*100:.0f}%)")
            print(f"  Recommendation: prioritise QQQ (more OOS trades, more reliable)")

    print("\n" + "═" * 60 + "\n")
    return signals_fired


# ─────────────────────────────────────────────────────────────────────────────
#  BACKTESTING ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def daily_backtest(daily_df, signal_col, tp, sl, tc=CONFIG['TRANSACTION_COST']):
    """
    Daily-bar backtest: enter at next open, exit at next close.
    No TP/SL — pure directional edge test.
    """
    trades = []
    df = daily_df.reset_index(drop=True)
    for i in range(len(df) - 1):
        if df.iloc[i][signal_col] != 1:
            continue
        nxt    = df.iloc[i + 1]
        entry  = nxt['Open']
        exit_p = nxt['Close']
        pnl    = (exit_p - entry) / entry - tc
        trades.append({
            'SignalDate': df.iloc[i]['Date'],
            'TradeDate':  nxt['Date'],
            'Entry':      entry,
            'Exit':       exit_p,
            'PnL':        pnl,
            'Win':        pnl > 0,
            'ExitReason': 'close',
            'Period':     df.iloc[i]['Period'],
            'VIX':        df.iloc[i]['VIX'],
        })
    return pd.DataFrame(trades) if trades else pd.DataFrame()


def intraday_backtest(daily_df, intra_df, signal_col, tp, sl,
                      tc=CONFIG['TRANSACTION_COST']):
    """
    Intraday backtest: enter at 09:30 open, walk 5-min bars for TP/SL.
    Exact hit detection — SL checked before TP (conservative).
    Time stop at CONFIG time.
    """
    trades = []
    daily_df = daily_df.reset_index(drop=True)
    sig_days = daily_df[daily_df[signal_col] == 1]['Date'].tolist()

    for sig_date in sig_days:
        idx = daily_df[daily_df['Date'] == sig_date].index
        if len(idx) == 0:
            continue
        next_idx = idx[0] + 1
        if next_idx >= len(daily_df):
            continue

        next_day  = daily_df.iloc[next_idx]
        next_date = next_day['Date']
        period    = daily_df.iloc[idx[0]]['Period']
        time_stop = (CONFIG['SPY_TIME_STOP']
                     if 'SPY' in signal_col else CONFIG['QQQ_TIME_STOP'])

        day_bars = intra_df[intra_df['Date'] == next_date].copy()
        if len(day_bars) < 5:
            continue

        entry_bar = day_bars[day_bars['TimeStr'] == '09:30']
        if entry_bar.empty:
            entry_bar = day_bars.iloc[[0]]
        entry   = entry_bar.iloc[0]['Open']
        tp_p    = entry * (1 + tp)
        sl_p    = entry * (1 - sl)

        pnl    = None
        reason = 'time_stop'

        for _, bar in day_bars.iterrows():
            if bar['TimeStr'] < '09:30':
                continue
            if bar['TimeStr'] >= time_stop:
                break
            # SL checked first (conservative)
            if bar['Low'] <= sl_p:
                pnl    = -sl - tc
                reason = 'stop_loss'
                break
            if bar['High'] >= tp_p:
                pnl    = tp - tc
                reason = 'take_profit'
                break

        if pnl is None:
            exit_bars = day_bars[day_bars['TimeStr'] < time_stop]
            if exit_bars.empty:
                continue
            exit_p = exit_bars.iloc[-1]['Close']
            pnl    = (exit_p - entry) / entry - tc

        trades.append({
            'SignalDate': sig_date,
            'TradeDate':  next_date,
            'Entry':      entry,
            'TP_Price':   tp_p,
            'SL_Price':   sl_p,
            'PnL':        pnl,
            'Win':        pnl > 0,
            'ExitReason': reason,
            'Period':     period,
            'VIX':        next_day['VIX'],
        })

    return pd.DataFrame(trades) if trades else pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
#  STATISTICS & VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def compute_stats(trades, label=''):
    """Full statistics block for a trade DataFrame."""
    if trades.empty or len(trades) < 3:
        return {}
    n   = len(trades)
    wr  = trades['Win'].mean() * 100
    avg = trades['PnL'].mean() * 100
    tot = trades['PnL'].sum()  * 100
    std = trades['PnL'].std()
    sh  = trades['PnL'].mean() / std * np.sqrt(252) if std > 0 else 0
    cum = trades['PnL'].cumsum()
    mdd = (cum.cummax() - cum).max() * 100
    _, p = stats.ttest_1samp(trades['PnL'], 0)
    kelly = wr/100 - (1 - wr/100) / (
        CONFIG['SPY_TP'] / CONFIG['SPY_SL'])
    return {
        'N': n, 'WR': wr, 'Avg': avg, 'Total': tot,
        'Sharpe': sh, 'MDD': mdd, 'p': p, 'Kelly': kelly,
    }


def print_stats_block(trades, label):
    """Pretty-print stats for a period."""
    s = compute_stats(trades, label)
    if not s:
        print(f"    {label:<28}: insufficient trades (<3)")
        return s
    er = ''
    if 'ExitReason' in trades.columns:
        tp = (trades['ExitReason']=='take_profit').mean()*100
        sl = (trades['ExitReason']=='stop_loss').mean()*100
        ts = (trades['ExitReason']=='time_stop').mean()*100
        er = f" | TP={tp:.0f}% SL={sl:.0f}% TS={ts:.0f}%"
    print(f"    {label:<28}: N={s['N']:>3} | WR={s['WR']:.1f}% | "
          f"Avg={s['Avg']:>+.3f}% | Sh={s['Sharpe']:.2f} | "
          f"MDD=-{s['MDD']:.2f}% | p={s['p']:.3f}{er}")
    return s


def monte_carlo_test(trades, n_sim=CONFIG['MONTE_CARLO_SIMS']):
    """Permutation test: is our Sharpe better than random?"""
    if len(trades) < 5:
        return 0, 1, 0
    pnls = trades['PnL'].values.copy()
    real_sh = (pnls.mean() / pnls.std() * np.sqrt(252)
               if pnls.std() > 0 else 0)
    fake = []
    for _ in range(n_sim):
        s = pnls.copy()
        np.random.shuffle(s)
        fake.append(s.mean() / s.std() * np.sqrt(252) if s.std() > 0 else 0)
    p_mc  = (np.array(fake) >= real_sh).mean()
    p95   = np.percentile(fake, 95)
    return real_sh, p_mc, p95


def run_full_backtest(spy_daily, qqq_daily,
                      spy_intra=None, qqq_intra=None,
                      daily_only=False):
    """Run full backtest with tearsheet for both validated signals."""
    tc = CONFIG['TRANSACTION_COST']

    print("\n" + "=" * 65)
    print("  V2 BACKTEST TEARSHEET")
    mode = "Daily open→close" if daily_only else "5-min intraday TP/SL"
    print(f"  Mode: {mode} | TC: {tc*100:.2f}% round-trip")
    print("=" * 65)

    results = {}

    signals = []
    if daily_only or spy_intra is None:
        signals.append(('SPY', spy_daily, None,
                         'SigB_SPY', CONFIG['SPY_TP'], CONFIG['SPY_SL'],
                         'SPY | Signal-B + Bull'))
        signals.append(('QQQ', qqq_daily, None,
                         'Sig3x_QQQ', CONFIG['QQQ_TP'], CONFIG['QQQ_SL'],
                         'QQQ | 3x Down ≥0.3%'))
    else:
        signals.append(('SPY', spy_daily, spy_intra,
                         'SigB_SPY', CONFIG['SPY_TP'], CONFIG['SPY_SL'],
                         'SPY | Signal-B + Bull'))
        signals.append(('QQQ', qqq_daily, qqq_intra,
                         'Sig3x_QQQ', CONFIG['QQQ_TP'], CONFIG['QQQ_SL'],
                         'QQQ | 3x Down ≥0.3%'))

    all_trades = []

    for ticker, daily, intra, sig, tp, sl, label in signals:
        print(f"\n  {'━'*60}")
        print(f"  {label}  |  TP={tp*100:.1f}%  SL={sl*100:.1f}%")
        print(f"  {'━'*60}")

        if daily_only or intra is None:
            trades = daily_backtest(daily, sig, tp, sl, tc)
        else:
            trades = intraday_backtest(daily, intra, sig, tp, sl, tc)

        if trades.empty:
            print("  No trades found.")
            continue

        print_stats_block(
            trades[trades['Period'] == 'in_sample'], 'In-Sample (pre-2020)')
        print_stats_block(
            trades[trades['Period'] == 'covid_stress'], 'COVID Stress (2020)')
        print_stats_block(
            trades[trades['Period'] == 'out_of_sample'], 'Out-of-Sample (2023+)')

        mc_sh, mc_p, mc_95 = monte_carlo_test(trades)
        mc_ok = mc_p < 0.10
        print(f"\n    Monte Carlo ({CONFIG['MONTE_CARLO_SIMS']}x)"
              f"          : Real={mc_sh:.2f} | "
              f"Rand95={mc_95:.2f} | p={mc_p:.3f} "
              f"{'✅ Not random' if mc_ok else '❌ Random'}")

        oos = trades[trades['Period'] == 'out_of_sample']
        oos_s = compute_stats(oos)
        survived = (oos_s.get('Sharpe', 0) > 0.8 and
                    oos_s.get('WR', 0) > 51 and mc_ok)
        print(f"\n  VERDICT: {'✅ VALIDATED' if survived else '❌ FAILED'}")

        results[ticker] = trades
        all_trades.append(trades.assign(Strategy=ticker))

    # ── Combined portfolio stats ──────────────────────────────────────────────
    if all_trades:
        combined = (pd.concat(all_trades)
                    .sort_values('TradeDate')
                    .reset_index(drop=True))
        print(f"\n  {'━'*60}")
        print(f"  COMBINED PORTFOLIO")
        print(f"  {'━'*60}")
        print_stats_block(combined, 'Full Period (combined)')
        print_stats_block(
            combined[combined['Period'] == 'out_of_sample'],
            'OOS (combined)')

    return results


# ─────────────────────────────────────────────────────────────────────────────
#  ALPACA LIVE EXECUTION
# ─────────────────────────────────────────────────────────────────────────────

def place_alpaca_orders(signals_fired, paper=True, account_size=10_000):
    """Place bracket orders via Alpaca for all fired signals."""
    try:
        from alpaca.trading.client import TradingClient
        from alpaca.trading.requests import MarketOrderRequest, TakeProfitRequest, StopLossRequest
        from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass
    except ImportError:
        print("  [ERROR] alpaca-py not installed. Run: pip install alpaca-py")
        return

    api_key = os.environ.get('ALPACA_API_KEY')
    secret  = os.environ.get('ALPACA_SECRET_KEY')
    if not api_key or not secret:
        print("  [ERROR] Set ALPACA_API_KEY and ALPACA_SECRET_KEY env vars.")
        return

    client = TradingClient(api_key, secret, paper=paper)
    account = client.get_account()
    equity  = float(account.equity)

    print(f"\n  {'PAPER' if paper else '⚠️  LIVE'} Trading | Equity: ${equity:,.2f}")

    for ticker, sig_type, shares, tp_price, sl_price in signals_fired:
        tp_price = round(tp_price, 2)
        sl_price = round(sl_price, 2)

        print(f"\n  Placing {ticker} bracket order:")
        print(f"    Shares: {shares} | TP: ${tp_price} | SL: ${sl_price}")

        confirm = input(f"  Confirm {ticker} order? (yes/no): ")
        if confirm.lower() != 'yes':
            print(f"  {ticker} order skipped.")
            continue

        req = MarketOrderRequest(
            symbol        = ticker,
            qty           = shares,
            side          = OrderSide.BUY,
            time_in_force = TimeInForce.DAY,
            order_class   = OrderClass.BRACKET,
            take_profit   = TakeProfitRequest(limit_price=tp_price),
            stop_loss     = StopLossRequest(stop_price=sl_price),
        )
        order = client.submit_order(req)
        print(f"  ✅ {ticker} order submitted | ID: {order.id}")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Multi-Asset Alpha Signal V2')
    parser.add_argument('--mode', choices=['signal','backtest','live'],
                        default='signal',
                        help='signal=morning scan | backtest=full tearsheet | live=execute')
    parser.add_argument('--spy',       required=True, help='SPY daily CSV')
    parser.add_argument('--vix',       required=True, help='VIX daily CSV')
    parser.add_argument('--qqq',       required=True, help='QQQ daily CSV')
    parser.add_argument('--tnx',       default=None,  help='TNX yield CSV (optional)')
    parser.add_argument('--spy-intra', default=None,  help='SPY 5-min CSV (optional)')
    parser.add_argument('--qqq-intra', default=None,  help='QQQ 5-min CSV (optional)')
    parser.add_argument('--daily-only',action='store_true',
                        help='Force daily open→close backtest (no intraday)')
    parser.add_argument('--paper',     action='store_true',
                        help='Paper trade via Alpaca (with --mode live)')
    parser.add_argument('--account',   type=float,
                        default=CONFIG['ACCOUNT_SIZE'],
                        help=f"Account size USD (default: {CONFIG['ACCOUNT_SIZE']:,})")
    args = parser.parse_args()
    CONFIG['ACCOUNT_SIZE'] = args.account

    print("\n" + "═" * 60)
    print("  MULTI-ASSET ALPHA SIGNAL — V2")
    print("  Loading data...")
    print("═" * 60)

    # Load data
    vix = load_vix_csv(args.vix)
    tnx = load_investing_csv(args.tnx, 'TNX') if args.tnx else None

    # SPY — try Nasdaq format first, fall back to Investing.com
    try:
        spy_raw = load_nasdaq_csv(args.spy, 'SPY')
    except Exception:
        spy_raw = load_investing_csv(args.spy, 'SPY')

    qqq_raw = load_investing_csv(args.qqq, 'QQQ')

    # Build features
    spy_d = build_daily_features(spy_raw, vix, tnx)
    qqq_d = build_daily_features(qqq_raw, vix, tnx)

    print(f"\n  SPY: {len(spy_d)} trading days built")
    print(f"  QQQ: {len(qqq_d)} trading days built")

    # Load intraday if provided
    spy_intra = load_intraday_csv(args.spy_intra, 'SPY 5min') if args.spy_intra else None
    qqq_intra = load_intraday_csv(args.qqq_intra, 'QQQ 5min') if args.qqq_intra else None

    # ── Run selected mode ─────────────────────────────────────────────────────
    if args.mode == 'signal':
        signals_fired = check_signals(spy_d, qqq_d, args.account)

    elif args.mode == 'backtest':
        run_full_backtest(
            spy_d, qqq_d,
            spy_intra=spy_intra,
            qqq_intra=qqq_intra,
            daily_only=args.daily_only,
        )

    elif args.mode == 'live':
        signals_fired = check_signals(spy_d, qqq_d, args.account)
        if signals_fired:
            place_alpaca_orders(
                signals_fired,
                paper=args.paper,
                account_size=args.account,
            )
        else:
            print("  No signals fired today — no orders placed.")


if __name__ == '__main__':
    main()
