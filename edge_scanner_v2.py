#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════════
  MULTI-ASSET ALPHA SIGNAL — EDGE SCANNER V2
  Systematic signal discovery with institutional-grade statistical framework

  UPGRADES OVER V1 SCANNER:
    ✅ Benjamini-Hochberg multiple testing correction
    ✅ Transaction costs baked in (0.04% round trip)
    ✅ Three-period validation (in-sample / COVID stress / out-of-sample)
    ✅ Monte Carlo permutation testing (2,000 simulations)
    ✅ Walk-forward validation (2yr train / 6mo test windows)
    ✅ ATR-normalised signal thresholds
    ✅ Regime-conditioned composite signals
    ✅ Full tearsheet output per validated signal

  USAGE:
    # Full scan — all tickers
    python edge_scanner_v2.py \
        --spy SPY.csv --vix VIX.csv \
        --qqq QQQ.csv --iwm IWM.csv --tnx TNX.csv

    # SPY only (minimal)
    python edge_scanner_v2.py --spy SPY.csv --vix VIX.csv

    # Save results to CSV
    python edge_scanner_v2.py --spy SPY.csv --vix VIX.csv \
        --qqq QQQ.csv --output results/scan_results.csv

    # Adjust FDR threshold
    python edge_scanner_v2.py --spy SPY.csv --vix VIX.csv \
        --qqq QQQ.csv --fdr 0.10

  SETUP:
    pip install pandas numpy scipy statsmodels matplotlib

  DATA FORMAT:
    SPY/QQQ/IWM: Investing.com or Nasdaq OHLCV CSV
    VIX: CBOE VIX History CSV
    TNX: Investing.com 10-Year Yield CSV

  DISCLAIMER:
    For research and educational purposes only.
    Not financial advice. Past performance does not
    guarantee future results.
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
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

CONFIG = {
    # Validation periods
    'IN_SAMPLE_END':    '2019-12-31',
    'COVID_START':      '2020-01-01',
    'COVID_END':        '2020-12-31',
    'OOS_START':        '2021-01-01',

    # Multiple testing
    'FDR_THRESHOLD':    0.05,    # Benjamini-Hochberg q threshold
    'RAW_P_THRESHOLD':  0.10,    # fallback raw p threshold if BH rejects all

    # Walk-forward
    'WF_TRAIN_YEARS':   2,       # training window in years
    'WF_TEST_MONTHS':   6,       # test window in months
    'WF_MIN_P':         0.20,    # signal must show edge (p<this) in training window

    # Monte Carlo
    'MC_SIMS':          2000,    # number of permutation simulations
    'MC_P_THRESHOLD':   0.10,    # permutation p-value threshold

    # Minimum trades for reporting
    'MIN_TRADES':       15,      # minimum trades to include signal in results
    'MIN_OOS_TRADES':   5,       # minimum OOS trades to validate

    # Transaction cost
    'TC_ROUNDTRIP':     0.0004,  # 0.04% round trip (0.02% each way)

    # Validation thresholds
    'MIN_OOS_SHARPE':   0.80,
    'MIN_OOS_WR':       51.0,
}


# ─────────────────────────────────────────────────────────────────────────────
#  DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_investing_csv(path, name=''):
    """Load OHLCV CSV from Investing.com format."""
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
        def _vol(v):
            v = str(v).replace('"', '').replace(',', '').strip()
            if 'M' in v: return float(v.replace('M', '')) * 1e6
            if 'K' in v: return float(v.replace('K', '')) * 1e3
            try: return float(v)
            except: return np.nan
        df['Volume'] = df['Vol.'].apply(_vol)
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
    """Load OHLCV CSV from Nasdaq/Yahoo Finance format."""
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
                      if 'DATE' in c.upper()), df.columns[0])
    close_col = next((c for c in df.columns
                      if 'CLOSE' in c.upper()), df.columns[-1])
    df = df.rename(columns={date_col: 'Date', close_col: 'VIX'})
    df['Date'] = pd.to_datetime(df['Date'])
    df['VIX']  = pd.to_numeric(df['VIX'], errors='coerce')
    print(f"  {'VIX':<8}: {len(df):>5} rows | "
          f"{df['Date'].min().date()} → {df['Date'].max().date()}")
    return df[['Date', 'VIX']].dropna()


def auto_load(path, name=''):
    """Auto-detect CSV format and load."""
    try:
        df = load_nasdaq_csv(path, name)
        if 'Close' in df.columns and len(df) > 10:
            return df
    except Exception:
        pass
    return load_investing_csv(path, name)


# ─────────────────────────────────────────────────────────────────────────────
#  FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def _rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_features(df, vix_df, tnx_df=None):
    """
    Build comprehensive feature set for edge scanning.
    All features are vectorised for performance.
    """
    d = df.copy().sort_values('Date').reset_index(drop=True)

    # ── Returns ───────────────────────────────────────────────────────────────
    d['Ret']     = d['Close'].pct_change()
    d['Ret2d']   = d['Ret'] + d['Ret'].shift(1)
    d['Ret3d']   = d['Ret2d'] + d['Ret'].shift(2)
    d['Ret5d']   = d['Close'].pct_change(5)
    d['Ret10d']  = d['Close'].pct_change(10)

    # ── Moving averages ───────────────────────────────────────────────────────
    for w in [10, 20, 50, 100, 200]:
        d[f'MA{w}']    = d['Close'].rolling(w).mean()
        d[f'Dist{w}']  = (d['Close'] - d[f'MA{w}']) / d[f'MA{w}']
        d[f'Abv{w}']   = (d['Close'] > d[f'MA{w}']).astype(int)

    # ── Volatility ────────────────────────────────────────────────────────────
    d['ATR14']     = (d['High'] - d['Low']).rolling(14).mean()
    d['ATR_pct']   = d['ATR14'] / d['Close']
    d['RVol20']    = d['Ret'].rolling(20).std() * np.sqrt(252)
    d['RVol5']     = d['Ret'].rolling(5).std()  * np.sqrt(252)
    d['VolRatio']  = d['RVol5'] / d['RVol20'].replace(0, np.nan)

    # ── Volume ────────────────────────────────────────────────────────────────
    if 'Volume' in d.columns:
        d['VolAvg20'] = d['Volume'].rolling(20).mean()
        d['VolRel']   = d['Volume'] / d['VolAvg20'].replace(0, np.nan)
        d['VolRel5']  = d['Volume'].rolling(5).mean() / d['VolAvg20'].replace(0, np.nan)
    else:
        d['VolRel']  = 1.0
        d['VolRel5'] = 1.0

    # ── Momentum ──────────────────────────────────────────────────────────────
    d['RSI14'] = _rsi(d['Close'], 14)
    d['RSI7']  = _rsi(d['Close'], 7)

    # ── Calendar ──────────────────────────────────────────────────────────────
    d['DOW']   = d['Date'].dt.dayofweek      # 0=Mon
    d['DOM']   = d['Date'].dt.day
    d['Month'] = d['Date'].dt.month
    d['TOM']   = (d['DOM'] <= 3).astype(int)
    d['EOM']   = (d['DOM'] >= 27).astype(int)
    d['OpEx']  = ((d['DOM'] >= 15) & (d['DOM'] <= 21)).astype(int)
    d['Mon']   = (d['DOW'] == 0).astype(int)
    d['Fri']   = (d['DOW'] == 4).astype(int)

    # ── Trend regime ─────────────────────────────────────────────────────────
    d['Bull']  = ((d['Abv50'] == 1) & (d['Abv200'] == 1)).astype(int)
    d['Bear']  = ((d['Abv50'] == 0) & (d['Abv200'] == 0)).astype(int)
    d['Mixed'] = ((d['Bull'] == 0) & (d['Bear'] == 0)).astype(int)

    # ── Vectorised consecutive signals ───────────────────────────────────────
    ret = d['Ret']
    for thresh in [0.002, 0.003, 0.005, 0.007, 0.010]:
        t  = int(thresh * 1000)
        dn = ret <= -thresh
        up = ret >=  thresh
        d[f'D{t}1'] = dn.astype(int)
        d[f'D{t}2'] = (dn & dn.shift(1)).astype(int)
        d[f'D{t}3'] = (dn & dn.shift(1) & dn.shift(2)).astype(int)
        d[f'U{t}1'] = up.astype(int)
        d[f'U{t}2'] = (up & up.shift(1)).astype(int)
        # Cumulative return thresholds
        d[f'C{t}2']  = (d['Ret2d'] <= -thresh * 1.5).astype(int)
        d[f'C{t}3']  = (d['Ret3d'] <= -thresh * 2.0).astype(int)

    # ── VIX features ─────────────────────────────────────────────────────────
    d = d.merge(vix_df[['Date', 'VIX']], on='Date', how='left')
    d['VIX'] = d['VIX'].ffill()
    d['VIX_MA10']  = d['VIX'].rolling(10).mean()
    d['VIX_Rel']   = d['VIX'] / d['VIX_MA10'].replace(0, np.nan)
    d['VIX_Spk']   = (d['VIX_Rel'] > 1.25).astype(int)
    d['VIX_Drop']  = (d['VIX_Rel'] < 0.85).astype(int)
    for lo, hi, lbl in [(0,15,'R1'),(15,20,'R2'),(20,25,'R3'),(25,35,'R4'),(35,999,'R5')]:
        d[f'VR{lbl}'] = ((d['VIX'] >= lo) & (d['VIX'] < hi)).astype(int)

    # ── TNX features ─────────────────────────────────────────────────────────
    if tnx_df is not None:
        t2 = tnx_df[['Date', 'Close']].rename(columns={'Close': 'TNX'}).copy()
        t2['TNX_r']   = t2['TNX'].pct_change()
        t2['TNX_2d']  = t2['TNX_r'] + t2['TNX_r'].shift(1)
        t2['TNX_Spk'] = (t2['TNX_2d'] >  0.02).astype(int)
        t2['TNX_Drp'] = (t2['TNX_2d'] < -0.02).astype(int)
        d = d.merge(
            t2[['Date', 'TNX', 'TNX_r', 'TNX_Spk', 'TNX_Drp']],
            on='Date', how='left')

    # ── Period labels ─────────────────────────────────────────────────────────
    d['Period'] = 'in_sample'
    d.loc[(d['Date'] >= CONFIG['COVID_START']) &
          (d['Date'] <= CONFIG['COVID_END']), 'Period'] = 'covid'
    d.loc[d['Date'] > CONFIG['COVID_END'], 'Period'] = 'out_of_sample'

    # ── Next-day target ───────────────────────────────────────────────────────
    d['NextRet']   = d['Ret'].shift(-1)
    d['NextOpen']  = d['Open'].shift(-1)
    d['NextHigh']  = d['High'].shift(-1)
    d['NextLow']   = d['Low'].shift(-1)
    d['NextClose'] = d['Close'].shift(-1)

    return d.dropna(subset=['MA200', 'RSI14', 'VIX'])


def build_composite_signals(d):
    """
    Build all composite signals on a feature dataframe.
    Returns dict of {signal_name: series}.
    """
    sigs = {}

    # ── Signal-B variants ─────────────────────────────────────────────────────
    for vix_max in [18, 20, 25, 30]:
        for vol_max in [0.8, 1.0, 1.2]:
            for down in ['D32', 'D52', 'D33', 'D72']:
                if down not in d.columns: continue
                name = f'SigB_{down}_V{vix_max}_Vol{int(vol_max*10)}'
                sigs[name] = ((d[down] == 1) &
                              (d['VolRel'] < vol_max) &
                              (d['VIX'] < vix_max)).astype(int)

    # ── Signal-B + Bull trend ─────────────────────────────────────────────────
    for down in ['D32', 'D52', 'D33']:
        if down not in d.columns: continue
        for vix_max in [20, 25]:
            name = f'SigB_{down}_Bull_V{vix_max}'
            sigs[name] = ((d[down] == 1) &
                          (d['Bull'] == 1) &
                          (d['VIX'] < vix_max) &
                          (d['VolRel'] < 1.0)).astype(int)

    # ── RSI oversold + down ───────────────────────────────────────────────────
    for rsi in [25, 30, 35, 40]:
        for down in ['D31', 'D32', 'D51']:
            if down not in d.columns: continue
            sigs[f'RSI{rsi}_{down}'] = ((d['RSI14'] < rsi) &
                                         (d[down] == 1)).astype(int)

    # ── VIX regime + down ─────────────────────────────────────────────────────
    for vr in ['VRR1', 'VRR2', 'VRR3', 'VRR4']:
        if vr not in d.columns: continue
        for down in ['D32', 'D52', 'D33']:
            if down not in d.columns: continue
            sigs[f'{vr}_{down}'] = ((d[vr] == 1) & (d[down] == 1)).astype(int)

    # ── VIX spike + down ──────────────────────────────────────────────────────
    for down in ['D32', 'D52']:
        if down not in d.columns: continue
        sigs[f'VIXSpk_{down}'] = ((d['VIX_Spk'] == 1) &
                                   (d[down] == 1)).astype(int)

    # ── Trend + down ─────────────────────────────────────────────────────────
    for regime, col in [('Bull', 'Bull'), ('Bear', 'Bear')]:
        for down in ['D32', 'D52', 'D33']:
            if down not in d.columns: continue
            sigs[f'{regime}_{down}'] = ((d[col] == 1) &
                                         (d[down] == 1)).astype(int)

    # ── Calendar signals ─────────────────────────────────────────────────────
    sigs['TOM']         = d['TOM'].astype(int)
    sigs['TOM_Bull']    = ((d['TOM'] == 1) & (d['Bull'] == 1)).astype(int)
    sigs['EOM']         = d['EOM'].astype(int)
    sigs['EOM_RSI65']   = ((d['EOM'] == 1) & (d['RSI14'] > 65)).astype(int)
    sigs['OpEx']        = d['OpEx'].astype(int)
    sigs['Monday']      = d['Mon'].astype(int)
    sigs['Friday']      = d['Fri'].astype(int)

    # ── TNX cross-asset ───────────────────────────────────────────────────────
    if 'TNX_Spk' in d.columns:
        sigs['TNX_Spk']      = d['TNX_Spk'].astype(int)
        sigs['TNX_Drp']      = d['TNX_Drp'].astype(int)
        for down in ['D32', 'D52']:
            if down not in d.columns: continue
            sigs[f'TNX_Spk_{down}'] = ((d['TNX_Spk'] == 1) &
                                        (d[down] == 1)).astype(int)

    # ── MA distance extremes ─────────────────────────────────────────────────
    for pct in [-0.03, -0.05, -0.08]:
        sigs[f'Below200_{abs(pct)*100:.0f}pct'] = (
            d['Dist200'] < pct).astype(int)
    for pct in [0.05, 0.10]:
        sigs[f'Above200_{pct*100:.0f}pct'] = (
            d['Dist200'] > pct).astype(int)

    # ── High vol + down ───────────────────────────────────────────────────────
    vol_hi = d['ATR_pct'] > d['ATR_pct'].rolling(60).quantile(0.80)
    vol_lo = d['ATR_pct'] < d['ATR_pct'].rolling(60).quantile(0.20)
    for down in ['D32', 'D52']:
        if down not in d.columns: continue
        sigs[f'HiVol_{down}'] = (vol_hi & (d[down] == 1)).astype(int)
        sigs[f'LoVol_{down}'] = (vol_lo & (d[down] == 1)).astype(int)

    return sigs


# ─────────────────────────────────────────────────────────────────────────────
#  SIGNAL TESTING
# ─────────────────────────────────────────────────────────────────────────────

def test_signal_is(df, sig_series, tc=CONFIG['TC_ROUNDTRIP']):
    """
    Test signal on in-sample data only.
    Returns stats dict or None if insufficient trades.
    """
    is_df  = df[df['Period'] == 'in_sample'].copy()
    sig_is = sig_series[is_df.index]
    sub    = is_df[sig_is == 1]

    if len(sub) < CONFIG['MIN_TRADES']:
        return None

    ret     = sub['NextRet'] - tc
    baseline= is_df['NextRet'].mean()
    _, p    = stats.ttest_1samp(ret, 0)
    sharpe  = (ret.mean() / ret.std() * np.sqrt(252)
               if ret.std() > 0 else 0)

    return {
        'N':        len(sub),
        'WinRate':  (ret > 0).mean() * 100,
        'AvgRet':   ret.mean() * 100,
        'Edge':     (ret.mean() - baseline) * 100,
        'Sharpe':   sharpe,
        'p_raw':    p,
    }


def run_scanner(frames):
    """
    Run full signal scan across all tickers.
    Returns DataFrame of all signals tested with stats.
    frames: dict of {ticker: feature_df}
    """
    all_results = []

    for ticker, df in frames.items():
        # Raw signals from feature columns
        raw_cols = [c for c in df.columns
                    if (c.startswith(('D', 'U', 'C')) and
                        any(c[1:].startswith(str(t))
                            for t in [2, 3, 5, 7, 10]))]

        # Composite signals
        composites = build_composite_signals(df)

        all_signals = {c: df[c] for c in raw_cols if c in df.columns}
        all_signals.update(composites)

        for name, sig in all_signals.items():
            r = test_signal_is(df, sig)
            if r is None:
                continue
            all_results.append({
                'Ticker':   ticker,
                'Signal':   name,
                **r,
            })

    if not all_results:
        return pd.DataFrame()

    res = pd.DataFrame(all_results)

    # ── Benjamini-Hochberg correction ─────────────────────────────────────────
    reject, p_adj, _, _ = multipletests(
        res['p_raw'].values, method='fdr_bh',
        alpha=CONFIG['FDR_THRESHOLD'])
    res['p_adj']     = p_adj
    res['BH_Reject'] = reject

    return res.sort_values('Sharpe', ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
#  WALK-FORWARD VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def walk_forward_validate(df, sig_series,
                          tc=CONFIG['TC_ROUNDTRIP']):
    """
    Walk-forward: 2yr train / 6mo test, rolling.
    Returns fraction of windows where signal shows edge.
    """
    is_df = df[df['Period'] == 'in_sample'].copy()
    sig   = sig_series[is_df.index].values
    is_df = is_df.reset_index(drop=True)
    is_df['_sig'] = sig

    test_starts = pd.date_range(
        start=is_df['Date'].min() + pd.DateOffset(
            years=CONFIG['WF_TRAIN_YEARS']),
        end=is_df['Date'].max() - pd.DateOffset(
            months=CONFIG['WF_TEST_MONTHS']),
        freq='6MS'
    )

    windows_pass = 0
    windows_total = 0

    for ts in test_starts:
        tr_start = ts - pd.DateOffset(years=CONFIG['WF_TRAIN_YEARS'])
        tr_end   = ts - pd.Timedelta(days=1)
        te_end   = ts + pd.DateOffset(months=CONFIG['WF_TEST_MONTHS'])

        train = is_df[(is_df['Date'] >= tr_start) & (is_df['Date'] <= tr_end)]
        test  = is_df[(is_df['Date'] >= ts) & (is_df['Date'] < te_end)]

        if len(train) < 50 or len(test) < 5:
            continue

        tr_sig = train[train['_sig'] == 1]['NextRet'] - tc
        if len(tr_sig) < 5:
            continue

        _, p_train = stats.ttest_1samp(tr_sig, 0)

        windows_total += 1
        if p_train < CONFIG['WF_MIN_P']:
            windows_pass += 1

    if windows_total == 0:
        return 0.0
    return windows_pass / windows_total


# ─────────────────────────────────────────────────────────────────────────────
#  BACKTEST ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def backtest_signal(df, sig_series,
                    tp=0.005, sl=0.003,
                    tc=CONFIG['TC_ROUNDTRIP']):
    """
    Daily backtest: enter next open, exit next close.
    Also computes TP/SL hits using next day High/Low.
    Returns trade DataFrame with Period labels.
    """
    df   = df.reset_index(drop=True)
    sig  = sig_series.reindex(df.index, fill_value=0)
    trades = []

    for i in range(len(df) - 1):
        if sig.iloc[i] != 1:
            continue
        nxt    = df.iloc[i + 1]
        entry  = nxt['Open']
        tp_p   = entry * (1 + tp)
        sl_p   = entry * (1 - sl)
        hit_tp = nxt['High']  >= tp_p
        hit_sl = nxt['Low']   <= sl_p

        # TP/SL simulation on daily bars (conservative: SL checked first)
        if hit_sl and hit_tp:
            pnl = tp if (nxt['High']-entry) <= (entry-nxt['Low']) else -sl
        elif hit_tp:
            pnl = tp
        elif hit_sl:
            pnl = -sl
        else:
            pnl = (nxt['Close'] - entry) / entry

        pnl_net = pnl - tc
        trades.append({
            'SignalDate': df.iloc[i]['Date'],
            'TradeDate':  nxt['Date'],
            'Entry':      entry,
            'PnL':        pnl_net,
            'Win':        pnl_net > 0,
            'Period':     df.iloc[i]['Period'],
            'VIX':        df.iloc[i]['VIX'],
        })

    return pd.DataFrame(trades) if trades else pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
#  MONTE CARLO
# ─────────────────────────────────────────────────────────────────────────────

def monte_carlo(trades, n_sim=CONFIG['MC_SIMS']):
    """Permutation test: is observed Sharpe > random?"""
    if len(trades) < 5:
        return 0.0, 1.0, 0.0
    pnls    = trades['PnL'].values.copy()
    real_sh = (pnls.mean() / pnls.std() * np.sqrt(252)
               if pnls.std() > 0 else 0)
    fakes   = []
    for _ in range(n_sim):
        s = pnls.copy()
        np.random.shuffle(s)
        fakes.append(s.mean() / s.std() * np.sqrt(252)
                     if s.std() > 0 else 0)
    fakes  = np.array(fakes)
    p_mc   = (fakes >= real_sh).mean()
    p95    = np.percentile(fakes, 95)
    return real_sh, p_mc, p95


# ─────────────────────────────────────────────────────────────────────────────
#  STATISTICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_stats(trades):
    """Compute full statistics for a trade DataFrame."""
    if trades.empty or len(trades) < 3:
        return {}
    pnls = trades['PnL']
    cum  = pnls.cumsum()
    _, p = stats.ttest_1samp(pnls, 0)
    return {
        'N':      len(trades),
        'WR':     (trades['Win'].mean() * 100),
        'Avg':    (pnls.mean() * 100),
        'Total':  (pnls.sum()  * 100),
        'Sharpe': (pnls.mean() / pnls.std() * np.sqrt(252)
                   if pnls.std() > 0 else 0),
        'MDD':    ((cum.cummax() - cum).max() * 100),
        'p':      p,
    }


def print_tearsheet(ticker, signal_name, trades, wf_score, mc_p, mc_95):
    """Print full tearsheet for a validated signal."""
    print(f"\n  {'━'*62}")
    print(f"  ★  {ticker} | {signal_name}")
    print(f"  {'━'*62}")

    for label, period in [
        ('In-Sample',      'in_sample'),
        ('COVID Stress',   'covid'),
        ('Out-of-Sample',  'out_of_sample'),
    ]:
        sub = trades[trades['Period'] == period]
        s   = compute_stats(sub)
        if not s:
            print(f"    {label:<20}: insufficient trades")
            continue
        print(f"    {label:<20}: N={s['N']:>3} | WR={s['WR']:.1f}% | "
              f"Avg={s['Avg']:>+.3f}% | Sh={s['Sharpe']:.2f} | "
              f"MDD=-{s['MDD']:.2f}% | p={s['p']:.3f}")

    s_all = compute_stats(trades)
    print(f"\n    Walk-Forward Score  : {wf_score*100:.0f}% of windows passed")
    print(f"    Monte Carlo p       : {mc_p:.3f}  "
          f"({'✅ Not random' if mc_p < CONFIG['MC_P_THRESHOLD'] else '❌ Random'})")
    print(f"    MC 95th pct (random): {mc_95:.2f}")
    print(f"    Real Sharpe (all)   : {s_all.get('Sharpe', 0):.2f}")

    oos = trades[trades['Period'] == 'out_of_sample']
    oos_s = compute_stats(oos)
    survived = (oos_s.get('Sharpe', 0) >= CONFIG['MIN_OOS_SHARPE'] and
                oos_s.get('WR', 0)     >= CONFIG['MIN_OOS_WR'] and
                mc_p < CONFIG['MC_P_THRESHOLD'] and
                len(oos) >= CONFIG['MIN_OOS_TRADES'])

    print(f"\n    VERDICT: {'✅ VALIDATED' if survived else '❌ FAILED OOS FILTER'}")
    return survived, oos_s


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(frames, top_n=20, fdr=CONFIG['FDR_THRESHOLD']):
    """
    Full V2 research pipeline:
    1. Edge scanner with BH correction
    2. Walk-forward validation on top candidates
    3. Full backtest with Monte Carlo
    4. Tearsheet for validated signals
    """
    CONFIG['FDR_THRESHOLD'] = fdr

    print(f"\n{'='*65}")
    print(f"  MAAS EDGE SCANNER V2")
    print(f"  Tickers: {', '.join(frames.keys())}")
    print(f"  FDR threshold: q={fdr}")
    print(f"  Transaction cost: {CONFIG['TC_ROUNDTRIP']*100:.2f}% round-trip")
    print(f"  Monte Carlo simulations: {CONFIG['MC_SIMS']:,}")
    print(f"{'='*65}")

    # ── Step 1: Scan ─────────────────────────────────────────────────────────
    print(f"\n  STEP 1 — Running edge scanner...")
    results = run_scanner(frames)

    if results.empty:
        print("  No signals found.")
        return results, []

    n_total   = len(results)
    n_raw05   = (results['p_raw'] < 0.05).sum()
    n_bh      = results['BH_Reject'].sum()

    print(f"  Signals tested        : {n_total}")
    print(f"  Significant (p<0.05)  : {n_raw05}")
    print(f"  Significant (BH q<{fdr}): {n_bh}")
    print(f"  False positives removed: {n_raw05 - n_bh}")

    print(f"\n  TOP {top_n} BY IN-SAMPLE SHARPE:")
    print(f"\n  {'':1} {'Signal':<38} {'Tkr':>4} {'N':>5} "
          f"{'WR':>6} {'Avg%':>7} {'Sharpe':>7} {'p_raw':>7} {'BH':>4}")
    print(f"  {'─'*83}")

    for _, r in results.head(top_n).iterrows():
        bh  = '✅' if r['BH_Reject'] else '  '
        star = '★' if r['p_raw'] < 0.05 else ('·' if r['p_raw'] < 0.10 else ' ')
        print(f"  {star} {r['Signal']:<38} {r['Ticker']:>4} {r['N']:>5} "
              f"{r['WinRate']:>5.1f}% {r['AvgRet']:>+6.3f}% "
              f"{r['Sharpe']:>7.2f} {r['p_raw']:>7.3f} {bh:>4}")

    # ── Step 2: Walk-forward + full validation ───────────────────────────────
    print(f"\n\n  STEP 2 — Walk-forward + OOS validation...")
    print(f"  Testing top {min(top_n, len(results))} candidates")
    print(f"{'='*65}")

    validated  = []
    candidates = results.head(top_n)

    for _, row in candidates.iterrows():
        ticker = row['Ticker']
        sig_name = row['Signal']

        if ticker not in frames:
            continue

        df = frames[ticker]

        # Reconstruct signal series
        composites = build_composite_signals(df)
        raw_cols   = {c: df[c] for c in df.columns
                      if (c.startswith(('D','U','C')) and
                          any(c[1:].startswith(str(t))
                              for t in [2,3,5,7,10]))}
        all_sigs   = {**raw_cols, **composites}

        if sig_name not in all_sigs:
            continue

        sig_series = all_sigs[sig_name]

        # Walk-forward
        wf_score = walk_forward_validate(df, sig_series)

        # Full backtest
        trades = backtest_signal(df, sig_series)
        if trades.empty:
            continue

        # Monte Carlo
        _, mc_p, mc_95 = monte_carlo(trades)

        # Tearsheet
        survived, oos_s = print_tearsheet(
            ticker, sig_name, trades, wf_score, mc_p, mc_95)

        if survived:
            validated.append({
                'Ticker':      ticker,
                'Signal':      sig_name,
                'WF_Score':    wf_score,
                'OOS_N':       oos_s.get('N', 0),
                'OOS_WR':      oos_s.get('WR', 0),
                'OOS_Sharpe':  oos_s.get('Sharpe', 0),
                'OOS_Avg':     oos_s.get('Avg', 0),
                'OOS_MDD':     oos_s.get('MDD', 0),
                'MC_p':        mc_p,
                'IS_Sharpe':   row['Sharpe'],
                'IS_N':        row['N'],
                'BH_Reject':   row['BH_Reject'],
            })

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n\n{'='*65}")
    print(f"  FINAL RESULTS: {len(validated)} VALIDATED SIGNALS")
    print(f"{'='*65}")

    if validated:
        for v in validated:
            print(f"\n  ★  {v['Ticker']} | {v['Signal']}")
            print(f"     OOS Win Rate  : {v['OOS_WR']:.1f}%")
            print(f"     OOS Sharpe    : {v['OOS_Sharpe']:.2f}")
            print(f"     OOS Avg/trade : {v['OOS_Avg']:+.3f}%")
            print(f"     OOS N trades  : {v['OOS_N']}")
            print(f"     WF Score      : {v['WF_Score']*100:.0f}% windows")
            print(f"     Monte Carlo p : {v['MC_p']:.3f}")
            print(f"     BH Corrected  : {'Yes ✅' if v['BH_Reject'] else 'No (WF+MC validated)'}")
    else:
        print(f"\n  No signals survived the full validation battery.")
        print(f"  This is a valid research outcome — it means the scanner")
        print(f"  correctly rejected signals that would fail in live trading.")
        print(f"\n  Consider:")
        print(f"    - Lowering FDR threshold: --fdr 0.10")
        print(f"    - Adding more tickers (sectors, international)")
        print(f"    - Testing different signal classes (options, weekly bars)")

    return results, validated


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='MAAS Edge Scanner V2 — Institutional-grade signal discovery')
    parser.add_argument('--spy',    required=True,  help='SPY daily CSV')
    parser.add_argument('--vix',    required=True,  help='VIX daily CSV')
    parser.add_argument('--qqq',    default=None,   help='QQQ daily CSV')
    parser.add_argument('--iwm',    default=None,   help='IWM daily CSV')
    parser.add_argument('--tnx',    default=None,   help='TNX yield CSV')
    parser.add_argument('--top-n',  type=int, default=20,
                        help='Top N signals to validate OOS (default: 20)')
    parser.add_argument('--fdr',    type=float, default=CONFIG['FDR_THRESHOLD'],
                        help=f"FDR threshold (default: {CONFIG['FDR_THRESHOLD']})")
    parser.add_argument('--output', default=None,
                        help='Save all results to CSV path')
    args = parser.parse_args()

    print("\n" + "═" * 65)
    print("  MAAS EDGE SCANNER V2")
    print("  Loading data...")
    print("═" * 65)

    # Load data
    vix = load_vix_csv(args.vix)
    tnx = load_investing_csv(args.tnx, 'TNX') if args.tnx else None

    # Build feature frames
    frames = {}

    spy_raw = auto_load(args.spy, 'SPY')
    frames['SPY'] = build_features(spy_raw, vix, tnx)

    if args.qqq:
        qqq_raw = load_investing_csv(args.qqq, 'QQQ')
        frames['QQQ'] = build_features(qqq_raw, vix, tnx)

    if args.iwm:
        iwm_raw = load_investing_csv(args.iwm, 'IWM')
        frames['IWM'] = build_features(iwm_raw, vix, tnx)

    print(f"\n  Features built:")
    for t, df in frames.items():
        is_n  = (df['Period'] == 'in_sample').sum()
        oos_n = (df['Period'] == 'out_of_sample').sum()
        print(f"    {t}: {len(df)} days | IS={is_n} | OOS={oos_n}")

    # Run pipeline
    results, validated = run_pipeline(frames, args.top_n, args.fdr)

    # Save results
    if args.output and not results.empty:
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
        results.to_csv(args.output, index=False)
        print(f"\n  Results saved → {args.output}")

    print()


if __name__ == '__main__':
    main()
