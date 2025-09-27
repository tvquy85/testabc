
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
HFT Backtester (1s + 1m, Binance LOB 20 levels, taker-only baseline)
====================================================================
- Đọc LOB snapshots (~300 snapshot/phút, 20 mức), dựng đặc trưng vi mô 1s (mid/spread/microprice/imbalance/OFI).
- (Tuỳ chọn) đọc OHLCV 1m để tính EMA/VWAP/ATR_1m, nếu không có sẽ nội suy từ 1s mid.
- Cài 5 chiến lược (ORB, VWAP MR, EMA Pullback, Squeeze, Sweep Reversal) theo 02_spec.md.
- Engine backtest bar-by-bar theo **1 giây**, fill **taker-only** tại (mid ± 0.5*spread + slippage*tick).
- Giả định ưu tiên fill: nếu 1s bar chạm **cả SL & TP**, tính **SL trước** (pessimistic fill).

Outputs
-------
- trades.csv, metrics.csv, optional equity.png trong thư mục output.
- Có thể chạy ngay trên file mẫu: /mnt/data/sample_BOOK_BINANCE_BTC-USDT_APR-2024_1000.csv

Usage
-----
python hft_m1_1s_backtester.py \
  --lob_csv /path/BOOK_BINANCE_BTC-USDT_*.csv \
  --symbol BTC-USDT \
  --output_dir ./reports \
  --fee_taker_bps 5 \
  --slippage_ticks 1 \
  --tick_size 0.01

Ghi chú
-------
- Script tối ưu cho minh hoạ và có thể mở rộng. Để maker-fill chính xác cần dữ liệu event-level/tape.
- Cần pandas, numpy, matplotlib (tuỳ chọn vẽ).
"""

import argparse
import math
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False


# -----------------------------
# Utilities
# -----------------------------

def floor_to_second(ts: pd.Series) -> pd.Series:
    return ts.dt.floor("s")


def infer_tick_size_from_series(price: pd.Series, fallback: float = 0.01) -> float:
    diffs = price.diff().abs()
    diffs = diffs[(diffs > 0) & np.isfinite(diffs)]
    if diffs.empty:
        return fallback
    # Lấy mode của sai khác nhỏ
    tick = float(diffs.round(8).mode().iloc[0])
    # Đảm bảo tick hợp lý
    if tick <= 0:
        tick = fallback
    return tick


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def atr_from_ohlc(df_ohlc: pd.DataFrame, period: int = 14) -> pd.Series:
    # True Range
    prev_close = df_ohlc['close'].shift(1)
    tr = pd.concat([
        (df_ohlc['high'] - df_ohlc['low']).abs(),
        (df_ohlc['high'] - prev_close).abs(),
        (df_ohlc['low'] - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False, min_periods=period).mean()


def keltner_channels(close: pd.Series, high: pd.Series, low: pd.Series, atr: pd.Series, ema_span: int = 20, atr_mult: float = 1.5):
    middle = ema(close, ema_span)
    upper = middle + atr_mult * atr
    lower = middle - atr_mult * atr
    return middle, upper, lower


def bollinger_width(close: pd.Series, window: int = 20):
    ma = close.rolling(window, min_periods=window).mean()
    sd = close.rolling(window, min_periods=window).std(ddof=0)
    upper = ma + 2*sd
    lower = ma - 2*sd
    width = (upper - lower) / ma.replace(0, np.nan)
    return width


# -----------------------------
# Data & Feature Engineering
# -----------------------------

@dataclass
class LOBConfig:
    tick_size: Optional[float] = None  # nếu None sẽ tự ước lượng từ ask_0_price/bid_0_price
    snapshots_per_min: Optional[int] = None  # thông tin meta, không bắt buộc


def load_lob_parquet(path: str, lob_cfg: LOBConfig) -> pd.DataFrame:
    """Load LOB snapshots (20 levels) from Parquet. Required columns:
    - origin_time, received_time (ISO), bid_i_price/size, ask_i_price/size for i=0..19
    - symbol, exchange
    Returns dataframe with parsed timestamps and numeric columns.
    """
    df = pd.read_parquet(path)
    # Parse time
    for col in ['origin_time', 'received_time']:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    # Basic sanity
    required = ['origin_time', 'symbol']
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")

    # Natural ordered column lists
    bid_price_cols = [f"bid_{i}_price" for i in range(20) if f"bid_{i}_price" in df.columns]
    ask_price_cols = [f"ask_{i}_price" for i in range(20) if f"ask_{i}_price" in df.columns]
    bid_size_cols  = [f"bid_{i}_size"  for i in range(20) if f"bid_{i}_size"  in df.columns]
    ask_size_cols  = [f"ask_{i}_size"  for i in range(20) if f"ask_{i}_size"  in df.columns]

    if not bid_price_cols or not ask_price_cols:
        raise ValueError("LOB file must contain bid_0_price/ask_0_price at minimum.")

    # Ensure numeric types
    for cols in [bid_price_cols, ask_price_cols, bid_size_cols, ask_size_cols]:
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Compute L1 mid/spread/microprice
    B = df[bid_price_cols[0]]
    A = df[ask_price_cols[0]]
    VB = df[bid_size_cols[0]] if bid_size_cols else pd.Series(np.nan, index=df.index)
    VA = df[ask_size_cols[0]] if ask_size_cols else pd.Series(np.nan, index=df.index)

    df['mid'] = (A + B) / 2.0
    df['spread'] = (A - B).clip(lower=0)

    # Tick size
    tick = lob_cfg.tick_size or infer_tick_size_from_series(A.ffill())
    df['tick_size'] = tick
    df['spread_ticks'] = (df['spread'] / tick).round(6)

    # Microprice
    denom = (VB + VA).replace(0, np.nan)
    df['microprice'] = (A * VB + B * VA) / denom

    # Imbalance (k=1,3,10)
    def imbalance_k(k: int) -> pd.Series:
        vb = sum([df[f'bid_{i}_size'] for i in range(min(k, len(bid_size_cols))) if f'bid_{i}_size' in df])
        va = sum([df[f'ask_{i}_size'] for i in range(min(k, len(ask_size_cols))) if f'ask_{i}_size' in df])
        tot = vb + va
        return (vb - va) / tot.replace(0, np.nan)

    df['imb_l1']  = imbalance_k(1)
    df['imb_l3']  = imbalance_k(3)
    df['imb_l10'] = imbalance_k(10)

    # OFI (snapshot approximation) at L1
    # Using Cont+ style rules on changes of price/size at L1
    pB = B; vB = VB; pA = A; vA = VA
    dB = pd.Series(index=df.index, dtype='float64')
    dA = pd.Series(index=df.index, dtype='float64')

    pB_prev = pB.shift(1); vB_prev = vB.shift(1)
    pA_prev = pA.shift(1); vA_prev = vA.shift(1)

    dB = np.where(pB == pB_prev, vB - vB_prev,
         np.where(pB > pB_prev, vB,
         np.where(pB < pB_prev, -vB_prev, np.nan)))
    dA = np.where(pA == pA_prev, vA - vA_prev,
         np.where(pA < pA_prev, -vA,
         np.where(pA > pA_prev, vA_prev, np.nan)))

    df['ofi_l1_snap'] = pd.to_numeric(dB) - pd.to_numeric(dA)

    # Aggregate to 1-second bars/features
    df['t_sec'] = floor_to_second(df['origin_time'])
    agg = {
        'mid': 'last', 'spread': 'last', 'tick_size': 'last', 'spread_ticks': 'last',
        'microprice': 'last', 'imb_l1': 'last', 'imb_l3': 'last', 'imb_l10': 'last',
        'ofi_l1_snap': 'sum'
    }
    g = df.groupby('t_sec').agg(agg).sort_index()
    g.rename(columns={'ofi_l1_snap': 'ofi_l1_1s'}, inplace=True)

    # Build 1s OHLC on mid for bar-based exit checks
    # Use per-second high/low of mid within that second
    hl = df.groupby('t_sec').agg(
        mid_open=('mid','first'),
        mid_high=('mid','max'),
        mid_low =('mid','min'),
        mid_close=('mid','last'),
        spread_last=('spread','last')
    )
    g = g.join(hl, how='left')

    # Delta microprice vs mid (last snapshot in second)
    g['dmp'] = g['microprice'] - g['mid']

    # ATR on 1s bars (for some exits & squeeze)
    ohlc_1s = pd.DataFrame({
        'open': g['mid_open'], 'high': g['mid_high'],
        'low': g['mid_low'], 'close': g['mid_close']
    })
    atr1s = atr_from_ohlc(ohlc_1s, period=14)
    g['atr_1s'] = atr1s

    # Keltner & Bollinger width for squeeze
    middle, upper, lower = keltner_channels(ohlc_1s['close'], ohlc_1s['high'], ohlc_1s['low'], atr1s, ema_span=20, atr_mult=1.5)
    g['keltn_mid'] = middle
    g['keltn_up']  = upper
    g['keltn_dn']  = lower
    g['bb_width']  = bollinger_width(ohlc_1s['close'], window=20)

    # Spread == 1 tick ratio in rolling 60s
    spread_eq1 = (g['spread_ticks'].round(6) <= 1.0 + 1e-9).astype(float)
    g['spread_eq1_ratio_60s'] = spread_eq1.rolling(60, min_periods=10).mean()

    # Fill NA
    g = g.ffill()

    meta = {
        'symbol': str(df['symbol'].iloc[0]) if 'symbol' in df.columns else 'UNKNOWN',
        'exchange': str(df['exchange'].iloc[0]) if 'exchange' in df.columns else 'UNKNOWN',
        'tick_size': tick,
    }
    return g, meta


def build_1m_from_1s(mid_1s: pd.DataFrame) -> pd.DataFrame:
    """Resample 1s mid OHLC to 1m OHLC (volume unknown -> dummy=1)."""
    ohlc = mid_1s[['mid_open','mid_high','mid_low','mid_close']].rename(
        columns={'mid_open':'open','mid_high':'high','mid_low':'low','mid_close':'close'}
    )
    ohlc_1m = ohlc.resample('1min').agg({'open':'first','high':'max','low':'min','close':'last'})
    ohlc_1m['volume'] = 1.0  # dummy
    return ohlc_1m


def load_ohlc_data(symbol: str, interval: str) -> pd.DataFrame:
    """Load OHLC data from Parquet files"""
    print(f"🔍 DEBUG: Loading OHLC data for {symbol} {interval}")
    
    if interval == "1s":
        path = f"data/monthly/BTCUSDT_{interval}/cache/cached_klines.parquet"
    elif interval == "1m":
        path = f"data/monthly/BTCUSDT_{interval}/cache/cached_klines.parquet"
    else:
        raise ValueError(f"Unsupported interval: {interval}")
    
    print(f"🔍 DEBUG: Looking for file: {path}")
    
    if not os.path.exists(path):
        print(f"⚠️  File not found: {path}")
        return None
    
    print(f"✅ DEBUG: File found, loading...")
    df = pd.read_parquet(path)
    print(f"🔍 DEBUG: Loaded shape: {df.shape}")
    print(f"🔍 DEBUG: Columns: {list(df.columns)}")
    
    # Convert timestamp to datetime
    if 'timestamp' in df.columns:
        print(f"🔍 DEBUG: Converting timestamp column...")
        print(f"🔍 DEBUG: Original timestamp dtype: {df['timestamp'].dtype}")
        print(f"🔍 DEBUG: Sample timestamps: {df['timestamp'].head(3).tolist()}")
        
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
        print(f"🔍 DEBUG: Converted timestamp dtype: {df['timestamp'].dtype}")
        print(f"🔍 DEBUG: Sample converted: {df['timestamp'].head(3).tolist()}")
        
        df.set_index('timestamp', inplace=True)
        print(f"🔍 DEBUG: Index timezone: {df.index.tz}")
        print(f"🔍 DEBUG: Index range: {df.index.min()} → {df.index.max()}")
    
    return df

def add_1m_indicators(g_1s: pd.DataFrame, ohlc_1m: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Add EMA/VWAP/ATR_1m and ORB bands (top-of-hour and/or daily-open)."""
    print(f"🔍 DEBUG: add_1m_indicators called")
    print(f"🔍 DEBUG: g_1s shape: {g_1s.shape}")
    print(f"🔍 DEBUG: g_1s index type: {type(g_1s.index)}")
    print(f"🔍 DEBUG: g_1s index tz: {g_1s.index.tz}")
    print(f"🔍 DEBUG: g_1s index range: {g_1s.index.min()} → {g_1s.index.max()}")
    
    idx = g_1s.index
    if ohlc_1m is None:
        print(f"🔍 DEBUG: No ohlc_1m provided, loading from parquet...")
        # Try to load 1m data from parquet files
        ohlc_1m = load_ohlc_data("BTCUSDT", "1m")
        if ohlc_1m is None:
            print(f"🔍 DEBUG: Failed to load OHLC, building from 1s data...")
            ohlc_1m = build_1m_from_1s(g_1s)
        else:
            print(f"🔍 DEBUG: Successfully loaded OHLC data")
    else:
        print(f"🔍 DEBUG: Using provided ohlc_1m")
    
    print(f"🔍 DEBUG: ohlc_1m shape: {ohlc_1m.shape}")
    print(f"🔍 DEBUG: ohlc_1m index type: {type(ohlc_1m.index)}")
    print(f"🔍 DEBUG: ohlc_1m index tz: {ohlc_1m.index.tz}")
    print(f"🔍 DEBUG: ohlc_1m index range: {ohlc_1m.index.min()} → {ohlc_1m.index.max()}")

    # EMA50/EMA200 on 1m close
    print(f"🔍 DEBUG: Computing indicators...")
    ema50 = ema(ohlc_1m['close'], span=50)
    ema200 = ema(ohlc_1m['close'], span=200)
    atr1m = atr_from_ohlc(ohlc_1m, period=14)

    # "VWAP_1m" proxy = rolling mean of 1m close weighted by volume if available else simple MA
    vol = ohlc_1m.get('volume', pd.Series(1.0, index=ohlc_1m.index))
    pv = ohlc_1m['close'] * vol
    vwap_1m = (pv.rolling(60, min_periods=1).sum() / vol.rolling(60, min_periods=1).sum())
    
    # Fix timezone for all indicators
    print(f"🔍 DEBUG: Fixing timezone for indicators...")
    print(f"🔍 DEBUG: ema50 index tz before: {ema50.index.tz}")
    print(f"🔍 DEBUG: ema200 index tz before: {ema200.index.tz}")
    print(f"🔍 DEBUG: atr1m index tz before: {atr1m.index.tz}")
    print(f"🔍 DEBUG: vwap_1m index tz before: {vwap_1m.index.tz}")
    
    # Ensure all indicators have UTC timezone
    if ema50.index.tz is None:
        ema50.index = ema50.index.tz_localize('UTC')
        print(f"🔍 DEBUG: Localized ema50 to UTC")
    else:
        ema50.index = ema50.index.tz_convert('UTC')
        print(f"🔍 DEBUG: Converted ema50 to UTC")
        
    if ema200.index.tz is None:
        ema200.index = ema200.index.tz_localize('UTC')
        print(f"🔍 DEBUG: Localized ema200 to UTC")
    else:
        ema200.index = ema200.index.tz_convert('UTC')
        print(f"🔍 DEBUG: Converted ema200 to UTC")
        
    if atr1m.index.tz is None:
        atr1m.index = atr1m.index.tz_localize('UTC')
        print(f"🔍 DEBUG: Localized atr1m to UTC")
    else:
        atr1m.index = atr1m.index.tz_convert('UTC')
        print(f"🔍 DEBUG: Converted atr1m to UTC")
        
    if vwap_1m.index.tz is None:
        vwap_1m.index = vwap_1m.index.tz_localize('UTC')
        print(f"🔍 DEBUG: Localized vwap_1m to UTC")
    else:
        vwap_1m.index = vwap_1m.index.tz_convert('UTC')
        print(f"🔍 DEBUG: Converted vwap_1m to UTC")
    
    print(f"🔍 DEBUG: ema50 index tz after: {ema50.index.tz}")
    print(f"🔍 DEBUG: ema200 index tz after: {ema200.index.tz}")
    print(f"🔍 DEBUG: atr1m index tz after: {atr1m.index.tz}")
    print(f"🔍 DEBUG: vwap_1m index tz after: {vwap_1m.index.tz}")

    # Reindex to 1s - fix timezone issues
    def safe_reindex(series, target_index, method='ffill'):
        """Safe reindex with timezone handling"""
        try:
            return series.reindex(target_index, method=method)
        except TypeError as e:
            print(f"⚠️  Reindex failed: {e}")
            # Fallback: use last value
            if len(series) > 0:
                return pd.Series(series.iloc[-1], index=target_index)
            else:
                return pd.Series(np.nan, index=target_index)
    
    # Ensure timezone alignment - force both to UTC
    if idx.tz is None:
        idx = idx.tz_localize('UTC')
        print("✅ Localized g_1s index to UTC")
    else:
        idx = idx.tz_convert('UTC')
        print("✅ Converted g_1s index to UTC")
    
    if ohlc_1m.index.tz is None:
        ohlc_1m.index = ohlc_1m.index.tz_localize('UTC')
        print("✅ Localized ohlc_1m index to UTC")
    else:
        ohlc_1m.index = ohlc_1m.index.tz_convert('UTC')
        print("✅ Converted ohlc_1m index to UTC")
    
    # Verify timezone alignment
    print(f"g_1s index tz: {idx.tz}")
    print(f"ohlc_1m index tz: {ohlc_1m.index.tz}")
    
    # Safe reindex
    print(f"🔍 DEBUG: Starting safe reindex...")
    print(f"🔍 DEBUG: ema50 length: {len(ema50)}")
    print(f"🔍 DEBUG: ema50 index tz: {ema50.index.tz}")
    print(f"🔍 DEBUG: target idx tz: {idx.tz}")
    
    g_1s['ema50_1m'] = safe_reindex(ema50, idx)
    print(f"🔍 DEBUG: ema50_1m added, length: {len(g_1s['ema50_1m'])}")
    
    g_1s['ema200_1m'] = safe_reindex(ema200, idx)
    print(f"🔍 DEBUG: ema200_1m added, length: {len(g_1s['ema200_1m'])}")
    
    g_1s['atr_1m'] = safe_reindex(atr1m, idx)
    print(f"🔍 DEBUG: atr_1m added, length: {len(g_1s['atr_1m'])}")
    
    g_1s['vwap_1m'] = safe_reindex(vwap_1m, idx)
    print(f"🔍 DEBUG: vwap_1m added, length: {len(g_1s['vwap_1m'])}")
    
    print(f"🔍 DEBUG: add_1m_indicators completed successfully")

    # ORB (top-of-hour, len in minutes parameterized later). Precompute hourly 1m OHLC from 1s mid_close
    # We'll compute per top-of-hour start, caching high/low in a rolling map at runtime (strategy stage).
    return g_1s


# -----------------------------
# Strategy Implementations
# -----------------------------

@dataclass
class GlobalConfig:
    fee_taker_bps: float = 5.0
    slippage_ticks: int = 1
    min_notional: float = 10.0  # Binance MIN_NOTIONAL example
    notional_usd: float = 100.0  # trade size in quote currency
    k_spread_ticks: int = 2  # max allowed spread in ticks
    news_block: bool = False  # turn on to skip in news window
    seed: int = 42


@dataclass
class StrategyParams:
    # ORB
    orb_len_min: int = 3
    orb_offset_atr1m: float = 0.10
    ofi_q_threshold: float = 0.0  # direct threshold; set to 0 to require positive sign only
    dmp_eta: float = 0.2
    imb_l3_th: float = 0.1
    tmax_orb: int = 20

    # VWAP MR
    z0_vwap: float = 2.0
    atr1s_lookback: int = 14
    time_exit_vwap: int = 20

    # EMA Pullback
    w_pullback: float = 0.5  # in ATR_1s
    # Squeeze
    qmin_spread_eq1_60s: float = 0.7
    keltner_alpha: float = 1.5
    # Sweep
    sweep_widen_ticks: int = 3
    depth_drop_pct: float = 0.6
    refill_pct: float = 0.6
    refill_within_s: int = 2
    tmax_generic: int = 20


def compute_orb_levels_1m(mid_1s: pd.DataFrame, t: pd.Timestamp, orb_len_min: int, use_top_of_hour: bool = True) -> Tuple[Optional[float], Optional[float]]:
    """Compute ORB high/low based on 1m bars formed from 1s mid around top-of-hour (or daily open).
    Return (high, low)."""
    # Determine anchor
    if use_top_of_hour:
        anchor = t.replace(minute=0, second=0, microsecond=0, nanosecond=0)  # pandas TS
    else:
        anchor = t.normalize()  # daily open UTC 00:00

    end = anchor + pd.Timedelta(minutes=orb_len_min)
    # Use 1s bar highs/lows in [anchor, end)
    window = mid_1s.loc[(mid_1s.index >= anchor) & (mid_1s.index < end)]
    if window.empty:
        return (None, None)
    hi = window['mid_high'].max()
    lo = window['mid_low'].min()
    return (float(hi), float(lo))


# -----------------------------
# Backtest Engine
# -----------------------------

@dataclass
class Position:
    side: int  # +1 long, -1 short
    entry_time: pd.Timestamp
    entry_price: float
    stop_price: float
    tp_price: Optional[float]
    max_holding_s: Optional[int]
    strategy: str


def round_to_tick(price: float, tick: float) -> float:
    return math.floor(price / tick + 1e-9) * tick


def execute_fill(mid: float, spread: float, side: int, tick: float, slip_ticks: int) -> float:
    # taker price: cross the spread half + slippage
    if side == +1:
        return mid + 0.5*spread + slip_ticks * tick
    else:
        return mid - 0.5*spread - slip_ticks * tick


def backtest_strategies(g: pd.DataFrame, cfg: GlobalConfig, sp: StrategyParams, symbol: str, outdir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    np.random.seed(cfg.seed)
    idx = g.index

    # Precompute z-score vs VWAP_1m proxy using std of 1m close approximated from 1s mid_close rolling 60s
    # Use 60s rolling std as sigma_1m proxy
    sigma_1m = g['mid_close'].rolling(60, min_periods=20).std(ddof=0).replace(0, np.nan)
    z_vwap = (g['mid_close'] - g['vwap_1m']) / sigma_1m
    g['z_vwap'] = z_vwap

    # Precompute EMA trend signals on 1m
    g['trend_long'] = (g['ema50_1m'] > g['ema200_1m']).astype(int)
    g['trend_short'] = (g['ema50_1m'] < g['ema200_1m']).astype(int)

    trades = []
    equity = 0.0
    pos: Optional[Position] = None

    # Helper to finalize trade
    def close_position(time: pd.Timestamp, exit_price: float, reason: str):
        nonlocal pos, equity, trades
        if pos is None:
            return
        # PnL on notional basis (quote currency): side*(exit-entry)/entry * notional? We trade in quote notional.
        pnl = pos.side * (exit_price - pos.entry_price) / pos.entry_price * cfg.notional_usd
        equity += pnl
        trades.append({
            'symbol': symbol, 'time_entry': pos.entry_time, 'time_exit': time,
            'side': 'LONG' if pos.side>0 else 'SHORT',
            'entry': pos.entry_price, 'exit': exit_price, 'pnl_quote': pnl, 'reason': reason,
            'strategy': pos.strategy
        })
        pos = None

    # Iterate bar-by-bar (1s)
    for t in idx:
        row = g.loc[t]
        # Filters
        if row['spread_ticks'] > cfg.k_spread_ticks or cfg.news_block:
            # Manage open position exits even if skipping entries
            if pos is not None:
                # Check stop/TP/time
                hi = row['mid_high']; lo = row['mid_low']
                if pos.side > 0:
                    # SL first then TP
                    if lo <= pos.stop_price:
                        close_position(t, pos.stop_price, 'SL')
                        continue
                    if pos.tp_price is not None and hi >= pos.tp_price:
                        close_position(t, pos.tp_price, 'TP')
                        continue
                else:
                    if hi >= pos.stop_price:
                        close_position(t, pos.stop_price, 'SL')
                        continue
                    if pos.tp_price is not None and lo <= pos.tp_price:
                        close_position(t, pos.tp_price, 'TP')
                        continue
                # time-out
                if pos is not None and pos.max_holding_s is not None:
                    if (t - pos.entry_time).total_seconds() >= pos.max_holding_s:
                        close_position(t, row['mid_close'], 'TIME')
                        continue
            continue

        # If we have a position, manage exits
        if pos is not None:
            hi = row['mid_high']; lo = row['mid_low']
            if pos.side > 0:
                # SL first then TP
                if lo <= pos.stop_price:
                    close_position(t, pos.stop_price, 'SL')
                    continue
                if pos.tp_price is not None and hi >= pos.tp_price:
                    close_position(t, pos.tp_price, 'TP')
                    continue
            else:
                if hi >= pos.stop_price:
                    close_position(t, pos.stop_price, 'SL')
                    continue
                if pos.tp_price is not None and lo <= pos.tp_price:
                    close_position(t, pos.tp_price, 'TP')
                    continue
            # time-out
            if pos is not None and pos.max_holding_s is not None:
                if (t - pos.entry_time).total_seconds() >= pos.max_holding_s:
                    close_position(t, row['mid_close'], 'TIME')
                    continue

        # If flat, evaluate entries (simple priority order 1..5)
        if pos is None:
            mid = row['mid_close']; spread = row['spread_last']; tick = float(row['tick_size'])
            # (1) ORB 1m + vi mô
            hi_orb, lo_orb = compute_orb_levels_1m(g, t, sp.orb_len_min, use_top_of_hour=True)
            if hi_orb is not None and row['atr_1m'] > 0:
                delta = sp.orb_offset_atr1m * row['atr_1m']
                # Long breakout + confirmations
                cond_long = (mid > hi_orb + delta) and (row['ofi_l1_1s'] >= sp.ofi_q_threshold) and \
                            (row['dmp'] >= sp.dmp_eta * row['spread']) and (row['imb_l3'] >= sp.imb_l3_th)
                cond_short = (mid < lo_orb - delta) and (row['ofi_l1_1s'] <= -sp.ofi_q_threshold) and \
                             (row['dmp'] <= -sp.dmp_eta * row['spread']) and (row['imb_l3'] <= -sp.imb_l3_th)
                if cond_long or cond_short:
                    side = +1 if cond_long else -1
                    entry = execute_fill(mid, spread, side, tick, cfg.slippage_ticks)
                    # Stop at ORB opposite ± delta; TP at 1.5R
                    stop = (lo_orb - delta) if side>0 else (hi_orb + delta)
                    risk = abs(entry - stop)
                    tp = entry + 1.5*risk*side
                    pos = Position(side=side, entry_time=t, entry_price=entry, stop_price=stop, tp_price=tp,
                                   max_holding_s=sp.tmax_orb, strategy='ORB_1m_micro')
                    continue

            # (2) VWAP mean-reversion + vi mô 1s
            if not np.isnan(row['z_vwap']):
                if (abs(row['z_vwap']) >= sp.z0_vwap):
                    if row['z_vwap'] > 0:
                        # price above VWAP -> short mean-revert, need micro confirmation down
                        cond = (row['imb_l3'] < 0) and (row['dmp'] < 0)
                        if cond:
                            side = -1
                            entry = execute_fill(mid, spread, side, tick, cfg.slippage_ticks)
                            stop = entry + 0.7*row['atr_1s']  # 0.5~0.8 ATR_1s
                            tp = row['vwap_1m']  # aim VWAP touch
                            pos = Position(side=side, entry_time=t, entry_price=entry, stop_price=stop, tp_price=tp,
                                           max_holding_s=sp.time_exit_vwap, strategy='VWAP_MR_micro')
                            continue
                    else:
                        cond = (row['imb_l3'] > 0) and (row['dmp'] > 0)
                        if cond:
                            side = +1
                            entry = execute_fill(mid, spread, side, tick, cfg.slippage_ticks)
                            stop = entry - 0.7*row['atr_1s']
                            tp = row['vwap_1m']
                            pos = Position(side=side, entry_time=t, entry_price=entry, stop_price=stop, tp_price=tp,
                                           max_holding_s=sp.time_exit_vwap, strategy='VWAP_MR_micro')
                            continue

            # (3) EMA‑Pullback 1m → kích hoạt 1s
            if row['ema50_1m'] > row['ema200_1m']:
                # pullback near EMA20_1s ± w*ATR_1s ~ approximate via mid_close vs EMA20 of 1s
                ema20_1s = ema(g['mid_close'], 20).loc[t]
                within = abs(row['mid_close'] - ema20_1s) <= sp.w_pullback * max(1e-9, row['atr_1s'])
                if within and (row['ofi_l1_1s'] >= 0) and (row['dmp'] >= 0):
                    side = +1
                    entry = execute_fill(mid, spread, side, tick, cfg.slippage_ticks)
                    # stop at recent swing low (approx use mid_low), tp 1.8R
                    stop = min(row['mid_low'], entry - 0.8*row['atr_1s'])
                    risk = abs(entry - stop)
                    tp = entry + 1.8*risk
                    pos = Position(side=side, entry_time=t, entry_price=entry, stop_price=stop, tp_price=tp,
                                   max_holding_s=sp.tmax_generic, strategy='EMA_Pullback_micro')
                    continue
            elif row['ema50_1m'] < row['ema200_1m']:
                ema20_1s = ema(g['mid_close'], 20).loc[t]
                within = abs(row['mid_close'] - ema20_1s) <= sp.w_pullback * max(1e-9, row['atr_1s'])
                if within and (row['ofi_l1_1s'] <= 0) and (row['dmp'] <= 0):
                    side = -1
                    entry = execute_fill(mid, spread, side, tick, cfg.slippage_ticks)
                    stop = max(row['mid_high'], entry + 0.8*row['atr_1s'])
                    risk = abs(entry - stop)
                    tp = entry - 1.8*risk
                    pos = Position(side=side, entry_time=t, entry_price=entry, stop_price=stop, tp_price=tp,
                                   max_holding_s=sp.tmax_generic, strategy='EMA_Pullback_micro')
                    continue

            # (4) Squeeze / Volatility breakout 1s
            cond_squeeze = (row['spread_eq1_ratio_60s'] >= sp.qmin_spread_eq1_60s) and (pd.notna(row['bb_width']))
            if cond_squeeze:
                # breakout: close outside keltner 2 bars in a row -> approximate using current bar vs band & OFI sign
                if (row['mid_close'] > row['keltn_up']) and (row['ofi_l1_1s'] > 0):
                    side = +1
                    entry = execute_fill(mid, spread, side, tick, cfg.slippage_ticks)
                    # SL middle band, TP 1.3*ATR_1s
                    stop = row['keltn_mid']
                    tp = entry + 1.3*row['atr_1s']
                    pos = Position(side=side, entry_time=t, entry_price=entry, stop_price=stop, tp_price=tp,
                                   max_holding_s=sp.tmax_generic, strategy='Squeeze_breakout_1s')
                    continue
                elif (row['mid_close'] < row['keltn_dn']) and (row['ofi_l1_1s'] < 0):
                    side = -1
                    entry = execute_fill(mid, spread, side, tick, cfg.slippage_ticks)
                    stop = row['keltn_mid']
                    tp = entry - 1.3*row['atr_1s']
                    pos = Position(side=side, entry_time=t, entry_price=entry, stop_price=stop, tp_price=tp,
                                   max_holding_s=sp.tmax_generic, strategy='Squeeze_breakout_1s')
                    continue

            # (5) Liquidity sweep reversal 1s
            # detect sweep: OFI extreme + spread widen (approx via spread_ticks >= m) + depth L1 drop proxy (use imb flip / ofi magnitude)
            if (abs(row['ofi_l1_1s']) > 0) and (row['spread_ticks'] >= sp.sweep_widen_ticks):
                # For refill, we check next few seconds later during holding; approximate entry trigger by pinbar-like 1s reversal: mid_close relative to mid_open
                pinbar_like = (row['mid_close'] > row['mid_open'] and row['ofi_l1_1s'] > 0) or \
                              (row['mid_close'] < row['mid_open'] and row['ofi_l1_1s'] < 0)
                if pinbar_like:
                    # Enter opposite of the sweep direction (reversal)
                    side = +1 if row['ofi_l1_1s'] < 0 else -1
                    entry = execute_fill(mid, spread, side, tick, cfg.slippage_ticks)
                    # SL beyond pinbar tail; use 0.8*ATR_1s as proxy
                    if side > 0:
                        stop = min(row['mid_low'], entry - 0.8*row['atr_1s'])
                        tp = max(row['vwap_1m'], entry + 1.2*row['atr_1s'])
                    else:
                        stop = max(row['mid_high'], entry + 0.8*row['atr_1s'])
                        tp = min(row['vwap_1m'], entry - 1.2*row['atr_1s'])
                    pos = Position(side=side, entry_time=t, entry_price=entry, stop_price=stop, tp_price=tp,
                                   max_holding_s=sp.tmax_generic, strategy='Sweep_reversal_1s')
                    continue

    # If position still open at the end, close at last price
    if pos is not None:
        last_row = g.iloc[-1]
        close_position(idx[-1], last_row['mid_close'], 'EOD')

    # Assemble outputs
    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        metrics = {
            'symbol': symbol, 'n_trades': 0, 'win_rate': 0.0, 'profit_factor': 0.0,
            'pnl_total_quote': 0.0, 'avg_pnl_per_trade': 0.0
        }
        metrics_df = pd.DataFrame([metrics])
        return trades_df, metrics_df

    wins = trades_df[trades_df['pnl_quote'] > 0]['pnl_quote'].sum()
    losses = -trades_df[trades_df['pnl_quote'] < 0]['pnl_quote'].sum()
    profit_factor = wins / losses if losses > 0 else np.inf
    win_rate = (trades_df['pnl_quote'] > 0).mean()

    metrics = {
        'symbol': symbol,
        'n_trades': int(len(trades_df)),
        'win_rate': float(win_rate),
        'profit_factor': float(profit_factor),
        'pnl_total_quote': float(trades_df['pnl_quote'].sum()),
        'avg_pnl_per_trade': float(trades_df['pnl_quote'].mean())
    }
    metrics_df = pd.DataFrame([metrics])
    return trades_df, metrics_df


# -----------------------------
# CLI
# -----------------------------

def main():
    ap = argparse.ArgumentParser(description="HFT 1s+1m Backtester (taker-only)")
    ap.add_argument("--lob_csv", type=str, required=False,
                    default="data/BOOK_BINANCE_BTC-USDT_APR-2024.parquet",
                    help="Path to LOB snapshots Parquet (20 levels).")
    ap.add_argument("--symbol", type=str, default="BTC-USDT")
    ap.add_argument("--output_dir", type=str, default="../../reports_debug")
    ap.add_argument("--tick_size", type=float, default=None, help="Tick size; if omitted, auto-infer from L1 price deltas.")
    ap.add_argument("--fee_taker_bps", type=float, default=5.0)
    ap.add_argument("--slippage_ticks", type=int, default=1)
    ap.add_argument("--k_spread_ticks", type=int, default=2)
    ap.add_argument("--start_time", type=str, default="2024-04-01", help="Start time for backtest (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS)")
    ap.add_argument("--end_time", type=str, default=None, help="End time for backtest (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS)")
    ap.add_argument("--test_days", type=float, default=1.0, help="Number of days to test (default: 1.0 day, can use 0.5 for 12 hours)")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    lob_cfg = LOBConfig(tick_size=args.tick_size, snapshots_per_min=300)
    
    # Use Parquet instead of CSV
    print(f"🔍 DEBUG: Loading LOB data from {args.lob_csv}")
    if args.lob_csv.endswith('.csv'):
        parquet_path = args.lob_csv.replace('.csv', '.parquet')
        if os.path.exists(parquet_path):
            print(f"📥 Using Parquet file: {parquet_path}")
            g_1s, meta = load_lob_parquet(parquet_path, lob_cfg)
        else:
            print(f"📥 Using CSV file: {args.lob_csv}")
            g_1s, meta = load_lob_parquet(args.lob_csv, lob_cfg)
    else:
        g_1s, meta = load_lob_parquet(args.lob_csv, lob_cfg)
    
    # Filter data by time range
    print(f"🔍 DEBUG: Filtering data by time range...")
    print(f"🔍 DEBUG: Start time: {args.start_time}")
    print(f"🔍 DEBUG: Test days: {args.test_days}")
    
    # Convert start_time to datetime with flexible parsing
    try:
        start_dt = pd.to_datetime(args.start_time, utc=True)
    except:
        # Try parsing with different formats
        start_dt = pd.to_datetime(args.start_time, utc=True, format='ISO8601')
    
    if args.end_time:
        try:
            end_dt = pd.to_datetime(args.end_time, utc=True)
        except:
            end_dt = pd.to_datetime(args.end_time, utc=True, format='ISO8601')
    else:
        end_dt = start_dt + pd.Timedelta(days=args.test_days)
    
    print(f"🔍 DEBUG: Filtering from {start_dt} to {end_dt}")
    
    # Filter g_1s data
    original_len = len(g_1s)
    g_1s = g_1s[(g_1s.index >= start_dt) & (g_1s.index < end_dt)]
    filtered_len = len(g_1s)
    
    print(f"🔍 DEBUG: Data filtered: {original_len} → {filtered_len} rows")
    print(f"🔍 DEBUG: Time range: {g_1s.index.min()} → {g_1s.index.max()}")
    
    if filtered_len == 0:
        print(f"❌ No data found in the specified time range!")
        return

    # Add 1m indicators (built from 1s if no OHLCV_1m provided)
    print(f"🔍 DEBUG: Adding 1m indicators...")
    g_1s = add_1m_indicators(g_1s, ohlc_1m=None)

    cfg = GlobalConfig(
        fee_taker_bps=args.fee_taker_bps,
        slippage_ticks=args.slippage_ticks,
        k_spread_ticks=args.k_spread_ticks
    )
    sp = StrategyParams()

    print(f"🔍 DEBUG: Starting backtest strategies...")
    print(f"🔍 DEBUG: Data shape: {g_1s.shape}")
    print(f"🔍 DEBUG: Time range: {g_1s.index.min()} → {g_1s.index.max()}")
    
    trades_df, metrics_df = backtest_strategies(g_1s, cfg, sp, args.symbol, args.output_dir)
    
    print(f"🔍 DEBUG: Backtest completed!")
    print(f"🔍 DEBUG: Trades generated: {len(trades_df)}")
    print(f"🔍 DEBUG: Metrics: {len(metrics_df)}")

    # Save outputs
    outdir = Path(args.output_dir)
    trades_path = outdir / f"{args.symbol.replace('/','-')}_trades.csv"
    metrics_path = outdir / f"{args.symbol.replace('/','-')}_metrics.csv"
    trades_df.to_csv(trades_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)

    print(f"Saved trades to: {trades_path}")
    print(f"Saved metrics to: {metrics_path}")

    # Optional plot
    if HAS_MPL and not trades_df.empty:
        # Build simple equity curve (cumulative PnL) by exit times ordered
        eq = trades_df.sort_values('time_exit')[['time_exit','pnl_quote']].set_index('time_exit')['pnl_quote'].cumsum()
        plt.figure()
        eq.plot(title=f"Equity Curve — {args.symbol}")
        plt.xlabel("Time"); plt.ylabel("PnL (quote)")
        eq_path = outdir / f"{args.symbol.replace('/','-')}_equity.png"
        plt.savefig(eq_path, bbox_inches='tight')
        print(f"Saved equity plot to: {eq_path}")


if __name__ == "__main__":
    main()
