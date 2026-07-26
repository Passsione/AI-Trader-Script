
"""
Handles data fetching and broker management.
UPDATES:
- DataManager now only uses Binance for historical data.
- Added BinanceTestnetBroker for realistic paper trading.
- Renamed original PaperBroker to PaperBrokerInMemory.
"""
import os
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
import requests
import pickle
import hashlib
import time
from datetime import datetime
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Tuple, Optional
from binance.client import Client # You may need to install: pip install python-binance
import yfinance as yf # Import the Yahoo Finance library
import alpaca_trade_api as tradeapi
from alpaca_trade_api.rest import TimeFrame
from symbol_manager import get_symbol_manager
import config

# ============================================================================
# TIER 2: INDIVIDUAL ASSET CACHE (Enhanced)
# ============================================================================
class AssetDataCache:
    """Manages caching of individual asset raw data (OHLCV)"""
    
    def __init__(self, cache_dir: str = None):
        self.cache_dir = cache_dir or config.DATA_CACHE_DIR
        self.asset_cache_dir = os.path.join(self.cache_dir, "assets")
        os.makedirs(self.asset_cache_dir, exist_ok=True)
    
    def _get_cache_path(self, source: str, symbol: str, timeframe: str) -> str:
        """Get cache path for individual asset"""
        safe_symbol = symbol.replace('/', '_')
        filename = f"{source}_{safe_symbol}_{timeframe}.parquet"
        return os.path.join(self.asset_cache_dir, filename)
    
    def load(
        self,
        source: str,
        symbol: str,
        timeframe: str,
        start_date: str,
        end_date: str
    ) -> Optional[Tuple[pd.DataFrame, List[Tuple[str, str]]]]:
        """
        Load individual asset data from cache
        
        Returns:
            (dataframe, missing_ranges) where missing_ranges is list of (start, end) tuples
            Returns None if cache doesn't exist
        """
        cache_path = self._get_cache_path(source, symbol, timeframe)
        
        if not os.path.exists(cache_path):
            return None
        
        try:
            cached_df = pd.read_parquet(cache_path)
            cached_df.index = pd.to_datetime(cached_df.index)
            
            start_dt = pd.to_datetime(start_date)
            end_dt = pd.to_datetime(end_date)
            
            # Check if cache covers the requested range
            if cached_df.index.min() <= start_dt and cached_df.index.max() >= end_dt:
                # Full cache hit
                filtered_df = cached_df[(cached_df.index >= start_dt) & (cached_df.index <= end_dt)]
                return (filtered_df, [])
            
            # Partial cache hit - determine missing ranges
            missing_ranges = []
            
            if start_dt < cached_df.index.min():
                missing_ranges.append((
                    start_dt.strftime('%Y-%m-%d'),
                    (cached_df.index.min() - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
                ))
            
            if end_dt > cached_df.index.max():
                missing_ranges.append((
                    (cached_df.index.max() + pd.Timedelta(days=1)).strftime('%Y-%m-%d'),
                    end_dt.strftime('%Y-%m-%d')
                ))
            
            # Return existing data and missing ranges
            filtered_df = cached_df[
                (cached_df.index >= max(start_dt, cached_df.index.min())) &
                (cached_df.index <= min(end_dt, cached_df.index.max()))
            ]
            
            return (filtered_df, missing_ranges)
            
        except Exception as e:
            print(f"⚠️  Error loading asset cache for {symbol}: {e}")
            return None
    
    def save(
        self,
        source: str,
        symbol: str,
        timeframe: str,
        df: pd.DataFrame
    ):
        """Save or merge individual asset data to cache"""
        
        cache_path = self._get_cache_path(source, symbol, timeframe)
        
        try:
            # Load existing cache if it exists
            if os.path.exists(cache_path):
                existing_df = pd.read_parquet(cache_path)
                existing_df.index = pd.to_datetime(existing_df.index)
                
                # Merge with new data
                combined_df = pd.concat([existing_df, df])
                combined_df = combined_df[~combined_df.index.duplicated(keep='last')]
                combined_df.sort_index(inplace=True)
                
                df_to_save = combined_df
            else:
                df_to_save = df
            
            # Save with parquet for efficiency
            df_to_save.to_parquet(cache_path)
            
        except Exception as e:
            print(f"⚠️  Warning: Could not save asset cache for {symbol}: {e}")

# ============================================================================
# TIER 1: FULLY PROCESSED DATA CACHE
# ============================================================================

class ProcessedDataCache:
    """Manages caching of fully processed RL-ready data"""
    
    def __init__(self, cache_dir: str = None):
        self.cache_dir = cache_dir or config.DATA_CACHE_DIR
        self.processed_cache_dir = os.path.join(self.cache_dir, "processed")
        os.makedirs(self.processed_cache_dir, exist_ok=True)
    
    def _generate_cache_key(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        timeframe: str,
        features: List[str],
        sequence_length: int
    ) -> str:
        """Generate unique cache key for processed data"""
        
        # Sort symbols for consistency
        sorted_symbols = sorted(symbols)
        sorted_features = sorted(features)
        
        # Create deterministic string
        key_components = [
            "_".join(sorted_symbols),
            start_date,
            end_date,
            timeframe,
            "_".join(sorted_features),
            str(sequence_length)
        ]
        
        key_string = "|".join(key_components)
        
        # Hash for cleaner filenames
        hash_obj = hashlib.sha256(key_string.encode('utf-8'))
        cache_key = hash_obj.hexdigest()[:16]  # Use first 16 chars
        
        return f"processed_{cache_key}.pkl"
    
    def get_cache_path(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        timeframe: str,
        features: List[str],
        sequence_length: int
    ) -> str:
        """Get full path for cache file"""
        cache_filename = self._generate_cache_key(
            symbols, start_date, end_date, timeframe, features, sequence_length
        )
        return os.path.join(self.processed_cache_dir, cache_filename)
    
    def load(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        timeframe: str,
        features: List[str],
        sequence_length: int
    ) -> Optional[Tuple[np.ndarray, pd.DataFrame, List[str]]]:
        """
        Try to load fully processed data from cache
        
        Returns:
            (market_frames, price_history, symbols) if cache hit, None otherwise
        """
        cache_path = self.get_cache_path(
            symbols, start_date, end_date, timeframe, features, sequence_length
        )
        
        if not os.path.exists(cache_path):
            return None
        
        try:
            print(f"🎯 TIER 1 CACHE HIT: Loading fully processed data from {cache_path}")
            
            with open(cache_path, 'rb') as f:
                cached_data = pickle.load(f)
            
            # Validate cache structure
            required_keys = ['market_frames', 'price_history', 'symbols', 'metadata']
            if not all(k in cached_data for k in required_keys):
                print("⚠️  Cache file invalid structure, ignoring")
                return None
            
            # Validate metadata matches request
            metadata = cached_data['metadata']
            if (metadata['timeframe'] != timeframe or
                metadata['sequence_length'] != sequence_length or
                sorted(metadata['features']) != sorted(features)):
                print("⚠️  Cache metadata mismatch, ignoring")
                return None
            
            print(f"✅ Successfully loaded processed data:")
            print(f"   - Market frames shape: {cached_data['market_frames'].shape}")
            print(f"   - Price history shape: {cached_data['price_history'].shape}")
            print(f"   - Symbols: {len(cached_data['symbols'])}")
            
            return (
                cached_data['market_frames'],
                cached_data['price_history'],
                cached_data['symbols']
            )
            
        except Exception as e:
            print(f"⚠️  Error loading cache: {e}")
            return None
    
    def save(
        self,
        market_frames: np.ndarray,
        price_history: pd.DataFrame,
        symbols: List[str],
        start_date: str,
        end_date: str,
        timeframe: str,
        features: List[str],
        sequence_length: int
    ):
        """Save fully processed data to cache"""
        
        cache_path = self.get_cache_path(
            symbols, start_date, end_date, timeframe, features, sequence_length
        )
        
        try:
            print(f"💾 TIER 1 CACHE SAVE: Saving fully processed data to {cache_path}")
            
            cache_data = {
                'market_frames': market_frames,
                'price_history': price_history,
                'symbols': symbols,
                'metadata': {
                    'start_date': start_date,
                    'end_date': end_date,
                    'timeframe': timeframe,
                    'features': features,
                    'sequence_length': sequence_length,
                    'cache_timestamp': datetime.now().isoformat(),
                    'num_symbols': len(symbols),
                    'frames_shape': market_frames.shape
                }
            }
            
            # Atomic write: write to temp file, then rename
            temp_path = cache_path + '.tmp'
            with open(temp_path, 'wb') as f:
                pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)
            
            # Atomic rename
            if os.path.exists(cache_path):
                os.remove(cache_path)
            os.rename(temp_path, cache_path)
            
            print(f"✅ Successfully saved processed data cache")
            
        except Exception as e:
            print(f"⚠️  Warning: Could not save processed cache: {e}")
            # Non-fatal, continue execution


class EnhancedDataManager:
    """
    Complete DataManager with TIER 2 asset caching AND parallel fetching preserved
    
    This is a drop-in replacement maintaining all parallelism
    """
    
    def __init__(self):
        self.cache_dir = config.DATA_CACHE_DIR
        self.asset_cache = AssetDataCache()
        
        # Your existing source methods
        self.sources = {
            'binance': self._fetch_binance_data,
            'alpaca': self._fetch_alpaca_data,
            'oanda': self._fetch_oanda_data,
            'yahoo': self._fetch_yahoo_data,
        }
        
        self.alpaca_api = None
        config.setup_directories()
        print(f"DataManager initialized with two-tier caching")
    
    def _fetch_and_process_symbol_parallel(self, args):
        """
        PARALLEL worker function with TIER 2 caching
        
        This preserves your existing parallelism while adding smart caching
        """
        symbol, timeframe, start_date, end_date = args
        
        for source in config.DataConfig.SOURCE_PRIORITY:
            if source not in self.sources:
                continue
            
            try:
                # Use TIER 2 cache-aware fetch
                raw_data = self._fetch_with_cache_tier2(
                    source, symbol, timeframe, start_date, end_date
                )
                
                if raw_data is not None and not raw_data.empty:
                    # Resample and forward-fill (your existing logic)
                    resample_rule = {
                        'Open': 'first', 'High': 'max', 'Low': 'min',
                        'Close': 'last', 'Volume': 'sum', 'symbol': 'first'
                    }
                    
                    resample_freq = timeframe[-1] if 'm' not in timeframe[-1] else timeframe[-1] + 'in'
                    resampled_data = raw_data.resample(resample_freq).agg(resample_rule)
                    resampled_data.ffill(inplace=True)
                    resampled_data['symbol'] = resampled_data['symbol'].ffill()
                    resampled_data.dropna(inplace=True)
                    
                    print(f"✓ Processed {symbol} from {source}")
                    return resampled_data
                    
            except Exception as e:
                print(f"⚠️  Could not process {symbol} from {source}: {e}")
        
        return None
    
    def get_market_data(self, symbols, timeframe: str, start_date, end_date):
        """
        Main data fetching method with PARALLEL execution AND TIER 2 caching
        
        This maintains your existing parallel ThreadPoolExecutor
        """
        from concurrent.futures import ThreadPoolExecutor
        
        all_data = []
        
        # Prepare arguments for parallel workers
        args_list = [(symbol, timeframe, start_date, end_date) for symbol in symbols]
        
        # PARALLEL EXECUTION (preserved!)
        with ThreadPoolExecutor(max_workers=max(min(10, len(symbols)), 1)) as executor:
            results = list(executor.map(self._fetch_and_process_symbol_parallel, args_list))
        
        # Filter successful results
        all_data = [res for res in results if res is not None and not res.empty]
        
        if not all_data:
            print("Warning: No data fetched for any symbol")
            return pd.DataFrame()
        
        # Concatenate and return
        combined_df = pd.concat(all_data)
        combined_df.sort_index(inplace=True)
        
        print(f"✅ Fetched {len(all_data)}/{len(symbols)} symbols successfully")
        return combined_df
    
    def _fetch_with_cache_tier2(
        self,
        source: str,
        symbol: str,
        timeframe: str,
        start_date: str,
        end_date: str
    ) -> pd.DataFrame:
        """
        TIER 2 cache-aware fetch method
        
        Handles:
        - Full cache hits (instant return)
        - Partial cache hits (fetch only missing ranges)
        - Cache misses (fetch all, then cache)
        """
        
        # Try TIER 2 cache
        cache_result = self.asset_cache.load(
            source, symbol, timeframe, start_date, end_date
        )
        
        if cache_result is not None:
            cached_df, missing_ranges = cache_result
            
            if not missing_ranges:
                # Full cache hit!
                print(f"  💾 TIER 2 HIT: {symbol} (cached)")
                return cached_df
            
            # Partial hit - fetch only missing ranges
            print(f"  ⚡ TIER 2 PARTIAL: {symbol} (fetching gaps)")
            
            newly_fetched = []
            for fetch_start, fetch_end in missing_ranges:
                api_df = self.sources[source](symbol, timeframe, fetch_start, fetch_end)
                
                if api_df is not None and not api_df.empty:
                    newly_fetched.append(api_df)
            
            if newly_fetched:
                # Merge cached + new data
                full_df = pd.concat([cached_df] + newly_fetched)
                full_df = full_df[~full_df.index.duplicated(keep='last')]
                full_df.sort_index(inplace=True)
                
                # Save merged data back to cache
                self.asset_cache.save(source, symbol, timeframe, full_df)
                
                # Return requested range
                start_dt = pd.to_datetime(start_date)
                end_dt = pd.to_datetime(end_date)
                return full_df[(full_df.index >= start_dt) & (full_df.index <= end_dt)]
            
            return cached_df
        
        # Cache miss - fetch everything
        print(f"  🌐 TIER 2 MISS: {symbol} (fetching from API)")
        
        api_df = self.sources[source](symbol, timeframe, start_date, end_date)
        
        if api_df is not None and not api_df.empty:
            # Save to cache for future use
            self.asset_cache.save(source, symbol, timeframe, api_df)
        
        return api_df
    
    def _get_alpaca_api(self):
        """Your existing method - unchanged"""
        if self.alpaca_api is None:
            import alpaca_trade_api as tradeapi
            self.alpaca_api = tradeapi.REST(
                config.ALPACA_PAPER_API_KEY,
                config.ALPACA_PAPER_SECRET_KEY,
                base_url=config.LiveTraderConfig.BROKER_CONFIGS['alpaca_paper']['paper_url']
            )
        return self.alpaca_api
    
    def _fetch_yahoo_data(self, symbol, timeframe, start_date, end_date):
        """
        Fetches historical data from Yahoo Finance for a SINGLE symbol.
        Useful for stocks and indices.
        """
        print(f"Fetching data for {symbol} from Yahoo Finance ({start_date} to {end_date})")
        
        # --- Convert symbol to Yahoo Finance format (e.g., BTC/USDT -> BTC-USD, AAPL -> AAPL) ---
        if '/' in symbol and 'USD' in symbol:
             yahoo_symbol = symbol.replace('/', '-').replace('USDT', '-USD')
        else:
             yahoo_symbol = symbol

        try:
            # Download data using yfinance
            df = yf.download(
                tickers=yahoo_symbol,
                start=start_date,
                end=end_date,
                interval=timeframe,
                progress=True, # Suppress download progress bar
                auto_adjust=True # Automatically adjusts for splits and dividends
            )

            if df.empty:
                print(f"No data returned from Yahoo Finance for {yahoo_symbol}.")
                return pd.DataFrame()

            # --- Format the DataFrame to match the system's requirements ---
            # Ensure the index is timezone-unaware for consistency
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            
            df.rename(columns={'Volume': 'Volume'}, inplace=True) 
            numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            df['symbol'] = symbol
            
            return df[numeric_cols + ['symbol']]

        except Exception as e:
            print(f"Could not fetch data for {yahoo_symbol} from Yahoo Finance: {e}")
            return pd.DataFrame()
    
    
    def _fetch_alpaca_data(self, symbol, timeframe, start_date, end_date):
        """
        Fetches historical data directly from the Alpaca API for a SINGLE stock symbol.
        """
        print(f"Fetching data for {symbol} from Alpaca API ({start_date} to {end_date})")
        api = self._get_alpaca_api()

        # Map project timeframe to Alpaca's TimeFrame enum/string
        timeframe_map = {
            '1m': TimeFrame.Minute, '5m': '5Min', '15m': '15Min', '30m': '30Min',
            '1h': TimeFrame.Hour, '4h': '4Hour', '1d': TimeFrame.Day
        }
        alpaca_timeframe = timeframe_map.get(timeframe)
        if not alpaca_timeframe:
            print(f"Unsupported timeframe '{timeframe}' for Alpaca. Defaulting to '1Day'.")
            alpaca_timeframe = TimeFrame.Day
        
        try:
            bars = api.get_bars(symbol, alpaca_timeframe, start_date, end_date, adjustment='raw').df
            
            if bars.empty:
                print(f"No data returned from Alpaca for {symbol}.")
                return pd.DataFrame()
            
            # Alpaca returns a tz-aware index, convert to naive to match other sources
            bars.index = bars.index.tz_localize(None)

            # Rename columns to match project standard
            bars.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'volume': 'Volume'}, inplace=True)
            
            # Ensure the symbol column is present
            bars['symbol'] = symbol
            
            return bars[['Open', 'High', 'Low', 'Close', 'Volume', 'symbol']]

        except Exception as e:
            print(f"Could not fetch data for {symbol} from Alpaca API: {e}")
            return pd.DataFrame()

    def _fetch_oanda_data(self, symbol, timeframe, start_date, end_date):
        """
        Placeholder for fetching forex data from OANDA.
        Currently redirects to Yahoo Finance which supports forex pairs (e.g., 'EURUSD=X').
        """
        print(f"Redirecting OANDA data request for {symbol} to Yahoo Finance.")
        oanda_to_yf_symbol = f"{symbol.replace('_', '')}=X"
        return self._fetch_yahoo_data(oanda_to_yf_symbol, timeframe, start_date, end_date)

    def _fetch_binance_data(self, symbol, timeframe, start_date, end_date):
        """
        Fetches historical k-line data from Binance for a SINGLE symbol.
        MODIFIED: Added a retry mechanism to handle transient network errors like DNS failures.
        """
        print(f"Fetching data for {symbol} from Binance API ({start_date} to {end_date})")
        api_symbol = symbol.replace('/', '')
        
        # Set a timeout and initialize the client
        requests_params = {"timeout": 15}
        client = Client(requests_params=requests_params)

        max_retries = 4
        backoff_factor = 1 # Start with a 1-second wait

        for attempt in range(max_retries):
            try:
                # Fetch the data from the API
                klines = client.get_historical_klines(
                    api_symbol,
                    timeframe if 'min' not in timeframe else timeframe[:-2],
                    start_date,
                    end_date
                )

                if not klines:
                    print(f"No data returned from Binance for {api_symbol} in the given range.")
                    return pd.DataFrame()

                # Create and process the DataFrame
                df = pd.DataFrame(klines, columns=['Open time', 'Open', 'High', 'Low', 'Close', 'Volume', 'Close time', 'Quote asset volume', 'Number of trades', 'Taker buy base asset volume', 'Taker buy quote asset volume', 'Ignore'])
                df['Open time'] = pd.to_datetime(df['Open time'], unit='ms')
                df.set_index('Open time', inplace=True)

                # Select and convert numeric columns
                numeric_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
                df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')

                # Use the original symbol (e.g., 'BTC/USDT') for consistency within the system
                df['symbol'] = symbol

                # A successful fetch returns the dataframe, breaking the retry loop
                return df[numeric_cols + ['symbol']]

            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                print(f"Network error on attempt {attempt + 1} for {api_symbol}: {e}")
                if attempt < max_retries - 1:
                    print(f"Retrying in {backoff_factor} seconds...")
                    time.sleep(backoff_factor)
                    backoff_factor *= 2  # Exponential backoff
                else:
                    print(f"Could not fetch data for {api_symbol} from Binance after {max_retries} attempts.")
                    return pd.DataFrame()
            except Exception as e:
                print(f"Could not fetch historical data for {api_symbol} from Binance: {e}")
                return pd.DataFrame()  # Return an empty DataFrame on other failures
        
        return pd.DataFrame() # Reached if all retries fail

    def discover_symbols(self, source ='binance', top_n=10):
        """Dynamically discovers popular and valid symbols from a given source."""
        symbol_manager = get_symbol_manager()
        
        try:
            required_start_date = datetime.strptime(config.DataConfig.START_DATE_TRAIN, '%Y-%m-%d')
        except ValueError:
            print(f"Error: Invalid START_DATE_TRAIN format: {config.DataConfig.START_DATE_TRAIN}. Use YYYY-MM-DD.")
            return []

        # --- SYMBOL DISCOVERY FOR ALPACA (STOCKS) ---
        if source == 'alpaca':
            print(f"Discovering top {top_n} tradable stock symbols from Alpaca...")
            api = self._get_alpaca_api()
            try:
                assets = api.list_assets(status='active', asset_class=config.LiveTraderConfig.BROKER_CONFIGS["alpaca_main"]["asset_class"])
                tradable_assets = [a for a in assets if a.tradable and a.exchange == 'NASDAQ']
                print(f"Found {len(tradable_assets)} tradable NASDAQ assets. Validating history...")
                
                validated_symbols = []
                # Check a subset for efficiency, as checking all is slow
                for asset in tradable_assets[:top_n * 5]: 
                    if len(validated_symbols) >= top_n: break
                    if asset.symbol in symbol_manager.get_all_symbols(): continue
                    
                    try:
                        # Check for data existence around the training start date
                        test_data = self._fetch_alpaca_data(asset.symbol, '1d', config.DataConfig.START_DATE_TRAIN, (required_start_date + pd.Timedelta(days=5)).strftime('%Y-%m-%d'))
                        if test_data is not None and not test_data.empty:
                            print(f"  [SUCCESS] {asset.symbol} has sufficient historical data.")
                            validated_symbols.append(asset.symbol)
                        else:
                            print(f"  [SKIPPED] {asset.symbol} has no data for {config.DataConfig.START_DATE_TRAIN}.")
                        time.sleep(0.1) # Respect API rate limits
                    except Exception as e:
                        print(f"  [ERROR] Could not validate {asset.symbol}: {e}")
                
                print(f"\nFinal discovered and validated Alpaca symbols: {validated_symbols}")
                return validated_symbols
            except Exception as e:
                print(f"Could not discover symbols from Alpaca: {e}")
                return []

        # --- SYMBOL DISCOVERY FOR BINANCE (CRYPTO) ---
        elif source == 'binance': 
            print(f"Discovering top {top_n} USDT symbols from Binance by 24h volume...")
            try:
                tickers = requests.get("https://api.binance.com/api/v3/ticker/24hr", timeout=10).json()
                usdt_tickers = [t for t in tickers if t['symbol'].endswith('USDT') and 'UP' not in t['symbol'] and 'DOWN' not in t['symbol']]
                usdt_tickers.sort(key=lambda x: float(x['quoteVolume']), reverse=True)
                
                print(f"Validating symbols to ensure data exists since {required_start_date.date()}...")
                validated_symbols = []
                binance_client = Client()
                for ticker in usdt_tickers:
                    if len(validated_symbols) >= top_n: break
                    symbol = ticker['symbol']
                    if symbol in symbol_manager.get_all_symbols(): continue
                    try:
                        klines = binance_client.get_historical_klines(symbol, Client.KLINE_INTERVAL_1DAY, config.DataConfig.START_DATE_TRAIN, limit=1)
                        if klines:
                            print(f"  [SUCCESS] {symbol} has sufficient historical data.")
                            validated_symbols.append(symbol)
                        else:
                            print(f"  [SKIPPED] {symbol} is too new.")
                        time.sleep(0.2)
                    except Exception:
                        continue
                print(f"\nFinal discovered and validated Binance symbols: {validated_symbols}")
                return validated_symbols
            except Exception as e:
                print(f"Could not discover symbols from Binance: {e}")
                return []
                
        else:
            print(f"Symbol discovery not implemented for source: {source}")
            return []

# ============================================================================
# CACHE MANAGEMENT UTILITIES
# ============================================================================

class CacheManager:
    """Utility class for managing and cleaning caches"""
    
    def __init__(self, cache_dir: str = None):
        self.cache_dir = cache_dir or config.DATA_CACHE_DIR
        self.processed_cache = ProcessedDataCache(cache_dir)
        self.asset_cache = AssetDataCache(cache_dir)
    
    def get_cache_stats(self) -> Dict:
        """Get statistics about cache usage"""
        
        processed_dir = self.processed_cache.processed_cache_dir
        asset_dir = self.asset_cache.asset_cache_dir
        
        def get_dir_size(directory):
            total = 0
            for entry in os.scandir(directory):
                if entry.is_file():
                    total += entry.stat().st_size
            return total
        
        stats = {
            'processed_cache': {
                'count': len(os.listdir(processed_dir)),
                'size_mb': get_dir_size(processed_dir) / (1024 * 1024)
            },
            'asset_cache': {
                'count': len(os.listdir(asset_dir)),
                'size_mb': get_dir_size(asset_dir) / (1024 * 1024)
            },
            'total_size_mb': (
                get_dir_size(processed_dir) + get_dir_size(asset_dir)
            ) / (1024 * 1024)
        }
        
        return stats
    
    def clear_old_caches(self, days: int = 30):
        """Delete cache files older than specified days"""
        
        import time
        cutoff_time = time.time() - (days * 86400)
        
        deleted_count = 0
        for cache_dir in [self.processed_cache.processed_cache_dir,
                         self.asset_cache.asset_cache_dir]:
            for filename in os.listdir(cache_dir):
                filepath = os.path.join(cache_dir, filename)
                if os.path.getmtime(filepath) < cutoff_time:
                    os.remove(filepath)
                    deleted_count += 1
        
        print(f"Deleted {deleted_count} old cache files")
    
    def clear_all_caches(self):
        """Clear all caches (use with caution!)"""
        
        import shutil
        
        for cache_dir in [self.processed_cache.processed_cache_dir,
                         self.asset_cache.asset_cache_dir]:
            shutil.rmtree(cache_dir)
            os.makedirs(cache_dir)
        
        print("All caches cleared")


class AbstractBroker(ABC):
    """Abstract Base Class for all broker implementations."""
    @abstractmethod
    def connect(self): pass
    @abstractmethod
    def get_account_summary(self, current_prices: Dict) -> Dict: pass
    @abstractmethod
    def get_positions(self) -> Dict: pass
    @abstractmethod
    def create_order(self, symbol: str, order_type: str, quantity: float, price: float = None) -> Dict: pass

class PaperBrokerInMemory(AbstractBroker):
    """
    A functional paper trading broker that simulates trades.
    It manages an account, holdings, and open orders in memory.
    """
    def __init__(self, account_id: str, initial_balance: float, symbols_to_trade: List[str]):
        self.account_id = account_id
        self.broker_config = config.LiveTraderConfig.BROKER_CONFIGS.get(account_id)
        if not self.broker_config:
            raise ValueError(f"Account ID '{account_id}' not found in config.")

        self.balance = initial_balance
        self.initial_balance = initial_balance
        self.holdings = {symbol: 0.0 for symbol in symbols_to_trade}
        self.open_orders = []
        self.trade_history = []
        self.order_id_counter = 0
        print(f"PaperBroker initialized for account '{self.account_id}'.")

    def connect(self):
        print(f"Connecting PaperBroker for account {self.account_id}...")
        # No real connection needed for paper trading
        print("PaperBroker connected successfully.")

    def get_portfolio_value(self, current_prices: Dict[str, float]) -> float:
        """Calculates the total value of the portfolio."""
        holdings_value = sum(
            self.holdings[symbol] * current_prices.get(symbol, 0)
            for symbol in self.holdings
        )
        return self.balance + holdings_value

    def get_account_summary(self, current_prices: Dict[str, float]) -> Dict[str, Any]:
        """Provides a summary of the account status."""
        portfolio_value = self.get_portfolio_value(current_prices)
        return {
            "account_id": self.account_id,
            "balance": self.balance,
            "portfolio_value": portfolio_value,
            "unrealized_pnl": portfolio_value - self.initial_balance,
            "open_orders_count": len(self.open_orders)
        }

    def get_positions(self) -> Dict[str, float]:
        """Returns the current holdings."""
        return self.holdings.copy()

    def create_order(self, symbol: str, order_type: str, quantity: float, price: float = None) -> Dict[str, Any]:
        """
        Creates a new simulated order.
        For market orders, price is None. For limit orders, price is specified.
        """
        if order_type not in ['buy', 'sell']:
            print(f"Error: Invalid order type '{order_type}'")
            return {"status": "REJECTED", "reason": "Invalid order type"}

        self.order_id_counter += 1
        order = {
            "order_id": self.order_id_counter,
            "symbol": symbol,
            "type": order_type,
            "quantity": quantity,
            "price": price, # Limit price
            "status": "OPEN"
        }
        self.open_orders.append(order)
        print(f"--- ORDER PLACED --- | ID: {order['order_id']} | {order['type'].upper()} {order['quantity']:.6f} {order['symbol']} @ ${order['price'] if order['price'] else 'Market'}")
        return {"status": "ACCEPTED", "order": order}

    def check_order_fills(self, live_data: Dict[str, Any]):
        """
        Checks open orders against live market data to simulate fills.
        'live_data' is the candle data from the WebSocket.
        """
        symbol = live_data['s']
        low_price = float(live_data['k']['l'])
        high_price = float(live_data['k']['h'])
        
        # Important: operate on a copy when iterating and modifying a list
        for order in list(self.open_orders):
            if order['symbol'] == symbol:
                fill_price = None
                
                # Check for limit buy fills
                if order['type'] == 'buy' and order['price'] and low_price <= order['price']:
                    fill_price = order['price'] # Assume fill at limit price
                    cost = fill_price * order['quantity'] * (1 + config.TrainingConfig.TRANSACTION_FEE_PERCENT)
                    if self.balance >= cost:
                        self.balance -= cost
                        self.holdings[symbol] += order['quantity']
                    else:
                        print(f"Order {order['order_id']} skipped: Insufficient balance.")
                        continue # Skip to next order
                
                # Check for limit sell fills
                elif order['type'] == 'sell' and order['price'] and high_price >= order['price']:
                    fill_price = order['price']
                    if self.holdings[symbol] >= order['quantity']:
                        revenue = fill_price * order['quantity'] * (1 - config.TrainingConfig.TRANSACTION_FEE_PERCENT)
                        self.balance += revenue
                        self.holdings[symbol] -= order['quantity']
                    else:
                        print(f"Order {order['order_id']} skipped: Insufficient holdings.")
                        continue # Skip to next order

                if fill_price:
                    self._finalize_filled_order(order, fill_price)

    def _finalize_filled_order(self, order: Dict[str, Any], fill_price: float):
        """Moves a filled order to history and removes it from open orders."""
        order['status'] = 'FILLED'
        order['fill_price'] = fill_price
        order['timestamp'] = datetime.now()
        self.trade_history.append(order)
        self.open_orders.remove(order)
        print(f"--- ORDER FILLED --- | ID: {order['order_id']} | {order['type'].upper()} {order['quantity']:.6f} {order['symbol']} @ ${fill_price:.2f}")


class BinanceTestnetBroker(AbstractBroker):
    """A broker that connects to the Binance Testnet for paper trading."""
    def __init__(self, account_id: str):
        self.account_id = account_id
        self.broker_config = config.LiveTraderConfig.BROKER_CONFIGS.get(account_id)
        if not self.broker_config:
            raise ValueError(f"Account ID '{account_id}' not found in config.")
        self.client = None

    def connect(self):
        print("Connecting to Binance Testnet...")
        try:
            self.client = Client(
                self.broker_config['api_key'],
                self.broker_config['api_secret'],
                testnet=True
            )
            # Test connection
            self.client.ping()
            print("Binance Testnet connection successful.")
        except Exception as e:
            print(f"FATAL: Could not connect to Binance Testnet: {e}")
            raise

    def get_account_summary(self, current_prices: Dict = None) -> Dict:
        """Fetches account summary from the Testnet."""
        try:
            info = self.client.get_account()
            balances = {b['asset']: float(b['free']) for b in info['balances'] if float(b['free']) > 0}
            return {
                "account_id": self.account_id,
                "balances": balances,
                "can_trade": info['canTrade']
            }
        except Exception as e:
            print(f"Error fetching account summary: {e}")
            return {}
        
    def get_positions(self) -> Dict[str, float]:
        """Convenience method to get balances."""
        summary = self.get_account_summary()
        return summary.get('balances', {})

    def create_order(self, symbol: str, order_type: str, quantity: float, price: float = None) -> Dict:
        """Places a real order on the Binance Testnet."""
        print(f"--- PLACING TESTNET ORDER --- | {order_type.upper()} {quantity:.6f} {symbol}")
        try:
            if order_type.lower() == 'buy':
                order = self.client.create_test_order(
                    symbol=symbol,
                    side=Client.SIDE_BUY,
                    type=Client.ORDER_TYPE_MARKET,
                    quantity=quantity
                )
            elif order_type.lower() == 'sell':
                order = self.client.create_test_order(
                    symbol=symbol,
                    side=Client.SIDE_SELL,
                    type=Client.ORDER_TYPE_MARKET,
                    quantity=quantity
                )
            else:
                return {"status": "REJECTED", "reason": "Invalid order type"}
            
            print("--- TESTNET ORDER ACCEPTED ---")
            return order
        except Exception as e:
            print(f"--- TESTNET ORDER FAILED: {e} ---")
            return {"status": "FAILED", "reason": str(e)}

class BinanceBroker(AbstractBroker):
    """A broker that connects to the main Binance exchange for live trading."""
    def __init__(self, account_id: str):
        self.account_id = account_id
        self.broker_config = config.LiveTraderConfig.BROKER_CONFIGS.get(account_id)
        if not self.broker_config:
            raise ValueError(f"Account ID '{account_id}' not found in config.")
        self.client = None

    def connect(self):
        print("--- WARNING: Connecting to LIVE Binance account. REAL funds will be used. ---")
        try:
            self.client = Client(
                self.broker_config['api_key'],
                self.broker_config['api_secret'],
                testnet=False  # Connect to the main exchange
            )
            # Test connection
            self.client.ping()
            print("Binance Mainnet connection successful.")
        except Exception as e:
            print(f"FATAL: Could not connect to Binance Mainnet: {e}")
            raise

    def get_account_summary(self, current_prices: Dict = None) -> Dict:
        """Fetches account summary from the Mainnet."""
        try:
            info = self.client.get_account()
            balances = {b['asset']: float(b['free']) for b in info['balances'] if float(b['free']) > 0}
            return {
                "account_id": self.account_id,
                "balances": balances,
                "can_trade": info['canTrade']
            }
        except Exception as e:
            print(f"Error fetching account summary: {e}")
            return {}

    def get_positions(self) -> Dict[str, float]:
        """Convenience method to get account balances."""
        summary = self.get_account_summary()
        return summary.get('balances', {})

    def create_order(self, symbol: str, order_type: str, quantity: float, price: float = None) -> Dict:
        """Places a real market order on the Binance Mainnet."""
        print(f"--- PLACING LIVE ORDER --- | {order_type.upper()} {quantity:.6f} {symbol}")
        try:
            if order_type.lower() == 'buy':
                # This places a real market buy order
                order = self.client.order_market_buy(
                    symbol=symbol,
                    quantity=quantity
                )
            elif order_type.lower() == 'sell':
                # This places a real market sell order
                order = self.client.order_market_sell(
                    symbol=symbol,
                    quantity=quantity
                )
            else:
                return {"status": "REJECTED", "reason": "Invalid order type"}
            
            print("--- LIVE ORDER ACCEPTED ---")
            print(order)
            return order
        except Exception as e:
            print(f"--- LIVE ORDER FAILED: {e} ---")
            return {"status": "FAILED", "reason": str(e)}

class AlpacaPaperBroker(AbstractBroker):
    """A broker that connects to Alpaca for stock trading."""
    def __init__(self, account_id: str):
        self.account_id = account_id
        self.broker_config = config.LiveTraderConfig.BROKER_CONFIGS.get(account_id)
        if not self.broker_config:
            raise ValueError(f"Account ID '{account_id}' not found in config.")
        self.client = None

    def connect(self):
        print("--- Connecting to Alpaca Paper Trading Account ---")
        try:
            self.client = tradeapi.REST(
                self.broker_config['api_key'],
                self.broker_config['api_secret'],
                base_url=self.broker_config['paper_url'], # Use the paper trading URL
                api_version='v2'
            )
            account = self.client.get_account()
            print(f"Alpaca connection successful. Account: {account.account_number}")
        except Exception as e:
            print(f"FATAL: Could not connect to Alpaca: {e}")
            raise

    def get_account_summary(self, current_prices: Dict = None) -> Dict:
        """Fetches account summary from Alpaca."""
        try:
            account = self.client.get_account()
            return {
                "account_id": self.account_id,
                "portfolio_value": float(account.portfolio_value),
                "cash": float(account.cash),
                "can_trade": account.trading_blocked == False
            }
        except Exception as e:
            print(f"Error fetching Alpaca account summary: {e}")
            return {}

    def get_positions(self) -> Dict[str, float]:
        """Fetches current positions from Alpaca."""
        positions = self.client.list_positions()
        # Alpaca returns a list of Position objects, convert to a dict
        return {p.symbol: float(p.qty) for p in positions}

    def create_order(self, symbol: str, order_type: str, quantity: float, price: float = None) -> Dict:
        """Places a market order on Alpaca."""
        print(f"--- PLACING ALPACA ORDER --- | {order_type.upper()} {quantity} {symbol}")
        try:
            order = self.client.submit_order(
                symbol=symbol,
                qty=quantity,
                side=order_type.lower(),
                type='market',
                time_in_force='day' # Good 'til canceled: 'gtc'
            )
            print("--- ALPACA ORDER ACCEPTED ---")
            return {"status": "ACCEPTED", "order_id": order.id}
        except Exception as e:
            print(f"--- ALPACA ORDER FAILED: {e} ---")
            return {"status": "FAILED", "reason": str(e)}

class AlpacaBroker(AbstractBroker):
    """A broker that connects to a live Alpaca trading account."""
    def __init__(self, account_id: str):
        self.account_id = account_id
        self.broker_config = config.LiveTraderConfig.BROKER_CONFIGS.get(account_id)
        if not self.broker_config:
            raise ValueError(f"Account ID '{account_id}' not found in config.")
        self.client = None

    def connect(self):
        print("--- WARNING: Connecting to LIVE Alpaca account. REAL funds will be used. ---")
        try:
            self.client = tradeapi.REST(
                self.broker_config['api_key'],
                self.broker_config['api_secret'],
                base_url=self.broker_config['live_url'],
                api_version='v2'
            )
            account = self.client.get_account()
            print(f"Alpaca live connection successful. Account: {account.account_number}")
        except Exception as e:
            print(f"FATAL: Could not connect to live Alpaca account: {e}")
            raise

    def get_account_summary(self, current_prices: Dict = None) -> Dict:
        """Fetches live account summary from Alpaca."""
        try:
            account = self.client.get_account()
            return {
                "account_id": self.account_id,
                "portfolio_value": float(account.portfolio_value),
                "cash": float(account.cash),
                "can_trade": not account.trading_blocked
            }
        except Exception as e:
            print(f"Error fetching Alpaca live account summary: {e}")
            return {}

    def get_positions(self) -> Dict[str, float]:
        """Fetches current live positions from Alpaca."""
        positions = self.client.list_positions()
        return {p.symbol: float(p.qty) for p in positions}

    def create_order(self, symbol: str, order_type: str, quantity: float, price: float = None) -> Dict:
        """Places a real market order on Alpaca."""
        print(f"--- PLACING LIVE ALPACA ORDER --- | {order_type.upper()} {quantity} {symbol}")
        try:
            order = self.client.submit_order(
                symbol=symbol,
                qty=quantity,
                side=order_type.lower(),
                type='market',
                time_in_force='day'
            )
            print("--- LIVE ALPACA ORDER ACCEPTED ---")
            return {"status": "ACCEPTED", "order_id": order.id}
        except Exception as e:
            print(f"--- LIVE ALPACA ORDER FAILED: {e} ---")
            return {"status": "FAILED", "reason": str(e)}

class OANDAPaperBroker(AbstractBroker):
    """A broker that connects to OANDA's practice (paper) trading environment for forex trading."""
    
    def __init__(self, account_id: str):
        self.account_id = account_id
        self.broker_config = config.LiveTraderConfig.BROKER_CONFIGS.get(account_id)
        if not self.broker_config:
            raise ValueError(f"Account ID '{account_id}' not found in config.")
        
        self.api_token = self.broker_config['access_token']
        self.account_number = self.broker_config['account_id']
        self.environment = self.broker_config['environment']  # 'practice' or 'live'
        
        # Set API endpoints based on environment
        if self.environment == 'practice':
            self.api_url = "https://api-fxpractice.oanda.com"
            self.stream_url = "https://stream-fxpractice.oanda.com"
        else:
            self.api_url = "https://api-fxtrade.oanda.com"
            self.stream_url = "https://stream-fxtrade.oanda.com"
        
        self.headers = {
            'Authorization': f'Bearer {self.api_token}',
            'Content-Type': 'application/json'
        }
        
        self.client = None  # OANDA uses REST API directly

    def connect(self):
        """Verify connection to OANDA API."""
        print(f"--- Connecting to OANDA {self.environment.capitalize()} Account ---")
        try:
            # Test connection by fetching account details
            response = requests.get(
                f"{self.api_url}/v3/accounts/{self.account_number}",
                headers=self.headers,
                timeout=10
            )
            
            if response.status_code == 200:
                account_data = response.json()
                account_info = account_data.get('account', {})
                print(f"OANDA connection successful. Account: {account_info.get('id')}")
                print(f"Currency: {account_info.get('currency')}")
                print(f"Balance: {account_info.get('balance')}")
            else:
                raise Exception(f"Failed to connect: {response.status_code} - {response.text}")
                
        except Exception as e:
            print(f"FATAL: Could not connect to OANDA: {e}")
            raise

    def get_account_summary(self, current_prices: Dict = None) -> Dict:
        """Fetches account summary from OANDA."""
        try:
            response = requests.get(
                f"{self.api_url}/v3/accounts/{self.account_number}/summary",
                headers=self.headers,
                timeout=10
            )
            
            if response.status_code != 200:
                print(f"Error fetching account summary: {response.status_code}")
                return {}
            
            data = response.json()
            account = data.get('account', {})
            
            return {
                "account_id": self.account_id,
                "balance": float(account.get('balance', 0)),
                "nav": float(account.get('NAV', 0)),  # Net Asset Value
                "unrealized_pl": float(account.get('unrealizedPL', 0)),
                "realized_pl": float(account.get('pl', 0)),
                "margin_used": float(account.get('marginUsed', 0)),
                "margin_available": float(account.get('marginAvailable', 0)),
                "open_trade_count": int(account.get('openTradeCount', 0)),
                "open_position_count": int(account.get('openPositionCount', 0)),
                "currency": account.get('currency', 'USD'),
                "can_trade": True
            }
            
        except Exception as e:
            print(f"Error fetching OANDA account summary: {e}")
            return {}

    def get_positions(self) -> Dict[str, float]:
        """Fetches current open positions from OANDA."""
        try:
            response = requests.get(
                f"{self.api_url}/v3/accounts/{self.account_number}/openPositions",
                headers=self.headers,
                timeout=10
            )
            
            if response.status_code != 200:
                print(f"Error fetching positions: {response.status_code}")
                return {}
            
            data = response.json()
            positions = data.get('positions', [])
            
            # Convert OANDA positions to dict format
            position_dict = {}
            for pos in positions:
                instrument = pos.get('instrument')
                
                # Get long and short units
                long_units = float(pos.get('long', {}).get('units', 0))
                short_units = float(pos.get('short', {}).get('units', 0))
                
                # Net position (long - short)
                net_units = long_units + short_units  # short_units is already negative
                
                if net_units != 0:
                    position_dict[instrument] = net_units
            
            return position_dict
            
        except Exception as e:
            print(f"Error fetching OANDA positions: {e}")
            return {}

    def create_order(self, symbol: str, order_type: str, quantity: float, price: float = None) -> Dict:
        """
        Places an order on OANDA.
        
        Args:
            symbol: Instrument (e.g., 'EUR_USD', 'GBP_USD')
            order_type: 'buy' or 'sell'
            quantity: Number of units (can be fractional)
            price: Limit price (optional, uses market order if None)
        """
        print(f"--- PLACING OANDA ORDER --- | {order_type.upper()} {quantity} {symbol}")
        
        try:
            # Format symbol for OANDA (use underscore separator)
            oanda_symbol = symbol.replace('/', '_').replace('-', '_')
            
            # Determine units (OANDA uses positive for buy, negative for sell)
            units = abs(quantity) if order_type.lower() == 'buy' else -abs(quantity)
            
            # Build order request
            order_data = {
                "order": {
                    "instrument": oanda_symbol,
                    "units": str(int(units)),  # OANDA expects string for units
                    "type": "LIMIT" if price else "MARKET",
                    "timeInForce": "FOK",  # Fill or Kill
                    "positionFill": "DEFAULT"
                }
            }
            
            # Add price for limit orders
            if price:
                order_data["order"]["price"] = str(round(price, 5))
            
            # Submit order
            response = requests.post(
                f"{self.api_url}/v3/accounts/{self.account_number}/orders",
                headers=self.headers,
                json=order_data,
                timeout=10
            )
            
            if response.status_code in [200, 201]:
                result = response.json()
                order_fill = result.get('orderFillTransaction', {})
                order_create = result.get('orderCreateTransaction', {})
                
                print("--- OANDA ORDER ACCEPTED ---")
                return {
                    "status": "ACCEPTED",
                    "order_id": order_create.get('id') or order_fill.get('id'),
                    "fill_price": order_fill.get('price'),
                    "units_filled": order_fill.get('units')
                }
            else:
                error_msg = response.json().get('errorMessage', response.text)
                print(f"--- OANDA ORDER FAILED: {error_msg} ---")
                return {"status": "FAILED", "reason": error_msg}
                
        except Exception as e:
            print(f"--- OANDA ORDER FAILED: {e} ---")
            return {"status": "FAILED", "reason": str(e)}
    
    def get_instruments(self) -> list:
        """Get list of tradeable instruments."""
        try:
            response = requests.get(
                f"{self.api_url}/v3/accounts/{self.account_number}/instruments",
                headers=self.headers,
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                instruments = data.get('instruments', [])
                return [inst.get('name') for inst in instruments]
            return []
            
        except Exception as e:
            print(f"Error fetching instruments: {e}")
            return []
    
    def get_candles(self, instrument: str, granularity: str = 'M1', count: int = 10) -> list:
        """
        Fetch historical candles for an instrument.
        
        Args:
            instrument: e.g., 'EUR_USD'
            granularity: 'M1', 'M5', 'H1', 'D' etc.
            count: Number of candles to fetch
        """
        try:
            params = {
                'granularity': granularity,
                'count': count
            }
            
            response = requests.get(
                f"{self.api_url}/v3/instruments/{instrument}/candles",
                headers=self.headers,
                params=params,
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                return data.get('candles', [])
            return []
            
        except Exception as e:
            print(f"Error fetching candles: {e}")
            return []


class OANDABroker(AbstractBroker):
    """A broker that connects to OANDA's live trading environment."""
    
    def __init__(self, account_id: str):
        self.account_id = account_id
        self.broker_config = config.LiveTraderConfig.BROKER_CONFIGS.get(account_id)
        if not self.broker_config:
            raise ValueError(f"Account ID '{account_id}' not found in config.")
        
        self.api_token = self.broker_config['access_token']
        self.account_number = self.broker_config['account_id']
        self.environment = 'live'
        
        # Live trading endpoints
        self.api_url = "https://api-fxtrade.oanda.com"
        self.stream_url = "https://stream-fxtrade.oanda.com"
        
        self.headers = {
            'Authorization': f'Bearer {self.api_token}',
            'Content-Type': 'application/json'
        }
        
        self.client = None

    def connect(self):
        """Verify connection to OANDA live API."""
        print("--- WARNING: Connecting to LIVE OANDA account. REAL funds will be used. ---")
        try:
            response = requests.get(
                f"{self.api_url}/v3/accounts/{self.account_number}",
                headers=self.headers,
                timeout=10
            )
            
            if response.status_code == 200:
                account_data = response.json()
                account_info = account_data.get('account', {})
                print(f"OANDA live connection successful. Account: {account_info.get('id')}")
                print(f"Currency: {account_info.get('currency')}")
                print(f"Balance: {account_info.get('balance')}")
            else:
                raise Exception(f"Failed to connect: {response.status_code} - {response.text}")
                
        except Exception as e:
            print(f"FATAL: Could not connect to OANDA live: {e}")
            raise

    def get_account_summary(self, current_prices: Dict = None) -> Dict:
        """Fetches account summary from OANDA live."""
        try:
            response = requests.get(
                f"{self.api_url}/v3/accounts/{self.account_number}/summary",
                headers=self.headers,
                timeout=10
            )
            
            if response.status_code != 200:
                return {}
            
            data = response.json()
            account = data.get('account', {})
            
            return {
                "account_id": self.account_id,
                "balance": float(account.get('balance', 0)),
                "nav": float(account.get('NAV', 0)),
                "unrealized_pl": float(account.get('unrealizedPL', 0)),
                "realized_pl": float(account.get('pl', 0)),
                "margin_used": float(account.get('marginUsed', 0)),
                "margin_available": float(account.get('marginAvailable', 0)),
                "currency": account.get('currency', 'USD'),
                "can_trade": True
            }
            
        except Exception as e:
            print(f"Error fetching OANDA live account summary: {e}")
            return {}

    def get_positions(self) -> Dict[str, float]:
        """Fetches current open positions from OANDA live."""
        try:
            response = requests.get(
                f"{self.api_url}/v3/accounts/{self.account_number}/openPositions",
                headers=self.headers,
                timeout=10
            )
            
            if response.status_code != 200:
                return {}
            
            data = response.json()
            positions = data.get('positions', [])
            
            position_dict = {}
            for pos in positions:
                instrument = pos.get('instrument')
                long_units = float(pos.get('long', {}).get('units', 0))
                short_units = float(pos.get('short', {}).get('units', 0))
                net_units = long_units + short_units
                
                if net_units != 0:
                    position_dict[instrument] = net_units
            
            return position_dict
            
        except Exception as e:
            print(f"Error fetching OANDA live positions: {e}")
            return {}

    def create_order(self, symbol: str, order_type: str, quantity: float, price: float = None) -> Dict:
        """Places a LIVE order on OANDA."""
        print(f"--- PLACING LIVE OANDA ORDER --- | {order_type.upper()} {quantity} {symbol}")
        
        try:
            oanda_symbol = symbol.replace('/', '_').replace('-', '_')
            units = abs(quantity) if order_type.lower() == 'buy' else -abs(quantity)
            
            order_data = {
                "order": {
                    "instrument": oanda_symbol,
                    "units": str(int(units)),
                    "type": "LIMIT" if price else "MARKET",
                    "timeInForce": "FOK",
                    "positionFill": "DEFAULT"
                }
            }
            
            if price:
                order_data["order"]["price"] = str(round(price, 5))
            
            response = requests.post(
                f"{self.api_url}/v3/accounts/{self.account_number}/orders",
                headers=self.headers,
                json=order_data,
                timeout=10
            )
            
            if response.status_code in [200, 201]:
                result = response.json()
                order_fill = result.get('orderFillTransaction', {})
                order_create = result.get('orderCreateTransaction', {})
                
                print("--- LIVE OANDA ORDER ACCEPTED ---")
                return {
                    "status": "ACCEPTED",
                    "order_id": order_create.get('id') or order_fill.get('id'),
                    "fill_price": order_fill.get('price'),
                    "units_filled": order_fill.get('units')
                }
            else:
                error_msg = response.json().get('errorMessage', response.text)
                print(f"--- LIVE OANDA ORDER FAILED: {error_msg} ---")
                return {"status": "FAILED", "reason": error_msg}
                
        except Exception as e:
            print(f"--- LIVE OANDA ORDER FAILED: {e} ---")
            return {"status": "FAILED", "reason": str(e)}