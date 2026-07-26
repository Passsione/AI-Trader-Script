"""
Contains classes for processing data for Supervised and Reinforcement Learning.
The core logic remains the same, but it's now used within the new data pipeline.
A helper function `add_technical_indicators` is added for clarity.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import config
import pickle
import hashlib
import os
from datetime import datetime 
from concurrent.futures import ProcessPoolExecutor
from typing import List, Dict, Tuple, Optional
from symbol_manager import get_symbol_manager

def _calculate_indicators_for_group(group: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates all technical indicators for a single symbol's DataFrame.
    This function is designed to be called by a ProcessPoolExecutor.
    """
    group = group.copy()
    
    if 'SMA_20' in config.DataConfig.FEATURES:
        group['SMA_20'] = group['Close'].rolling(window=20, min_periods=1).mean()
        
    if 'RSI_14' in config.DataConfig.FEATURES:
        delta = group['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14, min_periods=1).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14, min_periods=1).mean()
        rs = gain / (loss + 1e-8)
        group['RSI_14'] = 100 - (100 / (1 + rs))

    if 'MACD' in config.DataConfig.FEATURES:
        ema_12 = group['Close'].ewm(span=12, adjust=False).mean()
        ema_26 = group['Close'].ewm(span=26, adjust=False).mean()
        group['MACD'] = ema_12 - ema_26

    if 'Upper_BB' in config.DataConfig.FEATURES or 'Lower_BB' in config.DataConfig.FEATURES:
        sma_20 = group['Close'].rolling(window=20, min_periods=1).mean()
        std_20 = group['Close'].rolling(window=20, min_periods=1).std().fillna(0)
        group['Upper_BB'] = sma_20 + (std_20 * 2)
        group['Lower_BB'] = sma_20 - (std_20 * 2)

    
        
    return group

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a set of technical indicators to the dataframe in PARALLEL.
    """
    print("Calculating technical indicators...")
    df = df.copy()
    df.sort_index(inplace=True)

    # --- ADD TIME-BASED FEATURES (vectorized, no need to parallelize) ---
    if isinstance(df.index, pd.DatetimeIndex):
        if any(f in config.DataConfig.FEATURES for f in ['minute_sin', 'minute_cos']):
            print("Adding cyclical minute features...")
            minute = df.index.minute
            df['minute_sin'] = np.sin(2 * np.pi * minute / 60)
            df['minute_cos'] = np.cos(2 * np.pi * minute / 60)
        if any(f in config.DataConfig.FEATURES for f in ['hour_sin', 'hour_cos']):
                print("Adding cyclical hour features...")
                hour = df.index.hour
                df['hour_sin'] = np.sin(2 * np.pi * hour / 24)
                df['hour_cos'] = np.cos(2 * np.pi * hour / 24)
        if any(f in config.DataConfig.FEATURES for f in ['day_of_week_sin', 'day_of_week_cos']):
            print("Adding cyclical day of week features...")
            day_of_week = df.index.dayofweek # Monday=0, Sunday=6
            df['day_of_week_sin'] = np.sin(2 * np.pi * day_of_week / 7)
            df['day_of_week_cos'] = np.cos(2 * np.pi * day_of_week / 7)

        if any(f in config.DataConfig.FEATURES for f in ['day_of_year_sin', 'day_of_year_cos']):
            print("Adding cyclical day of the year features...")
            day_of_year = df.index.day_of_year
            df['day_of_year_sin'] = np.sin(2 * np.pi * day_of_year / 366)
            df['day_of_year_cos'] = np.cos(2 * np.pi * day_of_year / 366)

        if any(f in config.DataConfig.FEATURES for f in ['year']):
            print("Adding the year features...")
            year = df.index.year
            df['year'] =  year / 2030

    # --- Add symbol_id if needed ---
    if 'symbol_id' in config.DataConfig.FEATURES:
        print("Adding symbol_id feature...")
        symbol_manager = get_symbol_manager()
        symbols = df['symbol'].unique()
        symbol_ids = symbol_manager.get_symbol_ids(symbols.tolist())
        symbol_id_map = dict(zip(symbols, symbol_ids))
        df['symbol_id'] = df['symbol'].map(lambda s: symbol_manager.normalize_symbol_id(symbol_id_map[s]))
        print(f"Symbol ID mapping: {symbol_id_map}")

    # --- PARALLEL INDICATOR CALCULATION START ---
    print("Calculating indicators in parallel...")
    grouped = df.groupby('symbol')
    # Create a list of DataFrames, one for each symbol
    all_groups = [group for _, group in grouped]
    
    # --- MEMORY FIX: Limit the number of parallel workers to prevent memory exhaustion ---
    # A safe starting point is half the CPU cores, or a small fixed number like 5.
    num_cores = os.cpu_count() or 1
    max_workers = min(5, num_cores) 
    print(f"Using a maximum of {max_workers} workers for indicator calculation.")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # map applies the function to each group DataFrame concurrently
        processed_groups = list(executor.map(_calculate_indicators_for_group, all_groups))

    # Combine the processed groups back into a single DataFrame
    df = pd.concat(processed_groups).sort_index()
    # --- PARALLEL INDICATOR CALCULATION END ---

    # --- Final NaN handling ---
    existing_features = [f for f in config.DataConfig.FEATURES if f in df.columns]
    if existing_features:
        df[existing_features] = df.groupby('symbol')[existing_features].transform(lambda x: x.ffill().bfill())
        df[existing_features] = df[existing_features].fillna(0)
        df[existing_features] = df[existing_features].replace([np.inf, -np.inf], 0)
        print(f"Data shape after indicators: {df.shape}")
    
    return df

# --- PARALLELIZATION HELPER FUNCTION (for RL sequences) ---
def _create_sequences_for_symbol(args):
    """
    Worker function to create sequences for a single symbol.
    To be used with a ProcessPoolExecutor.
    """
    symbol, symbol_df, features_to_use, sequence_length, symbol_id_in_features, symbol_id_map = args
    
    if len(symbol_df) < sequence_length:
        return symbol, None

    symbol_manager = get_symbol_manager() # Must be initialized in each process
    sequences = []
    
    # Extract values once to avoid repeated pandas access in the loop
    feature_values = symbol_df[features_to_use].values
    
    for i in range(len(feature_values) - sequence_length + 1):
        feature_frame = feature_values[i:i + sequence_length]
        
        if not symbol_id_in_features:
            symbol_id = symbol_id_map.get(symbol, 0)
            normalized_symbol_id = symbol_manager.normalize_symbol_id(symbol_id)
            symbol_id_column = np.full((sequence_length, 1), normalized_symbol_id)
            feature_frame = np.concatenate([feature_frame, symbol_id_column], axis=1)

        sequences.append(feature_frame)

    if not sequences:
        return symbol, None
        
    return symbol, np.array(sequences)


class RLDataProcessor:
    """
    Prepares multi-asset market data for the Reinforcement Learning environment.
    Transforms a 2D pandas DataFrame into a 3D NumPy array (frames).
    """
    def __init__(self, features_to_use, sequence_length=30):
        self.features_to_use = features_to_use
        self.sequence_length = sequence_length
        self.feature_scaler = MinMaxScaler(feature_range=(-1, 1))
        self.symbol_manager = get_symbol_manager()
        self.cache_dir = config.DATA_CACHE_DIR

    def _generate_cache_path(self, symbols, start_date, end_date, features, seq_len):
        """Generates a unique filename for caching processed data."""
        # Create a stable string representation
        symbols_str = "_".join(sorted(symbols))
        features_str = "_".join(sorted(features))

        # Create a hash for cleaner filenames, especially with many features/symbols
        hasher = hashlib.md5()
        hasher.update(symbols_str.encode('utf-8'))
        hasher.update(features_str.encode('utf-8'))
        unique_hash = hasher.hexdigest()

        filename = f"processed_{unique_hash}_{start_date}_{end_date}_{seq_len}seq.pkl"
        return os.path.join(self.cache_dir, filename)

    def analyze_data_distribution(self, df):
        """Analyze the data distribution to understand potential issues."""
        print("\n" + "="*60)
        print("DATA DISTRIBUTION ANALYSIS")
        print("="*60)
        
        print(df)
        # Basic info
        print(f"Total rows: {len(df)}")
        print(f"Date range: {df.index.min()} to {df.index.max()}")
        print(f"Unique symbols: {df['symbol'].nunique()}")
        print(f"Symbols: {sorted(df['symbol'].unique())}")
        
        # Check for data gaps
        if isinstance(df.index, pd.DatetimeIndex):
            # Calculate expected vs actual data points
            time_range = df.index.max() - df.index.min()
            print(f"Time range: {time_range}")
            
            # Infer frequency from first few timestamps
            if len(df) > 1:
                freq_seconds = (df.index[1] - df.index[0]).total_seconds()
                print(f"Detected frequency: {freq_seconds} seconds")
                
                if freq_seconds == 60:
                    print("Detected: 1-minute data")
                elif freq_seconds == 3600:
                    print("Detected: 1-hour data")
                elif freq_seconds == 86400:
                    print("Detected: 1-day data")
                else:
                    print(f"Detected: {freq_seconds/60} minute data")
        
        # Analyze per-symbol data availability
        print("\nPer-symbol data analysis:")
        symbol_stats = df.groupby('symbol').agg({
            'Close': ['count', 'first', 'last'],
            'Volume': ['count', 'mean']
        }).round(2)
        
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol]
            print(f"  {symbol}: {len(symbol_data)} rows, "
                  f"from {symbol_data.index.min()} to {symbol_data.index.max()}")
            
            # Check for gaps in this symbol's data
            if len(symbol_data) > 1:
                time_diffs = symbol_data.index.to_series().diff().dropna()
                most_common_diff = time_diffs.mode().iloc[0] if not time_diffs.empty else None
                unique_diffs = time_diffs.unique()
                
                print(f"    Most common time diff: {most_common_diff}")
                if len(unique_diffs) > 1:
                    print(f"    Warning: Irregular time intervals detected!")
                    print(f"    Time differences: {sorted(unique_diffs)[:5]}...")  # Show first 5
        
        # Check sequence feasibility
        print(f"\nSequence feasibility analysis:")
        print(f"Required sequence length: {self.sequence_length}")
        
        symbols_with_enough_data = 0
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol]
            if len(symbol_data) >= self.sequence_length:
                symbols_with_enough_data += 1
                sequences_possible = len(symbol_data) - self.sequence_length + 1
                print(f"  {symbol}: {len(symbol_data)} rows -> {sequences_possible} sequences possible")
            else:
                print(f"  {symbol}: {len(symbol_data)} rows -> INSUFFICIENT DATA!")
        
        print(f"Symbols with enough data: {symbols_with_enough_data}/{len(df['symbol'].unique())}")
        
        if symbols_with_enough_data == 0:
            print("ERROR: No symbols have enough data for the required sequence length!")
            print("SOLUTIONS:")
            print(f"1. Reduce sequence_length from {self.sequence_length} to a smaller value")
            print("2. Increase the date range to get more data")
            print("3. Switch to a larger timeframe (e.g., hourly instead of minute)")
        
        print("="*60 + "\n")
        
        return symbols_with_enough_data > 0

    def process(self, df: pd.DataFrame):
        """
        Processes a multi-asset DataFrame into a format usable by the RL environment.
        Now includes caching for processed data.
        """
        if df.empty:
            print("Warning: Input DataFrame to RLDataProcessor is empty. Skipping processing.")
            return np.array([]), pd.DataFrame(), []

        # --- Caching Logic ---
        initial_symbols = sorted(df['symbol'].unique())
        start_date = df.index.min().strftime('%Y-%m-%d')
        end_date = df.index.max().strftime('%Y-%m-%d')
        
        cache_path = self._generate_cache_path(initial_symbols, start_date, end_date, self.features_to_use, self.sequence_length)
        
        if os.path.exists(cache_path):
            print(f"Processed data cache HIT. Loading from: {cache_path}")
            try:
                with open(cache_path, 'rb') as f:
                    cached_data = pickle.load(f)
                # Verify the contents of the cache
                if all(k in cached_data for k in ['market_frames', 'price_history', 'symbols']):
                    print("Cache load successful.")
                    return cached_data['market_frames'], cached_data['price_history'], cached_data['symbols']
                else:
                    print("Cache file is invalid. Reprocessing...")
            except (pickle.UnpicklingError, EOFError) as e:
                print(f"Error loading cache file: {e}. Reprocessing...")

        print("Processed data cache MISS. Starting data processing for RL Environment...")
        df = df.sort_index()
        
        # Check if features exist in the dataframe
        missing_features = [f for f in self.features_to_use if f not in df.columns]
        if missing_features:
            print(f"Error: The following features are missing from the DataFrame: {missing_features}")
            print(f"Available columns: {list(df.columns)}")
            raise ValueError(f"Missing features: {missing_features}")
        
        # Check if symbol_id is already in the features
        symbol_id_in_features = 'symbol_id' in self.features_to_use
        
        if not symbol_id_in_features:
            # Get universal symbol IDs for all symbols (old behavior)
            symbol_ids = self.symbol_manager.get_symbol_ids(initial_symbols)
            symbol_id_map = dict(zip(initial_symbols, symbol_ids))
            print(f"Symbol ID mapping: {symbol_id_map}")
        else:
            print("Symbol ID already included in features - using existing symbol_id column")
        
        # Check for NaN or infinite values before scaling
        print(f"NaN values before scaling: {df[self.features_to_use].isnull().sum().sum()}")
        print(f"Infinite values before scaling: {np.isinf(df[self.features_to_use]).sum().sum()}")
        
        # Clean data before scaling
        df_clean = df.copy()
        df_clean[self.features_to_use] = df_clean[self.features_to_use].replace([np.inf, -np.inf], np.nan)
        df_clean[self.features_to_use] = df_clean[self.features_to_use].ffill().fillna(0)
        
        # Scale features using the fitted scaler
        df_scaled = df_clean.copy()
        try:
            # Don't scale the symbol_id if it's already in features
            features_to_scale = [f for f in self.features_to_use if f != 'symbol_id']
            if features_to_scale:
                df_scaled[features_to_scale] = self.feature_scaler.fit_transform(df_clean[features_to_scale])
            # Keep symbol_id as is if it's already in features (it's already normalized)
        except Exception as e:
            print(f"Error during scaling: {e}")
            print(f"Data statistics:\n{df_clean[self.features_to_use].describe()}")
            raise
        
        # Check for NaN after scaling
        print(f"NaN values after scaling: {df_scaled[self.features_to_use].isnull().sum().sum()}")
        
        # --- PARALLEL SEQUENCE GENERATION START ---
        print("\nCreating sequences in parallel...")
        all_data = {}
        
        symbol_id_in_features = 'symbol_id' in self.features_to_use
        symbol_id_map = {}
        if not symbol_id_in_features:
            symbol_ids = self.symbol_manager.get_symbol_ids(initial_symbols)
            symbol_id_map = dict(zip(initial_symbols, symbol_ids))

        # Prepare arguments for each worker process
        args_list = [
            (symbol, df_scaled[df_scaled['symbol'] == symbol], self.features_to_use, self.sequence_length, symbol_id_in_features, symbol_id_map)
            for symbol in initial_symbols
        ]
        # --- MEMORY FIX: Limit the number of parallel workers to prevent memory exhaustion ---
        num_cores = os.cpu_count() or 1
        max_workers = min(5, num_cores) 
        print(f"Using a maximum of {max_workers} workers for indicator calculation.")

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(_create_sequences_for_symbol, args_list))

        for symbol, sequences in results:
            if sequences is not None:
                all_data[symbol] = sequences
                print(f"  Created {len(sequences)} sequences for {symbol}")
        # --- PARALLEL SEQUENCE GENERATION END ---
        
        if not all_data:
            print("ERROR: Not enough data to create sequences for any symbols.")
            return np.array([]), pd.DataFrame(), []

        min_len = min(len(v) for v in all_data.values()) if all_data else 0
        
        if min_len == 0:
            print("ERROR: Not enough data to create sequences for any symbols.")
            return np.array([]), pd.DataFrame(), []

        # BUG FIX: Use the list of symbols that were actually processed successfully
        processed_symbols = sorted(list(all_data.keys()))
        print(f"Final symbols being processed: {processed_symbols}")

        # Final "video" of the market: (timesteps, assets, seq_len, features [+ symbol_id if not in features])
        market_frames = np.array([
            np.stack([all_data[s][i] for s in processed_symbols], axis=0) 
            for i in range(min_len)
        ])
        
        if np.isnan(market_frames).any():
            print("Warning: NaN values found in final market frames. Replacing with 0.")
            market_frames = np.nan_to_num(market_frames, nan=0.0)
        
        price_df = df[['symbol', 'Close']].copy()
        
        aligned_prices = {}
        for symbol in processed_symbols:
            symbol_df = price_df[price_df['symbol'] == symbol]['Close']
            if len(symbol_df) >= self.sequence_length:
                aligned_prices[symbol] = symbol_df.iloc[self.sequence_length - 1: self.sequence_length - 1 + min_len]
            else:
                aligned_prices[symbol] = pd.Series([1.0] * min_len, index=range(min_len))
        
        if not processed_symbols:
            price_history = pd.DataFrame()
        else:
            first_symbol_with_data = processed_symbols[0]
            base_index = aligned_prices[first_symbol_with_data].index
            # Ensure column order is consistent with market_frames
            price_history = pd.DataFrame(aligned_prices, columns=processed_symbols).reindex(base_index)
        
        if price_history.isnull().any().any():
            print("Warning: NaN values found in price_history. Cleaning...")
            price_history = price_history.ffill().bfill().fillna(1.0)
        
        if len(price_history) != min_len:
            print(f"Warning: Price history length ({len(price_history)}) doesn't match market frames ({min_len})")
            if len(price_history) > min_len:
                price_history = price_history.iloc[:min_len]
        
        num_final_features = market_frames.shape[-1]
        print(f"\nFinal results:")
        print(f"Market frames shape: {market_frames.shape}")
        print(f"Features per asset: {num_final_features}")
        print(f"Price history shape: {price_history.shape}")
        
        # --- Save to Cache ---
        print(f"Saving processed data to cache: {cache_path}")
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump({
                    'market_frames': market_frames,
                    'price_history': price_history,
                    'symbols': processed_symbols
                }, f)
        except Exception as e:
            print(f"Warning: Could not save processed data to cache file {cache_path}. Error: {e}")

        return market_frames, price_history, processed_symbols
    
    def get_symbol_from_market_frame(self, market_frame_slice, asset_index=0, max_symbols=1000):
        """
        Extract the symbol from a market frame slice.
        """
        normalized_symbol_id = market_frame_slice[asset_index, 0, -1]
        symbol_id = int(normalized_symbol_id * max_symbols)
        return self.symbol_manager.get_symbol_from_id(symbol_id)

    def get_all_symbols_from_market_frame(self, market_frame_slice, max_symbols=1000):
        """
        Extract all symbols from a market frame slice.
        """
        symbols = []
        for asset_index in range(market_frame_slice.shape[0]):
            symbol = self.get_symbol_from_market_frame(market_frame_slice, asset_index, max_symbols)
            symbols.append(symbol)
        return symbols


"""
Enhanced two-tier caching system for data_processing.py and data_manager.py

TIER 1: Fully processed data (market_frames, price_history, symbols)
TIER 2: Individual raw asset data (OHLCV per symbol)

This dramatically improves performance by:
1. Checking for complete processed dataset first (instant load)
2. Falling back to individual asset caches if available
3. Only fetching missing assets from API
"""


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


# ============================================================================
# INTEGRATION EXAMPLE: Updated RLDataProcessor.process()
# ============================================================================

class EnhancedRLDataProcessor:
    """
    COMPLETE RLDataProcessor with two-tier caching AND parallelism preserved
    
    This is a drop-in replacement for your existing RLDataProcessor class
    """
    
    def __init__(self, features_to_use, sequence_length=30):
        self.features_to_use = features_to_use
        self.sequence_length = sequence_length
        
        # Initialize caches
        self.processed_cache = ProcessedDataCache()
        
        # Keep existing components
        from sklearn.preprocessing import MinMaxScaler
        from symbol_manager import get_symbol_manager
        
        self.feature_scaler = MinMaxScaler(feature_range=(-1, 1))
        self.symbol_manager = get_symbol_manager()
        self.cache_dir = config.DATA_CACHE_DIR
    
    def process(
        self,
        df: pd.DataFrame,
        start_date: str = None,
        end_date: str = None,
        timeframe: str = None
    ) -> Tuple[np.ndarray, pd.DataFrame, List[str]]:
        """
        Process data with two-tier caching AND parallel processing
        
        Flow:
        1. Try TIER 1: Load fully processed data (instant!)
        2. If miss, use PARALLEL processing for indicators
        3. Use PARALLEL processing for sequence creation
        4. Save to TIER 1 after processing
        """
        
        if df.empty:
            print("Warning: Input DataFrame is empty")
            return np.array([]), pd.DataFrame(), []
        
        # Extract metadata for caching
        initial_symbols = sorted(df['symbol'].unique())
        start_date = start_date or df.index.min().strftime('%Y-%m-%d')
        end_date = end_date or df.index.max().strftime('%Y-%m-%d')
        timeframe = timeframe or config.DataConfig.TIMEFRAME
        
        # ========================================
        # TIER 1: Try to load fully processed data
        # ========================================
        cached_result = self.processed_cache.load(
            symbols=initial_symbols,
            start_date=start_date,
            end_date=end_date,
            timeframe=timeframe,
            features=self.features_to_use,
            sequence_length=self.sequence_length
        )
        
        if cached_result is not None:
            print("🚀 Using cached processed data - skipping all processing!")
            return cached_result
        
        # ========================================
        # TIER 1 MISS: Proceed with PARALLEL processing
        # ========================================
        print("⚙️  TIER 1 CACHE MISS: Processing data with parallelism...")
        
        df = df.sort_index()
        
        # Check for missing features
        missing_features = [f for f in self.features_to_use if f not in df.columns]
        if missing_features:
            print(f"Error: Missing features: {missing_features}")
            raise ValueError(f"Missing features: {missing_features}")
        
        # Determine if symbol_id is already in features
        symbol_id_in_features = 'symbol_id' in self.features_to_use
        
        if not symbol_id_in_features:
            # Get universal symbol IDs for all symbols
            symbol_ids = self.symbol_manager.get_symbol_ids(initial_symbols)
            symbol_id_map = dict(zip(initial_symbols, symbol_ids))
            print(f"Symbol ID mapping: {symbol_id_map}")
        else:
            print("Symbol ID already in features - using existing column")
        
        # Data validation
        print(f"NaN values before scaling: {df[self.features_to_use].isnull().sum().sum()}")
        print(f"Infinite values before scaling: {np.isinf(df[self.features_to_use]).sum().sum()}")
        
        # Clean data
        df_clean = df.copy()
        df_clean[self.features_to_use] = df_clean[self.features_to_use].replace(
            [np.inf, -np.inf], np.nan
        )
        df_clean[self.features_to_use] = df_clean[self.features_to_use].ffill().fillna(0)
        
        # Scale features
        df_scaled = df_clean.copy()
        try:
            features_to_scale = [f for f in self.features_to_use if f != 'symbol_id']
            if features_to_scale:
                df_scaled[features_to_scale] = self.feature_scaler.fit_transform(
                    df_clean[features_to_scale]
                )
        except Exception as e:
            print(f"Error during scaling: {e}")
            print(f"Data statistics:\n{df_clean[self.features_to_use].describe()}")
            raise
        
        print(f"NaN values after scaling: {df_scaled[self.features_to_use].isnull().sum().sum()}")
        
        # ========================================
        # PARALLEL SEQUENCE GENERATION (PRESERVED!)
        # ========================================
        print("\n🔄 Creating sequences in PARALLEL...")
        
        from concurrent.futures import ProcessPoolExecutor
        
        all_data = {}
        symbol_id_map_for_workers = {}
        
        if not symbol_id_in_features:
            symbol_ids = self.symbol_manager.get_symbol_ids(initial_symbols)
            symbol_id_map_for_workers = dict(zip(initial_symbols, symbol_ids))
        
        # Prepare arguments for parallel workers
        args_list = [
            (
                symbol,
                df_scaled[df_scaled['symbol'] == symbol],
                self.features_to_use,
                self.sequence_length,
                symbol_id_in_features,
                symbol_id_map_for_workers
            )
            for symbol in initial_symbols
        ]
        
        # Use parallel processing (limited workers to prevent memory issues)
        num_cores = os.cpu_count() or 1
        max_workers = min(5, num_cores)
        print(f"Using {max_workers} parallel workers for sequence creation")
        
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(_create_sequences_for_symbol, args_list))
        
        # Collect results
        for symbol, sequences in results:
            if sequences is not None:
                all_data[symbol] = sequences
                print(f"  ✓ Created {len(sequences)} sequences for {symbol}")
        
        if not all_data:
            print("ERROR: Not enough data to create sequences for any symbols")
            return np.array([]), pd.DataFrame(), []
        
        min_len = min(len(v) for v in all_data.values())
        
        if min_len == 0:
            print("ERROR: Not enough data to create sequences")
            return np.array([]), pd.DataFrame(), []
        
        # Get processed symbols (only those with successful sequences)
        processed_symbols = sorted(list(all_data.keys()))
        print(f"Successfully processed symbols: {processed_symbols}")
        
        # Create final market frames array
        market_frames = np.array([
            np.stack([all_data[s][i] for s in processed_symbols], axis=0)
            for i in range(min_len)
        ])
        
        if np.isnan(market_frames).any():
            print("Warning: NaN values in market frames, replacing with 0")
            market_frames = np.nan_to_num(market_frames, nan=0.0)
        
        # Create price history DataFrame
        price_df = df[['symbol', 'Close']].copy()
        aligned_prices = {}
        
        for symbol in processed_symbols:
            symbol_df = price_df[price_df['symbol'] == symbol]['Close']
            if len(symbol_df) >= self.sequence_length:
                aligned_prices[symbol] = symbol_df.iloc[
                    self.sequence_length - 1 : self.sequence_length - 1 + min_len
                ]
            else:
                aligned_prices[symbol] = pd.Series([1.0] * min_len, index=range(min_len))
        
        if processed_symbols:
            first_symbol = processed_symbols[0]
            base_index = aligned_prices[first_symbol].index
            price_history = pd.DataFrame(aligned_prices, columns=processed_symbols).reindex(base_index)
        else:
            price_history = pd.DataFrame()
        
        if price_history.isnull().any().any():
            print("Warning: NaN values in price_history, cleaning...")
            price_history = price_history.ffill().bfill().fillna(1.0)
        
        if len(price_history) != min_len:
            print(f"Warning: Price history length mismatch, truncating")
            if len(price_history) > min_len:
                price_history = price_history.iloc[:min_len]
        
        # Final statistics
        print(f"\n✅ Processing complete:")
        print(f"   Market frames shape: {market_frames.shape}")
        print(f"   Features per asset: {market_frames.shape[-1]}")
        print(f"   Price history shape: {price_history.shape}")
        
        # ========================================
        # TIER 1 SAVE: Cache the final result
        # ========================================
        if market_frames.size > 0:
            self.processed_cache.save(
                market_frames=market_frames,
                price_history=price_history,
                symbols=processed_symbols,
                start_date=start_date,
                end_date=end_date,
                timeframe=timeframe,
                features=self.features_to_use,
                sequence_length=self.sequence_length
            )
        
        return market_frames, price_history, processed_symbols

    def analyze_data_distribution(self, df):
        """Analyze the data distribution to understand potential issues."""
        print("\n" + "="*60)
        print("DATA DISTRIBUTION ANALYSIS")
        print("="*60)
        
        print(df)
        # Basic info
        print(f"Total rows: {len(df)}")
        print(f"Date range: {df.index.min()} to {df.index.max()}")
        print(f"Unique symbols: {df['symbol'].nunique()}")
        print(f"Symbols: {sorted(df['symbol'].unique())}")
        
        # Check for data gaps
        if isinstance(df.index, pd.DatetimeIndex):
            # Calculate expected vs actual data points
            time_range = df.index.max() - df.index.min()
            print(f"Time range: {time_range}")
            
            # Infer frequency from first few timestamps
            if len(df) > 1:
                freq_seconds = (df.index[1] - df.index[0]).total_seconds()
                print(f"Detected frequency: {freq_seconds} seconds")
                
                if freq_seconds == 60:
                    print("Detected: 1-minute data")
                elif freq_seconds == 3600:
                    print("Detected: 1-hour data")
                elif freq_seconds == 86400:
                    print("Detected: 1-day data")
                else:
                    print(f"Detected: {freq_seconds/60} minute data")
        
        # Analyze per-symbol data availability
        print("\nPer-symbol data analysis:")
        symbol_stats = df.groupby('symbol').agg({
            'Close': ['count', 'first', 'last'],
            'Volume': ['count', 'mean']
        }).round(2)
        
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol]
            print(f"  {symbol}: {len(symbol_data)} rows, "
                  f"from {symbol_data.index.min()} to {symbol_data.index.max()}")
            
            # Check for gaps in this symbol's data
            if len(symbol_data) > 1:
                time_diffs = symbol_data.index.to_series().diff().dropna()
                most_common_diff = time_diffs.mode().iloc[0] if not time_diffs.empty else None
                unique_diffs = time_diffs.unique()
                
                print(f"    Most common time diff: {most_common_diff}")
                if len(unique_diffs) > 1:
                    print(f"    Warning: Irregular time intervals detected!")
                    print(f"    Time differences: {sorted(unique_diffs)[:5]}...")  # Show first 5
        
        # Check sequence feasibility
        print(f"\nSequence feasibility analysis:")
        print(f"Required sequence length: {self.sequence_length}")
        
        symbols_with_enough_data = 0
        for symbol in df['symbol'].unique():
            symbol_data = df[df['symbol'] == symbol]
            if len(symbol_data) >= self.sequence_length:
                symbols_with_enough_data += 1
                sequences_possible = len(symbol_data) - self.sequence_length + 1
                print(f"  {symbol}: {len(symbol_data)} rows -> {sequences_possible} sequences possible")
            else:
                print(f"  {symbol}: {len(symbol_data)} rows -> INSUFFICIENT DATA!")
        
        print(f"Symbols with enough data: {symbols_with_enough_data}/{len(df['symbol'].unique())}")
        
        if symbols_with_enough_data == 0:
            print("ERROR: No symbols have enough data for the required sequence length!")
            print("SOLUTIONS:")
            print(f"1. Reduce sequence_length from {self.sequence_length} to a smaller value")
            print("2. Increase the date range to get more data")
            print("3. Switch to a larger timeframe (e.g., hourly instead of minute)")
        
        print("="*60 + "\n")
        
        return symbols_with_enough_data > 0

    def get_symbol_from_market_frame(self, market_frame_slice, asset_index=0, max_symbols=1000):
        """
        Extract the symbol from a market frame slice.
        """
        normalized_symbol_id = market_frame_slice[asset_index, 0, -1]
        symbol_id = int(normalized_symbol_id * max_symbols)
        return self.symbol_manager.get_symbol_from_id(symbol_id)

    def get_all_symbols_from_market_frame(self, market_frame_slice, max_symbols=1000):
        """
        Extract all symbols from a market frame slice.
        """
        symbols = []
        for asset_index in range(market_frame_slice.shape[0]):
            symbol = self.get_symbol_from_market_frame(market_frame_slice, asset_index, max_symbols)
            symbols.append(symbol)
        return symbols



# Example usage function for testing
def test_symbol_identification():
    """Test function to verify symbol identification works correctly."""
    print("Testing symbol identification...")
    
    # Create sample data
    symbols = ['BTCUSDT', 'ETHUSDT', 'ADAUSDT']
    
    # Get symbol manager and assign IDs
    sm = get_symbol_manager()
    for symbol in symbols:
        symbol_id = sm.get_symbol_id(symbol)
        print(f"Assigned ID {symbol_id} to {symbol}")
    
    # Print current state
    print(f"Symbol manager stats: {sm.get_stats()}")
    
    return symbols

if __name__ == "__main__":
    test_symbol_identification()
    

# --- Upgrade SL
'''class SLDataProcessor:

    """
    A class to handle all data processing for training (supervised) and 
    to provide states for a Reinforcement Learning environment.

    It ensures that the same scalers fitted on training data are used for
    testing and live data, preventing data leakage.
    
    UPDATED: Now supports multiple target columns.
    """
    def __init__(self, features_to_use, target_columns, sequence_length):
        """
        Initializes the processor.

        Args:
            features_to_use (list): A list of column names to be used as input features.
            target_columns (list): A list of column names to be predicted.
            sequence_length (int): The number of time steps in an input sequence.
        """
        # --- Basic Configuration ---
        self.features_to_use = features_to_use
        # Ensure target_columns is always a list
        self.target_columns = target_columns if isinstance(target_columns, list) else [target_columns]
        self.sequence_length = sequence_length
        self.num_features = len(features_to_use)
        self.num_targets = len(self.target_columns)

        # --- Scalers ---
        # One scaler for all features
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        # A separate scaler for the target(s) to allow independent inverse transforms
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))
        
        # --- Symbols ---
        # To store symbol names for each test sample
        self.symbols_test = None
        


        # --- Data Storage (for both SL and RL) ---
        self.scaled_features = None
        self.scaled_targets = None
        self.X_train, self.y_train = None, None
        self.X_test, self.y_test = None, None

        # --- RL-specific state ---
        self._current_rl_step = 0
        self._rl_data_source = None


    def _create_sequences(self, features, targets):
        """Creates input sequences and their corresponding target values."""
        X, y = [], []
        # The loop needs to stop early to have a target for the last sequence
        for i in range(len(features) - self.sequence_length):
            X.append(features[i:(i + self.sequence_length)])
            y.append(targets[i + self.sequence_length])
        return np.array(X), np.array(y)


    def process_historical_data(self, df, test_split_ratio=0.2):
        """
        Processes a historical dataframe with multiple assets for supervised learning.
        """
        print("Processing historical data for Supervised Learning...")
        
        # Process each symbol separately to avoid data leakage between assets
        all_X_train, all_y_train = [], []
        all_X_test, all_y_test = [], []
        # --- ADD THIS LINE ---
        all_symbols_test = [] # List to hold symbols for test data

        for symbol, symbol_df in df.groupby('symbol'):
            print(f"Processing data for {symbol}...")
            
            split_index = int(len(symbol_df) * (1 - test_split_ratio))
            df_train, df_test = symbol_df.iloc[:split_index].copy(), symbol_df.iloc[split_index:].copy()

            # --- Fit scalers on TRAINING data for this symbol ---
            self.feature_scaler.fit(df_train[self.features_to_use])
            self.target_scaler.fit(df_train[self.target_columns])

            # --- Transform both train and test sets ---
            scaled_features_train = self.feature_scaler.transform(df_train[self.features_to_use])
            scaled_targets_train = self.target_scaler.transform(df_train[self.target_columns])
            
            scaled_features_test = self.feature_scaler.transform(df_test[self.features_to_use])
            scaled_targets_test = self.target_scaler.transform(df_test[self.target_columns])

            # --- Create sequences ---
            X_train, y_train = self._create_sequences(scaled_features_train, scaled_targets_train)
            X_test, y_test = self._create_sequences(scaled_features_test, scaled_targets_test)
            
                
            # If sequences were created for the test set, record their symbols
            if len(X_test) > 0:
                all_symbols_test.append(np.array([symbol] * len(X_test)))


            all_X_train.append(X_train)
            all_y_train.append(y_train)
            all_X_test.append(X_test)
            all_y_test.append(y_test)

        # Combine data from all symbols
        self.X_train = np.concatenate(all_X_train)
        self.y_train = np.concatenate(all_y_train)
        self.X_test = np.concatenate(all_X_test)
        self.y_test = np.concatenate(all_y_test)
        
        self.symbols_test = np.concatenate(all_symbols_test) if all_symbols_test else np.array([])
        
        print("Historical data processing complete for all symbols.")

    # data_processing.py (Corrected)
    def get_dataloaders(self, batch_size=64, shuffle_train=True):
        """Returns PyTorch DataLoaders for supervised training and testing."""
        if self.X_train is None:
            raise ValueError("Must run process_historical_data() before creating dataloaders.")
            
        # The training loader can drop the last batch if it's incomplete
        train_loader = self._create_dataloader(self.X_train, self.y_train, batch_size, 
                                                shuffle=shuffle_train, drop_last=True)
        
        # The test loader should NOT drop the last batch, to evaluate all data
        test_loader = self._create_dataloader(self.X_test, self.y_test, batch_size, 
                                                shuffle=False, drop_last=False)
        return train_loader, test_loader

    def _create_dataloader(self, X, y, batch_size, shuffle, drop_last):
        """Helper function to create a PyTorch DataLoader."""
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.float32)
        
        if self.num_targets == 1 and len(y_tensor.shape) == 1:
                y_tensor = y_tensor.unsqueeze(1)
                
        return DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
    
    def process_live_data(self, live_df):
        """
        Processes a new dataframe (e.g., from a live API call) for inference.
        Uses the already-fitted scalers.
        """
        if len(live_df) < self.sequence_length:
            raise ValueError(f"Live data must contain at least {self.sequence_length} time steps.")
        
        # Ensure only the required sequence length is used
        live_df = live_df.iloc[-self.sequence_length:]
        
        # Scale features using the fitted scaler
        scaled_features = self.feature_scaler.transform(live_df[self.features_to_use])
        
        # Reshape for the model (add batch dimension)
        return torch.tensor(scaled_features, dtype=torch.float32).unsqueeze(0)

    def inverse_transform_targets(self, scaled_data):
        """
        Converts scaled target data (predictions or actuals) back to their
        original real-world values.
        """
        # Convert tensor to numpy array if necessary
        if isinstance(scaled_data, torch.Tensor):
            scaled_data = scaled_data.cpu().detach().numpy()
            
        # Reshape 1D array to 2D if it's a single prediction with a single target
        if len(scaled_data.shape) == 1:
            scaled_data = scaled_data.reshape(-1, 1)
        elif self.num_targets == 1 and len(scaled_data.shape) > 1 and scaled_data.shape[1] != 1:
             # Handle batches of single-target predictions
             scaled_data = scaled_data.reshape(-1, 1)

        return self.target_scaler.inverse_transform(scaled_data)
'''