"""
data_stockpiler.py

Independent data collection module that runs separately from training/evaluation.
Stockpiles historical data within broker limits, prioritizing existing assets
and training-relevant symbols.

Features:
- Compatible with existing TIER 2 asset cache
- Discovers new symbols across asset classes
- Fetches maximum historical data per broker
- Efficient request management with rate limiting
- Progress tracking and statistics
- Resume capability
"""

import os
import time
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Set
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
import requests
from binance.client import Client
import alpaca_trade_api as tradeapi
from alpaca_trade_api.rest import TimeFrame

import config
from data_manager import AssetDataCache, EnhancedDataManager
from symbol_manager import get_symbol_manager


class DataStockpiler:
    """
    Independent data stockpiling system that builds a comprehensive
    historical dataset across all available asset classes and brokers.
    """
    
    def __init__(self, config_override: Dict = None):
        """
        Initialize the stockpiler.
        
        Args:
            config_override: Optional dict to override config values
        """
        self.config = config_override or {}
        
        # Initialize components
        self.asset_cache = AssetDataCache()
        self.data_manager = EnhancedDataManager()
        self.symbol_manager = get_symbol_manager()
        
        # State tracking
        self.state_file = os.path.join(config.DATA_CACHE_DIR, 'stockpiler_state.json')
        self.stats_file = os.path.join(config.DATA_CACHE_DIR, 'stockpiler_stats.json')
        self.state = self._load_state()
        
        # Priority queues
        self.priority_symbols = {
            'existing': set(),      # Already in cache
            'training': set(),      # In training date range
            'discovered': set()     # Newly discovered
        }
        
        # Broker limits and capabilities
        self.broker_limits = {
            'binance': {
                'max_history_days': 365 * 3,  # ~3 years
                'rate_limit_per_min': 1200,
                'weight_per_request': 1,
                'min_interval_ms': 50,
                'batch_size': 1
            },
            'alpaca': {
                'max_history_days': 365 * 5,  # 5 years for stocks
                'rate_limit_per_min': 200,
                'weight_per_request': 1,
                'min_interval_ms': 300,
                'batch_size': 1
            },
            'oanda': {
                'max_history_days': 365 * 20,  # Very generous
                'rate_limit_per_min': 120,
                'weight_per_request': 1,
                'min_interval_ms': 500,
                'batch_size': 1
            }
        }
        
        # Statistics
        self.stats = self._load_stats()
        
        print("="*70)
        print("DATA STOCKPILER INITIALIZED")
        print("="*70)
        self._print_current_state()
    
    def _load_state(self) -> Dict:
        """Load previous stockpiler state"""
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"⚠️  Could not load state: {e}")
        
        return {
            'last_run': None,
            'completed_symbols': {},  # {source: {symbol: last_fetch_date}}
            'failed_symbols': {},     # {source: {symbol: [error, timestamp]}}
            'discovered_symbols': {}, # {source: [symbols]}
            'progress': {}
        }
    
    def _save_state(self):
        """Save current state"""
        self.state['last_run'] = datetime.now().isoformat()
        try:
            with open(self.state_file, 'w') as f:
                json.dump(self.state, f, indent=2)
        except Exception as e:
            print(f"⚠️  Could not save state: {e}")
    
    def _load_stats(self) -> Dict:
        """Load statistics"""
        if os.path.exists(self.stats_file):
            try:
                with open(self.stats_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"⚠️  Could not load stats: {e}")
        
        return {
            'total_symbols_fetched': 0,
            'total_rows_cached': 0,
            'total_requests': 0,
            'total_errors': 0,
            'by_source': {},
            'earliest_dates': {},
            'latest_dates': {},
            'symbol_density': {}
        }
    
    def _save_stats(self):
        """Save statistics"""
        try:
            with open(self.stats_file, 'w') as f:
                json.dump(self.stats, f, indent=2, default=str)
        except Exception as e:
            print(f"⚠️  Could not save stats: {e}")
    
    def _print_current_state(self):
        """Print current stockpiler state"""
        print(f"\nCache Directory: {config.DATA_CACHE_DIR}")
        print(f"Last Run: {self.state.get('last_run', 'Never')}")
        print(f"\nCompleted Symbols by Source:")
        for source, symbols in self.state.get('completed_symbols', {}).items():
            print(f"  {source}: {len(symbols)} symbols")
        
        print(f"\nStatistics:")
        print(f"  Total Symbols Fetched: {self.stats.get('total_symbols_fetched', 0)}")
        print(f"  Total Rows Cached: {self.stats.get('total_rows_cached', 0)}")
        print(f"  Total Requests: {self.stats.get('total_requests', 0)}")
        print(f"  Total Errors: {self.stats.get('total_errors', 0)}")
    
    def analyze_existing_cache(self) -> Dict:
        """
        Analyze existing cache to determine what we have and what's missing.
        
        Returns:
            Dict with cache analysis
        """
        print("\n" + "="*70)
        print("ANALYZING EXISTING CACHE")
        print("="*70)
        
        cache_dir = self.asset_cache.asset_cache_dir
        analysis = {
            'by_source': defaultdict(lambda: {'count': 0, 'symbols': []}),
            'date_ranges': {},
            'total_symbols': 0,
            'total_size_mb': 0
        }
        
        if not os.path.exists(cache_dir):
            print("No existing cache found.")
            return analysis
        
        for filename in os.listdir(cache_dir):
            if not filename.endswith('.parquet'):
                continue
            
            try:
                # Parse filename: {source}_{symbol}_{timeframe}.parquet
                parts = filename.replace('.parquet', '').split('_')
                source = parts[0]
                timeframe = parts[-1]
                symbol = '_'.join(parts[1:-1])
                
                filepath = os.path.join(cache_dir, filename)
                file_size = os.path.getsize(filepath) / (1024 * 1024)  # MB
                
                # Load to get date range
                df = pd.read_parquet(filepath)
                df.index = pd.to_datetime(df.index)
                
                analysis['by_source'][source]['count'] += 1
                analysis['by_source'][source]['symbols'].append(symbol)
                analysis['date_ranges'][f"{source}_{symbol}"] = {
                    'start': df.index.min().strftime('%Y-%m-%d'),
                    'end': df.index.max().strftime('%Y-%m-%d'),
                    'rows': len(df),
                    'size_mb': file_size
                }
                analysis['total_symbols'] += 1
                analysis['total_size_mb'] += file_size
                
                # Add to existing symbols
                self.priority_symbols['existing'].add((source, symbol))
                
            except Exception as e:
                print(f"⚠️  Error analyzing {filename}: {e}")
        
        # Print summary
        print(f"\nCache Analysis:")
        print(f"  Total Symbols: {analysis['total_symbols']}")
        print(f"  Total Size: {analysis['total_size_mb']:.2f} MB")
        print(f"\nBy Source:")
        for source, data in analysis['by_source'].items():
            print(f"  {source}: {data['count']} symbols")
            
            # Find earliest and latest dates
            source_ranges = [
                r for k, r in analysis['date_ranges'].items() 
                if k.startswith(source)
            ]
            if source_ranges:
                earliest = min(r['start'] for r in source_ranges)
                latest = max(r['end'] for r in source_ranges)
                total_rows = sum(r['rows'] for r in source_ranges)
                print(f"    Date Range: {earliest} to {latest}")
                print(f"    Total Rows: {total_rows:,}")
        
        return analysis
    
    def discover_symbols(self, source: str, limit: int = 1000) -> List[str]:
        """
        Discover available symbols from a source.
        
        Args:
            source: Data source ('binance', 'alpaca', 'oanda')
            limit: Maximum symbols to discover
            
        Returns:
            List of discovered symbols
        """
        print(f"\n🔍 Discovering symbols from {source}...")
        
        discovered = []
        
        try:
            if source == 'binance':
                discovered = self._discover_binance_symbols(limit)
            elif source == 'alpaca':
                discovered = self._discover_alpaca_symbols(limit)
            elif source == 'oanda':
                discovered = self._discover_oanda_symbols(limit)
            else:
                print(f"⚠️  Unknown source: {source}")
        
        except Exception as e:
            print(f"❌ Error discovering symbols from {source}: {e}")
        
        print(f"✅ Discovered {len(discovered)} symbols from {source}")
        
        # Update state
        if source not in self.state['discovered_symbols']:
            self.state['discovered_symbols'][source] = []
        self.state['discovered_symbols'][source].extend(discovered)
        self.state['discovered_symbols'][source] = list(set(
            self.state['discovered_symbols'][source]
        ))
        
        return discovered
    
    def _discover_binance_symbols(self, limit: int) -> List[str]:
        """Discover tradeable symbols from Binance"""
        try:
            response = requests.get(
                "https://api.binance.com/api/v3/ticker/24hr",
                timeout=10
            )
            tickers = response.json()
            
            # Filter and sort by volume
            valid_tickers = []
            for t in tickers:
                symbol = t['symbol']
                # Include USDT, BTC, ETH pairs
                if any(symbol.endswith(quote) for quote in ['USDT', 'BTC', 'ETH']):
                    # Exclude leverage tokens
                    if not any(x in symbol for x in ['UP', 'DOWN', 'BEAR', 'BULL']):
                        valid_tickers.append({
                            'symbol': symbol,
                            'volume': float(t['quoteVolume'])
                        })
            
            # Sort by volume and take top N
            valid_tickers.sort(key=lambda x: x['volume'], reverse=True)
            return [t['symbol'] for t in valid_tickers[:limit]]
            
        except Exception as e:
            print(f"Error discovering Binance symbols: {e}")
            return []
    
    def _discover_alpaca_symbols(self, limit: int) -> List[str]:
        """Discover tradeable symbols from Alpaca"""
        try:
            api = self.data_manager._get_alpaca_api()
            assets = api.list_assets(status='active')
            
            # Filter tradeable assets
            tradeable = []
            for asset in assets:
                if asset.tradable and asset.exchange in ['NASDAQ', 'NYSE', 'ARCA']:
                    tradeable.append({
                        'symbol': asset.symbol,
                        'exchange': asset.exchange
                    })
            
            # Sort by exchange preference
            exchange_priority = {'NASDAQ': 0, 'NYSE': 1, 'ARCA': 2}
            tradeable.sort(key=lambda x: exchange_priority.get(x['exchange'], 3))
            
            return [t['symbol'] for t in tradeable[:limit]]
            
        except Exception as e:
            print(f"Error discovering Alpaca symbols: {e}")
            return []
    
    def _discover_oanda_symbols(self, limit: int) -> List[str]:
        """Discover tradeable symbols from OANDA"""
        # Common forex pairs
        major_pairs = [
            'EUR_USD', 'GBP_USD', 'USD_JPY', 'USD_CHF', 'AUD_USD',
            'USD_CAD', 'NZD_USD', 'EUR_GBP', 'EUR_JPY', 'GBP_JPY'
        ]
        
        minor_pairs = [
            'EUR_CHF', 'EUR_CAD', 'EUR_AUD', 'EUR_NZD', 'GBP_CHF',
            'GBP_CAD', 'GBP_AUD', 'GBP_NZD', 'CHF_JPY', 'CAD_JPY',
            'AUD_JPY', 'NZD_JPY', 'AUD_CAD', 'AUD_NZD', 'CAD_CHF'
        ]
        
        # Combine and limit
        all_pairs = major_pairs + minor_pairs
        return all_pairs[:limit]
    
    def prioritize_symbols(self, source: str) -> List[Tuple[str, int]]:
        """
        Create prioritized list of symbols to fetch.
        
        Args:
            source: Data source
            
        Returns:
            List of (symbol, priority) tuples, sorted by priority
        """
        prioritized = []
        
        # Get training symbols
        training_symbols = set(config.DataConfig.SYMBOLS_TO_TRADE)
        
        # Priority 1: Existing symbols (update/extend)
        for src, sym in self.priority_symbols['existing']:
            if src == source:
                prioritized.append((sym, 1))
        
        # Priority 2: Training symbols not yet cached
        for sym in training_symbols:
            if (source, sym) not in self.priority_symbols['existing']:
                prioritized.append((sym, 2))
        
        # Priority 3: Discovered symbols
        discovered = self.state.get('discovered_symbols', {}).get(source, [])
        for sym in discovered:
            if (source, sym) not in self.priority_symbols['existing']:
                if sym not in training_symbols:
                    prioritized.append((sym, 3))
        
        # Sort by priority
        prioritized.sort(key=lambda x: x[1])
        
        return prioritized
    
    def fetch_symbol_data(
        self,
        source: str,
        symbol: str,
        timeframe: str,
        max_history_days: Optional[int] = None
    ) -> Optional[pd.DataFrame]:
        """
        Fetch maximum historical data for a symbol.
        
        Args:
            source: Data source
            symbol: Symbol to fetch
            timeframe: Timeframe (e.g., '1d', '1h')
            max_history_days: Optional override for max history
            
        Returns:
            DataFrame with fetched data, or None if failed
        """
        # Determine max history
        if max_history_days is None:
            max_history_days = self.broker_limits.get(source, {}).get(
                'max_history_days', 365
            )
        
        # Calculate date range
        end_date = datetime.now()
        start_date = end_date - timedelta(days=max_history_days)
        
        try:
            # Check cache first
            cache_result = self.asset_cache.load(
                source,
                symbol,
                timeframe,
                start_date.strftime('%Y-%m-%d'),
                end_date.strftime('%Y-%m-%d')
            )
            
            if cache_result is not None:
                cached_df, missing_ranges = cache_result
                
                if not missing_ranges:
                    # Full cache hit
                    print(f"  ✓ {symbol}: Cached ({len(cached_df)} rows)")
                    return cached_df
                
                # Fetch missing ranges
                print(f"  ⚡ {symbol}: Fetching {len(missing_ranges)} gap(s)")
                newly_fetched = []
                
                for fetch_start, fetch_end in missing_ranges:
                    gap_df = self._fetch_from_api(
                        source, symbol, timeframe, fetch_start, fetch_end
                    )
                    if gap_df is not None and not gap_df.empty:
                        newly_fetched.append(gap_df)
                
                if newly_fetched:
                    # Merge and save
                    full_df = pd.concat([cached_df] + newly_fetched)
                    full_df = full_df[~full_df.index.duplicated(keep='last')]
                    full_df.sort_index(inplace=True)
                    
                    self.asset_cache.save(source, symbol, timeframe, full_df)
                    print(f"  ✅ {symbol}: Updated ({len(full_df)} rows)")
                    return full_df
                
                return cached_df
            
            else:
                # No cache - fetch everything
                print(f"  🌐 {symbol}: Fetching all history")
                df = self._fetch_from_api(
                    source,
                    symbol,
                    timeframe,
                    start_date.strftime('%Y-%m-%d'),
                    end_date.strftime('%Y-%m-%d')
                )
                
                if df is not None and not df.empty:
                    self.asset_cache.save(source, symbol, timeframe, df)
                    print(f"  ✅ {symbol}: Saved ({len(df)} rows)")
                    return df
        
        except Exception as e:
            print(f"  ❌ {symbol}: {e}")
            return None
        
        return None
    
    def _fetch_from_api(
        self,
        source: str,
        symbol: str,
        timeframe: str,
        start_date: str,
        end_date: str
    ) -> Optional[pd.DataFrame]:
        """
        Fetch data from API with rate limiting.
        
        Args:
            source: Data source
            symbol: Symbol to fetch
            timeframe: Timeframe
            start_date: Start date string
            end_date: End date string
            
        Returns:
            DataFrame or None
        """
        # Rate limiting
        min_interval = self.broker_limits.get(source, {}).get('min_interval_ms', 100)
        time.sleep(min_interval / 1000.0)
        
        # Update stats
        self.stats['total_requests'] += 1
        
        # Fetch using data manager
        try:
            df = self.data_manager._fetch_with_cache_tier2(
                source, symbol, timeframe, start_date, end_date
            )
            return df
        except Exception as e:
            self.stats['total_errors'] += 1
            raise e
    
    def stockpile_source(
        self,
        source: str,
        timeframe: str = '1d',
        max_symbols: Optional[int] = None,
        continue_on_error: bool = True
    ) -> Dict:
        """
        Stockpile data for all symbols from a source.
        
        Args:
            source: Data source
            timeframe: Timeframe to fetch
            max_symbols: Limit number of symbols
            continue_on_error: Continue if individual symbol fails
            
        Returns:
            Dict with results
        """
        print(f"\n{'='*70}")
        print(f"STOCKPILING: {source.upper()}")
        print(f"{'='*70}")
        
        # Get prioritized symbol list
        prioritized = self.prioritize_symbols(source)
        
        if max_symbols:
            prioritized = prioritized[:max_symbols]
        
        print(f"Symbols to process: {len(prioritized)}")
        
        results = {
            'source': source,
            'timeframe': timeframe,
            'symbols_processed': 0,
            'symbols_success': 0,
            'symbols_failed': 0,
            'total_rows': 0,
            'errors': []
        }
        
        for i, (symbol, priority) in enumerate(prioritized, 1):
            print(f"\n[{i}/{len(prioritized)}] {symbol} (Priority {priority})")
            
            try:
                df = self.fetch_symbol_data(source, symbol, timeframe)
                
                if df is not None and not df.empty:
                    results['symbols_success'] += 1
                    results['total_rows'] += len(df)
                    
                    # Update stats
                    self._update_symbol_stats(source, symbol, df)
                    
                    # Mark as completed
                    if source not in self.state['completed_symbols']:
                        self.state['completed_symbols'][source] = {}
                    self.state['completed_symbols'][source][symbol] = {
                        'last_fetch': datetime.now().isoformat(),
                        'rows': len(df),
                        'start_date': df.index.min().strftime('%Y-%m-%d'),
                        'end_date': df.index.max().strftime('%Y-%m-%d')
                    }
                else:
                    results['symbols_failed'] += 1
                    results['errors'].append({
                        'symbol': symbol,
                        'error': 'No data returned'
                    })
            
            except Exception as e:
                results['symbols_failed'] += 1
                results['errors'].append({
                    'symbol': symbol,
                    'error': str(e)
                })
                
                if not continue_on_error:
                    break
            
            finally:
                results['symbols_processed'] += 1
                
                # Save state periodically
                if i % 10 == 0:
                    self._save_state()
                    self._save_stats()
        
        # Final save
        self._save_state()
        self._save_stats()
        
        # Print summary
        print(f"\n{'='*70}")
        print(f"STOCKPILING COMPLETE: {source.upper()}")
        print(f"{'='*70}")
        print(f"Processed: {results['symbols_processed']}")
        print(f"Success: {results['symbols_success']}")
        print(f"Failed: {results['symbols_failed']}")
        print(f"Total Rows: {results['total_rows']:,}")
        
        return results
    
    def _update_symbol_stats(self, source: str, symbol: str, df: pd.DataFrame):
        """Update statistics for a symbol"""
        # Initialize source stats
        if source not in self.stats['by_source']:
            self.stats['by_source'][source] = {
                'symbols': 0,
                'total_rows': 0
            }
        
        self.stats['by_source'][source]['symbols'] += 1
        self.stats['by_source'][source]['total_rows'] += len(df)
        self.stats['total_rows_cached'] += len(df)
        
        # Update date ranges
        start = df.index.min().strftime('%Y-%m-%d')
        end = df.index.max().strftime('%Y-%m-%d')
        
        key = f"{source}_{symbol}"
        self.stats['earliest_dates'][key] = start
        self.stats['latest_dates'][key] = end
        
        # Calculate density (rows per day)
        days = (df.index.max() - df.index.min()).days + 1
        density = len(df) / days if days > 0 else 0
        self.stats['symbol_density'][key] = round(density, 2)
    
    def generate_report(self) -> str:
        """
        Generate comprehensive report on stockpiled data.
        
        Returns:
            Report string
        """
        report = []
        report.append("=" * 70)
        report.append("DATA STOCKPILER REPORT")
        report.append("=" * 70)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Last Run: {self.state.get('last_run', 'Never')}")
        
        report.append(f"\n{'='*70}")
        report.append("OVERALL STATISTICS")
        report.append("="*70)
        report.append(f"Total Symbols: {self.stats.get('total_symbols_fetched', 0)}")
        report.append(f"Total Rows: {self.stats.get('total_rows_cached', 0):,}")
        report.append(f"Total Requests: {self.stats.get('total_requests', 0):,}")
        report.append(f"Total Errors: {self.stats.get('total_errors', 0)}")
        
        report.append(f"\n{'='*70}")
        report.append("BY SOURCE")
        report.append("="*70)
        for source, stats in self.stats.get('by_source', {}).items():
            report.append(f"\n{source.upper()}:")
            report.append(f"  Symbols: {stats.get('symbols', 0)}")
            report.append(f"  Rows: {stats.get('total_rows', 0):,}")
        
        report.append(f"\n{'='*70}")
        report.append("DATE RANGES")
        report.append("="*70)
        earliest = self.stats.get('earliest_dates', {})
        latest = self.stats.get('latest_dates', {})
        
        for key in sorted(earliest.keys()):
            report.append(f"{key}: {earliest[key]} to {latest.get(key, 'N/A')}")
        
        report.append(f"\n{'='*70}")
        report.append("TOP 20 DENSEST SYMBOLS (rows/day)")
        report.append("="*70)
        density = self.stats.get('symbol_density', {})
        top_dense = sorted(density.items(), key=lambda x: x[1], reverse=True)[:20]
        for key, dens in top_dense:
            report.append(f"{key}: {dens:.2f}")
        
        return "\n".join(report)
    
    def run_full_stockpile(
        self,
        sources: Optional[List[str]] = None,
        timeframes: Optional[List[str]] = None,
        discover_new: bool = True,
        max_symbols_per_source: Optional[int] = None
    ):
        """
        Run full stockpiling operation across all sources.
        
        Args:
            sources: List of sources to process (None = all)
            timeframes: List of timeframes to fetch (None = default)
            discover_new: Whether to discover new symbols
            max_symbols_per_source: Limit per source
        """
        if sources is None:
            sources = ['binance', 'alpaca', 'oanda']
        
        if timeframes is None:
            timeframes = ['1d']
        
        print("\n" + "="*70)
        print("STARTING FULL STOCKPILE OPERATION")
        print("="*70)
        print(f"Sources: {sources}")
        print(f"Timeframes: {timeframes}")
        print(f"Discover New: {discover_new}")
        
        # Step 1: Analyze existing cache
        cache_analysis = self.analyze_existing_cache()
        
        # Step 2: Discover new symbols if requested
        if discover_new:
            for source in sources:
                self.discover_symbols(source, limit=1000)
        
        # Step 3: Stockpile each source
        all_results = {}
        for source in sources:
            for timeframe in timeframes:
                key = f"{source}_{timeframe}"
                results = self.stockpile_source(
                    source,
                    timeframe,
                    max_symbols=max_symbols_per_source,
                    continue_on_error=True
                )
                all_results[key] = results
        
        # Step 4: Generate final report
        report = self.generate_report()
        print("\n" + report)
        
        # Save report to file
        report_path = os.path.join(
            config.DATA_CACHE_DIR,
            f'stockpiler_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
        )
        with open(report_path, 'w') as f:
            f.write(report)
        print(f"\n📊 Report saved to: {report_path}")


# Convenience functions
def quick_stockpile(source: str = 'alpaca', max_symbols: int = 100):
    """Quick stockpile operation for testing"""
    stockpiler = DataStockpiler()
    stockpiler.discover_symbols(source, limit=max_symbols)
    results = stockpiler.stockpile_source(source, '1d', max_symbols=max_symbols)
    print(stockpiler.generate_report())
    return results


def full_stockpile_all():
    """Run comprehensive stockpile across all sources"""
    stockpiler = DataStockpiler()
    stockpiler.run_full_stockpile(
        sources=['binance', 'alpaca', 'oanda'],
        timeframes=['1d', '1h'],
        discover_new=True,
        max_symbols_per_source=None  # No limit
    )


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == 'quick':
            source = sys.argv[2] if len(sys.argv) > 2 else 'alpaca'
            max_symbols = int(sys.argv[3]) if len(sys.argv) > 3 else 50
            quick_stockpile(source, max_symbols)
        
        elif command == 'full':
            full_stockpile_all()
        
        elif command == 'report':
            stockpiler = DataStockpiler()
            print(stockpiler.generate_report())