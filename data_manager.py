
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
import requests
import time
from datetime import datetime
from abc import ABC, abstractmethod
from typing import Dict, List, Any
from binance.client import Client # You may need to install: pip install python-binance
import yfinance as yf # Import the Yahoo Finance library
import alpaca_trade_api as tradeapi
from alpaca_trade_api.rest import TimeFrame
from symbol_manager import get_symbol_manager
import config

class DataManager:
    """
    A unified class to manage data from multiple sources with local caching.
    """
    def __init__(self):
        self.cache_dir = config.DATA_CACHE_DIR
        self.sources = {
            'binance': self._fetch_binance_data,
            'alpaca': self._fetch_alpaca_data, 
            'oanda': self._fetch_oanda_data,
            'yahoo': self._fetch_yahoo_data,
        }
        self.alpaca_api = None
        config.setup_directories()
        print(f"DataManager initialized. Cache directory: {self.cache_dir}")

    def _get_cache_path(self, source, symbol, timeframe):
        """Generates a standardized path for a cache file."""
        return os.path.join(self.cache_dir, f"{source}_{symbol.replace('/', '_')}_{timeframe}.parquet")

    def _fetch_and_process_symbol(self, args):
        """
        Worker function to fetch, cache, and resample data for a single symbol.
        Designed to be called by a thread pool.
        """
        symbol, timeframe, start_date, end_date = args
        symbol_data = None
        for source in config.DataConfig.SOURCE_PRIORITY:
            if source in self.sources:
                try:
                    # Fetch data using the existing cache logic
                    raw_data = self._fetch_with_cache(
                        source, symbol, timeframe, start_date, end_date
                    )

                    if raw_data is not None and not raw_data.empty:
                        # Resample and forward-fill the data
                        resample_rule = {
                            'Open': 'first', 'High': 'max', 'Low': 'min',
                            'Close': 'last', 'Volume': 'sum', 'symbol': 'first'
                        }
                        
                        resampled_data = raw_data.resample(timeframe[-1] if 'm' not in timeframe[-1] else timeframe[-1] +'in').agg(resample_rule)

                        resampled_data.ffill(inplace=True)
                        resampled_data['symbol'] = resampled_data['symbol'].ffill()
                        resampled_data.dropna(inplace=True)
                        
                        symbol_data = resampled_data
                        print(f"Successfully processed data for {symbol} from {source}.")
                        return symbol_data # Return the processed data for this symbol
                except Exception as e:
                    print(f"Could not process data for {symbol} from {source}: {e}")
            else:
                print(f"Warning: Source '{source}' not implemented in DataManager.")
        return None # Return None if fetching failed for this symbol

    def get_market_data(self, symbols, timeframe: str, start_date, end_date):
        """
        Main method to get data. It fetches, resamples, and forward-fills data
        for each symbol in PARALLEL to create a clean, unified DataFrame.
        """
        all_data = []
        
        # --- PARALLELIZATION START ---
        # Prepare arguments for each worker thread
        args_list = [(symbol, timeframe, start_date, end_date) for symbol in symbols]

        # Use a ThreadPoolExecutor for I/O-bound tasks like downloading data
        # Use max_workers to control the number of concurrent downloads
        with ThreadPoolExecutor(max_workers=min(10, len(symbols))) as executor:
            # map will apply the function to each item in args_list and return results
            results = list(executor.map(self._fetch_and_process_symbol, args_list))
        
        # Filter out None results from failed fetches
        all_data = [res for res in results if res is not None and not res.empty]
        # --- PARALLELIZATION END ---

        if not all_data:
            print("Warning: No data could be fetched for any symbol.")
            return pd.DataFrame()

        # Concatenate at the end. The indices should now align much better.
        combined_df = pd.concat(all_data)
        combined_df.sort_index(inplace=True)
        return combined_df

    def _fetch_with_cache(self, source, symbol, timeframe, start_date, end_date):
        """
        Manages caching logic for a single symbol data request.
        If the cache is incomplete, it fetches only the missing data and merges it.
        """
        cache_path = self._get_cache_path(source, symbol, timeframe)
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        
        cached_df = None
        if os.path.exists(cache_path):
            cached_df = pd.read_parquet(cache_path)
            cached_df.index = pd.to_datetime(cached_df.index)

            if cached_df.index.min() <= start_dt and cached_df.index.max() >= end_dt:
                print(f"Cache hit for {symbol}: Data fully available locally.")
                return cached_df[(cached_df.index >= start_dt) & (cached_df.index <= end_dt)]

        print(f"Cache miss or partial data for {symbol}. Determining missing ranges...")
        
        fetch_ranges = []
        if cached_df is None or cached_df.empty:
            fetch_ranges.append((start_dt, end_dt))
        else:
            if start_dt < cached_df.index.min():
                fetch_ranges.append((start_dt, cached_df.index.min() - pd.Timedelta(days=1)))
            if end_dt > cached_df.index.max():
                fetch_ranges.append((cached_df.index.max() + pd.Timedelta(days=1), end_dt))

        newly_fetched_data = []
        for fetch_start, fetch_end in fetch_ranges:
            print(f"Fetching missing data for {symbol} from {fetch_start.date()} to {fetch_end.date()}...")
            api_df = self.sources[source](symbol, timeframe, fetch_start.strftime('%Y-%m-%d'), fetch_end.strftime('%Y-%m-%d'))
            if api_df is not None and not api_df.empty:
                newly_fetched_data.append(api_df)

        if newly_fetched_data:
            full_df = pd.concat([cached_df] + newly_fetched_data)
            full_df = full_df[~full_df.index.duplicated(keep='last')]
            full_df.sort_index(inplace=True)
            
            try:
                print(f"Saving updated data for {symbol} to cache: {cache_path}")
                full_df.to_parquet(cache_path)
            except Exception as e:
                print(f"\n---!!! CACHING WARNING !!!---")
                print(f"Could not save data to Parquet file: {cache_path}")
                print(f"Error: {e}")
                print("The program will continue using the downloaded data in-memory for this session.")
                print("To enable caching, please install a parquet engine: pip install pyarrow\n")

            return full_df[(full_df.index >= start_dt) & (full_df.index <= end_dt)]

        if cached_df is not None:
             print("API fetch failed. Returning data from existing cache.")
             return cached_df[(cached_df.index >= start_dt) & (cached_df.index <= end_dt)]
        
        return None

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

    def _get_alpaca_api(self):
        """Initializes the Alpaca API client on demand."""
        if self.alpaca_api is None:
            # Use paper keys for market data, as it's free and sufficient
            self.alpaca_api = tradeapi.REST(
                config.ALPACA_PAPER_API_KEY,
                config.ALPACA_PAPER_SECRET_KEY,
                base_url=config.LiveTraderConfig.BROKER_CONFIGS['alpaca_paper']['paper_url']
            )
        return self.alpaca_api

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

    def discover_symbols(self, source='binance', top_n=10):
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
    """A broker that connects to OANDABroker for stock trading."""
    def __init__(self, account_id: str):
        self.account_id = account_id
        self.broker_config = config.LiveTraderConfig.BROKER_CONFIGS.get(account_id)
        if not self.broker_config:
            raise ValueError(f"Account ID '{account_id}' not found in config.")
        self.client = None

    def connect(self):
        print("--- Connecting to OANDABroker Paper Trading Account ---")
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
