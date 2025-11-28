# updated_live_trader.py
"""
The main live trading application, now event-driven using WebSockets.
UPDATES:
- Caching logic simplified to use a single data file.
- Broker can now be the Binance Testnet broker.
- Model architecture loaded from YAML file.
"""
import os
import time
import yaml
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import traceback
import asyncio
import websockets
import json
import threading 
import pickle


import config
import data_manager
from data_processing import add_technical_indicators, RLDataProcessor
from rl_index import AGENT_MAP, run_complete_training_pipeline, continue_model_training
from websocket_manager import WebSocketManager
from symbol_manager import get_symbol_manager

class LiveTrader:

    def __init__(self):
        print("--- Initializing Live Trading Environment ---")
        config.setup_directories()

        # --- Components ---
        self.data_manager = data_manager.DataManager()
        self.symbol_manager = get_symbol_manager()

        # --- State Management ---
        self.symbols = list(self.symbol_manager.get_all_symbols())[:config.DataConfig.SYMBOL_COUNT]
        self.model_config = self._load_model_config()
        self.agent, self.model_name = self._load_model()
        self.optimized_params = self.load_optimized_params(self.model_name)
        self.lstm_states = None
        self.is_recurrent = self.model_config['policy_type'] in [config.TrainingConfig.POLICY_TYPES[0], config.TrainingConfig.POLICY_TYPES[3]]

        # Determine if we are connecting to testnet for WebSocket
        self.broker = self._initialize_broker()
        use_testnet_ws = config.LiveTraderConfig.ACTIVE_ACCOUNT == 'binance_testnet'
        self.websocket_manager = WebSocketManager(
            symbols=self.symbols,
            timeframe=config.DataConfig.TIMEFRAME,
            on_message_callback=self.on_new_candle,
            use_testnet=use_testnet_ws
        )
        # --- Data Handling & Caching ---
        self.market_data_cache = self._load_market_data_cache()
        self.new_data_counter = 0
        self.latest_prices = {s: 0.0 for s in self.symbols}
        self.is_trading_paused = False

    def _initialize_broker(self):
        """Initializes the correct broker based on the config."""
        account_type = config.LiveTraderConfig.ACTIVE_ACCOUNT
        print(f"Initializing broker for account type: {account_type}")
        broker_map = {
            'binance_testnet': data_manager.BinanceTestnetBroker,
            'binance_main': data_manager.BinanceBroker,
            'alpaca_paper': data_manager.AlpacaPaperBroker,
            'alpaca_main': data_manager.AlpacaBroker,
            'oanda_practice': data_manager.OANDAPaperBroker,
            'oanda_main': data_manager.OANDABroker,
        }
        if account_type in broker_map:
            return broker_map[account_type](account_id=account_type)
        elif account_type == 'paper_in_memory':
             # Note: This InMemory broker is less realistic.
            return data_manager.PaperBrokerInMemory(
                account_id=account_type,
                initial_balance=config.TrainingConfig.INITIAL_BALANCE,
                symbols_to_trade=self.symbols
            )
        else:
            raise ValueError(f"Invalid ACTIVE_ACCOUNT type: {account_type}")
            
    def _load_model_config(self) -> dict:
        """Loads model architecture from the YAML file."""
        # with open(config.ARCH_CONFIG_PATH, 'r') as f:
        #     all_configs = yaml.safe_load(f)
        model_arch_name = config.TrainingConfig.MODEL_ARCHITECTURE
        print(f"Loading model architecture: '{model_arch_name}'")
        all_configs = {
            model_arch_name: 
            {
                'policy_type': config.TrainingConfig.POLICY_TYPE,
                'agent_type': config.TrainingConfig.AGENT_TYPE
            }
        }
        
        return all_configs[model_arch_name]

    def _load_model(self):
        """Loads the latest trained RL agent based on the YAML config."""
        agent_type = self.model_config['agent_type']
        policy_type = self.model_config['policy_type']
        if policy_type in ['MlpLstmPolicy', 'RecurrentKANPolicy']:
            agent_type = 'PPO'
            self.model_config['agent_type'] = agent_type

        model_name = f"{agent_type}_{policy_type}_{len(self.symbols)}syms_{config.TrainingConfig.SEQUENCE_LENGTH}seq"
        model_path = os.path.join(config.MODELS_DIR, f"{model_name}", f"{model_name}.zip")

        if not os.path.exists(model_path):
            print(f"Warning: Model not found at {model_path}. Training a new one.")
            # This function now needs to pass the loaded model config
            run_complete_training_pipeline(agent_type, policy_type)

        print(f"Loading agent: {model_path}")
        AgentClass = AGENT_MAP.get(agent_type)
        return AgentClass.load(model_path, device='cpu'), model_name # Load to CPU for live trading inference

    def load_optimized_params(model_name):
        """
        Load optimized parameters from a saved model directory.
        
        Args:
            model_name: Name of the model directory
            
        Returns:
            dict: Optimized parameters dictionary, or None if not found
        """
        params_path = os.path.join(config.MODELS_DIR, model_name, "optimized_params.pkl")
        
        if not os.path.exists(params_path):
            print(f"❌ No optimized parameters found at: {params_path}")
            return None
        
        try:
            with open(params_path, 'rb') as f:
                params = pickle.load(f)
            print(f"✅ Loaded optimized parameters from: {params_path}")
            return params
        except Exception as e:
            print(f"❌ Error loading parameters: {e}")
            return None

    def _load_or_create_market_data_cache(self) -> pd.DataFrame:
        """
        Loads the unified market data cache. If it doesn't exist, it fetches
        initial historical data to create it. This cache will be appended to by live data.
        """
        path = config.RetrainingConfig.MARKET_DATA_CACHE_PATH
        if os.path.exists(path):
            print(f"Loading existing market data from {path}")
            df = pd.read_parquet(path)
            df.index = pd.to_datetime(df.index)
            return df
        
        print("No existing cache found. Fetching initial historical data to create cache...")
        initial_df = self.data_manager.get_market_data(
            self.symbols, config.DataConfig.TIMEFRAME,
            config.DataConfig.START_DATE_TRAIN, config.DataConfig.END_DATE_TRAIN
        )
        if not initial_df.empty:
            print(f"Saving initial historical data to cache at: {path}")
            initial_df.to_parquet(path)
        return initial_df

# --- Add this new method to handle the server logic ---
    async def _data_broadcaster(self, websocket, path):
        """Handles a new Unity client connection."""
        print(f"Unity client connected from {websocket.remote_address}")
        self.connected_unity_clients.add(websocket)
        try:
            # Keep the connection open
            await websocket.wait_closed()
        finally:
            print("Unity client disconnected.")
            self.connected_unity_clients.remove(websocket)

    # --- Add this new method to start the server ---
    async def _start_server(self):
        """Starts the WebSocket server."""
        # The 'async with' syntax ensures the server is properly shut down
        async with websockets.serve(self._data_broadcaster, "localhost", self.websocket_server_port):
            print(f"--- Python WebSocket Server started on ws://localhost:{self.websocket_server_port} ---")
            await asyncio.Future()  # This will run forever

    # --- Add this new method to send data to all connected clients ---
    async def _broadcast_to_unity(self, data_dict):
        """Sends a JSON payload to all connected Unity clients."""
        if self.connected_unity_clients:
            # We convert our data dictionary to a JSON string
            payload = json.dumps(data_dict)
            # asyncio.gather sends messages to all clients concurrently
            await asyncio.gather(
                *[client.send(payload) for client in self.connected_unity_clients]
            )

    # --- MODIFY your on_new_candle method ---
    def on_new_candle(self, candle_data: dict):
        if self.is_trading_paused: return
        self._process_and_cache_candle(candle_data)
        
        observation = self._create_agent_observation()
        if observation is None: return

        action, self.lstm_states = self.agent.predict(
            observation, 
            state=self.lstm_states if self.is_recurrent else None, 
            episode_start=np.array([self.new_data_counter <= 1]), 
            deterministic=True
        )
        
        # This is the action we want to send to Unity
        trade_action = self._execute_trades(action) 
        
        # --- NEW: Prepare and broadcast data ---
        # We create a dictionary with all the info Unity needs
        k = candle_data['k']
        update_payload = {
            "dataType": "marketUpdate",
            "symbol": k['s'].upper(),
            "candle": { "t": k['t'], "o": k['o'], "h": k['h'], "l": k['l'], "c": k['c'], "v": k['v'] },
            "portfolio": self.broker.get_account_summary(self.latest_prices),
            "tradeAction": trade_action # The result from _execute_trades
        }
        
        # We run the async broadcast function
        asyncio.run(self._broadcast_to_unity(update_payload))
        
        self._check_and_trigger_retraining()

    # --- MODIFY your run method to start the server ---
    def run(self):
        """Starts the trading operation and the WebSocket server."""
        self.broker.connect()
        self.websocket_manager.start()

        # Create a new async event loop for our server
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        # Run the server in a separate thread
        server_thread = threading.Thread(target=lambda: loop.run_until_complete(self._start_server()))
        server_thread.daemon = True
        server_thread.start()
        
        print("\n--- Live Trading Started --- \nPress Ctrl+C to stop.")
        try:
            while self.websocket_manager.is_running:
                summary = self.broker.get_account_summary(self.latest_prices)
                print(f"\n===== PORTFOLIO STATUS ({datetime.now().strftime('%H:%M:%S')}) =====")
                print(f"Broker: {config.LiveTraderConfig.ACTIVE_ACCOUNT}")
                print(f"Balances: {summary.get('balances')}")
                print("="*60)
                time.sleep(config.LiveTraderConfig.STATUS_UPDATE_INTERVAL_SECONDS)
        except KeyboardInterrupt:
            print("\nStopping application...")
        finally:
            self.websocket_manager.stop()

    def _process_and_cache_candle(self, candle_data: dict):
        """
        Correctly processes a new candle, appends it to the in-memory cache,
        and saves the updated DataFrame back to the unified cache file.
        """
        k = candle_data['k']
        symbol_upper = k['s'].upper()
        
        if symbol_upper not in self.symbols:
            return

        new_record = {'Open': float(k['o']), 'High': float(k['h']), 'Low': float(k['l']), 'Close': float(k['c']), 'Volume': float(k['v']), 'symbol': symbol_upper}
        timestamp = pd.to_datetime(k['t'], unit='ms')
        self.latest_prices[symbol_upper] = new_record['Close']
        new_df = pd.DataFrame([new_record], index=[timestamp])
        
        self.market_data_cache = pd.concat([self.market_data_cache, new_df])
        self.market_data_cache = self.market_data_cache[~self.market_data_cache.index.duplicated(keep='last')]
        self.market_data_cache.to_parquet(config.RetrainingConfig.MARKET_DATA_CACHE_PATH)
        
        self.new_data_counter += 1
        print(f"[{timestamp}] New Candle for {symbol_upper}. Close: {new_record['Close']:.2f}. New data count: {self.new_data_counter}")

    def _create_agent_observation(self) -> dict:
        """Processes the current data history to create an observation for the agent."""
        # This logic remains largely the same, but now uses the unified cache
        seq_len = config.TrainingConfig.SEQUENCE_LENGTH
        df_for_processing = self.market_data_cache.groupby('symbol').tail(seq_len + 50) # Extra for indicators
        processed_df = add_technical_indicators(df_for_processing)
        processor = RLDataProcessor(features_to_use=config.DataConfig.FEATURES, sequence_length=seq_len)
        market_frame, _, _ = processor.process(processed_df.groupby('symbol').tail(seq_len + 1))
        
        if market_frame is None or len(market_frame) == 0: return None

        # Portfolio state logic needs to be adapted for the broker's response format
        positions = self.broker.get_positions()
        usdt_balance = positions.get('USDT', config.TrainingConfig.INITIAL_BALANCE)
        
        # Calculate total value
        total_value = usdt_balance
        for symbol, amount in positions.items():
            if symbol != 'USDT':
                total_value += amount * self.latest_prices.get(symbol, 0)
        
        norm_cash = usdt_balance / total_value if total_value > 0 else 1.0
        norm_holdings = np.array([(positions.get(s, 0) * self.latest_prices.get(s, 0)) / total_value for s in self.symbols]) if total_value > 0 else np.zeros(len(self.symbols))
        
        portfolio_obs = np.concatenate(([norm_cash], norm_holdings))
        return {"market": market_frame[-1].astype(np.float32), "portfolio": portfolio_obs.astype(np.float32)}

    def _execute_trades(self, action: np.ndarray):
        """Interprets agent action, places orders, and returns a summary of the action."""
        positions = self.broker.get_positions()
        usdt_balance = positions.get('USDT', 0)
        action_summary = {"symbol": None, "type": "hold", "quantity": 0.0}

        for i, symbol in enumerate(self.symbols):
            act = action[i]
            if act >= 0.05 and usdt_balance > 0: # Buy signal and have cash
                # Buy with 5% of available USDT, minimum $10
                usdt_to_spend = usdt_balance * act
                quantity = usdt_to_spend / self.latest_prices.get(symbol, 999999)
                self.broker.create_order(symbol, 'buy', round(quantity,3))
                action_summary = {"symbol": symbol, "type": "buy", "quantity": round(quantity, 5)}
                return action_summary

            elif act <= -0.05: # Sell signal
                quantity_held = positions.get(symbol, 0)
                if quantity_held * self.latest_prices.get(symbol, 0) > 1e-1: # Minimum sell value
                    quantity_to_sell = quantity_held * -act
                    self.broker.create_order(symbol, 'sell', quantity_to_sell)
                    action_summary = {"symbol": symbol, "type": "sell", "quantity": round(quantity_to_sell, 5)}
                    return action_summary # Return after first action

        return action_summary # Returns a "hold" action if no trade was made

    def _check_and_trigger_retraining(self):
        """Checks if the retraining threshold has been met and starts the process."""
        if self.new_data_counter >= config.RetrainingConfig.RETRAIN_TRIGGER_COUNT:
            print("\n" + "="*50 + "\nRETRAINING TRIGGERED!\n" + "="*50 + "\n")
            self.is_trading_paused = True
            
            try:
                print("--- Starting retraining process with updated data... ---")
                agent_type = self.model_config['agent_type']
                policy_type = self.model_config['policy_type']

                self.agent = continue_model_training(
                    agent=self.agent,
                    data_df=self.market_data_cache,
                    model_name=self.model_name,
                    symbols=self.symbols,
                    optimized_params=self.optimized_params
                )
                print("--- Retraining successful! Model has been updated. ---")

            except Exception as e:
                print(f"--- Retraining failed: {e} ---")
                traceback.print_exc()
            
            self.lstm_states = None
            self.new_data_counter = 0
            self.is_trading_paused = False
            print("\n--- Trading Resumed with Newly Retrained Model ---\n")


if __name__ == '__main__':
    trader = LiveTrader()
    trader.broker.connect()
    print(f"""Positions: {trader.broker}""")
    # trader.run()
