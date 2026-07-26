# live_trader.py
"""
Enhanced live trading application with realistic trading environment support.
UPDATES:
- Full integration with RealisticTradingEnv
- Support for margin trading, shorting, and advanced order types
- Real-time portfolio tracking with positions management
- Enhanced order execution with limit/stop orders
- Broker synchronization for paper and live accounts
- REST API polling for non-WebSocket brokers (Alpaca, OANDA)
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
from typing import Dict, List, Optional, Tuple

import config
import data_manager
from data_processing import add_technical_indicators, EnhancedRLDataProcessor as RLDataProcessor
from rl_index import AGENT_MAP, run_complete_training_pipeline, continue_model_training
from websocket_manager import WebSocketManager
from symbol_manager import get_symbol_manager
from realistic_trading_environment import RealisticTradingEnv, OrderType, PositionSide

class EnhancedLiveTrader:
    """
    Enhanced live trader with realistic trading capabilities including:
    - Margin trading and short positions
    - Multiple order types (market, limit, stop-loss, take-profit)
    - Real-time position tracking
    - Broker synchronization
    """

    def __init__(self):
        print("=" * 70)
        print("🚀 INITIALIZING ENHANCED LIVE TRADING ENVIRONMENT")
        print("=" * 70)
        config.setup_directories()

        # --- Core Components ---
        self.data_manager = data_manager.EnhancedDataManager()
        self.symbol_manager = get_symbol_manager()

        # --- Trading State ---
        self.symbols = list(self.symbol_manager.get_all_symbols())[:config.DataConfig.SYMBOL_COUNT]
        self.model_config = self._load_model_config()
        self.agent, self.model_name = self._load_model()
        self.optimized_params = self.load_optimized_params(self.model_name)
        self.lstm_states = None
        self.is_recurrent = self.model_config['policy_type'] in [
            config.TrainingConfig.POLICY_TYPES[0], 
            config.TrainingConfig.POLICY_TYPES[3]
        ]

        # --- Broker & Environment Setup ---
        self.broker = self._initialize_broker()
        self.trading_env = self._initialize_trading_environment()
        
        # --- WebSocket Configuration ---
        # Only use WebSocket if trading crypto on Binance
        account_type = config.LiveTraderConfig.ACTIVE_ACCOUNT
        self.use_websocket = 'binance' in account_type
        
        if self.use_websocket:
            use_testnet_ws = account_type == 'binance_testnet'
            self.websocket_manager = WebSocketManager(
                symbols=self.symbols,
                timeframe=config.DataConfig.TIMEFRAME,
                on_message_callback=self.on_new_candle,
                use_testnet=use_testnet_ws
            )
            print(f"✅ WebSocket configured for Binance")
        else:
            self.websocket_manager = None
            print(f"✅ Using REST API polling for {account_type}")
        
        # --- Polling Configuration (for non-WebSocket brokers) ---
        self.polling_interval = 60  # seconds (1 minute for stocks)
        self.last_candle_time = {s: None for s in self.symbols}
        
        # --- Data Management ---
        self.market_data_cache = self._load_or_create_market_data_cache()
        self.new_data_counter = 0
        self.latest_prices = {s: 0.0 for s in self.symbols}
        self.is_trading_paused = False
        
        # --- Unity WebSocket Server (Optional) ---
        self.websocket_server_port = 8765
        self.connected_unity_clients = set()
        
        # --- Performance Tracking ---
        self.episode_start_time = datetime.now()
        self.total_trades = 0
        self.successful_trades = 0
        
        print("✅ Enhanced Live Trader Initialized Successfully")
        print("=" * 70)

    def _initialize_broker(self):
        """Initializes the correct broker based on the config."""
        account_type = config.LiveTraderConfig.ACTIVE_ACCOUNT
        print(f"📡 Initializing broker: {account_type}")
        
        broker_map = {
            'binance_testnet': data_manager.BinanceTestnetBroker,
            'binance_main': data_manager.BinanceBroker,
            'alpaca_paper': data_manager.AlpacaPaperBroker,
            'alpaca_main': data_manager.AlpacaBroker,
            'oanda_practice': data_manager.OANDAPaperBroker,
            'paper_in_memory': data_manager.PaperBrokerInMemory,
        }
        
        if account_type in broker_map:
            if account_type == 'paper_in_memory':
                return broker_map[account_type](
                    account_id=account_type,
                    initial_balance=config.TrainingConfig.INITIAL_BALANCE,
                    symbols_to_trade=self.symbols
                )
            return broker_map[account_type](account_id=account_type)
        else:
            raise ValueError(f"Invalid ACTIVE_ACCOUNT type: {account_type}")

    def _initialize_trading_environment(self):
        """
        Creates a RealisticTradingEnv instance for live trading.
        This environment will track positions, orders, and account state.
        """
        print("🏗️  Initializing Realistic Trading Environment...")
        
        # Determine broker type for environment
        account_type = config.LiveTraderConfig.ACTIVE_ACCOUNT
        if 'alpaca' in account_type:
            broker_type = 'alpaca_paper' if 'paper' in account_type else 'alpaca_main'
        elif 'binance' in account_type:
            broker_type = 'binance_testnet' if 'testnet' in account_type else 'binance_main'
        else:
            broker_type = 'paper_in_memory'
        
        # Create minimal initial data for environment initialization
        # This will be updated with real data as it streams in
        initial_frames = np.zeros((1, len(self.symbols), 
                                   config.TrainingConfig.SEQUENCE_LENGTH, 
                                   len(config.DataConfig.FEATURES)))
        initial_prices = pd.DataFrame(
            np.ones((1, len(self.symbols))), 
            columns=self.symbols
        )
        
        mode = 'live' if account_type not in ['paper_in_memory'] else 'training'
        
        env = RealisticTradingEnv(
            market_frames=initial_frames,
            price_history=initial_prices,
            symbols=self.symbols,
            initial_balance=config.TrainingConfig.INITIAL_BALANCE,
            broker_type=broker_type,
            use_margin=config.RealisticTradingConfig.USE_MARGIN,
            margin_multiplier=config.RealisticTradingConfig.MARGIN_MULTIPLIER,
            allow_shorting=config.RealisticTradingConfig.ALLOW_SHORTING,
            transaction_fee_percent=config.TrainingConfig.TRANSACTION_FEE_PERCENT,
            min_order_value=config.RealisticTradingConfig.MIN_ORDER_VALUE,
            shuffle_assets=False,
            mode=mode
        )
        
        print(f"✅ Environment initialized in '{mode}' mode")
        print(f"   - Margin Trading: {env.use_margin} (Multiplier: {env.margin_multiplier}x)")
        print(f"   - Short Selling: {env.allow_shorting}")
        print(f"   - Initial Balance: ${env.initial_balance:,.2f}")
        
        return env
            
    def _load_model_config(self) -> dict:
        """Loads model architecture from config."""
        model_arch_name = config.TrainingConfig.MODEL_ARCHITECTURE
        print(f"🧠 Loading model architecture: '{model_arch_name}'")
        
        return {
            model_arch_name: {
                'policy_type': config.TrainingConfig.POLICY_TYPE,
                'agent_type': config.TrainingConfig.AGENT_TYPE
            }
        }[model_arch_name]

    def _load_model(self):
        """Loads the latest trained RL agent."""
        agent_type = self.model_config['agent_type']
        policy_type = self.model_config['policy_type']
        
        if policy_type in ['MlpLstmPolicy', 'RecurrentKANPolicy']:
            agent_type = 'PPO'
            self.model_config['agent_type'] = agent_type

        model_name = f"{agent_type}_{policy_type}_{len(self.symbols)}syms_{config.TrainingConfig.SEQUENCE_LENGTH}seq"
        model_path = os.path.join(config.MODELS_DIR, f"{model_name}", f"{model_name}.zip")

        if not os.path.exists(model_path):
            print(f"⚠️  Model not found at {model_path}. Training a new one...")
            run_complete_training_pipeline(agent_type, policy_type)

        print(f"📥 Loading agent: {model_path}")
        AgentClass = AGENT_MAP.get(agent_type)
        return AgentClass.load(model_path, device='cpu'), model_name

    def load_optimized_params(self, model_name: str):
        """Load optimized parameters from saved model directory."""
        params_path = os.path.join(config.MODELS_DIR, model_name, "optimized_params.pkl")
        
        if not os.path.exists(params_path):
            print(f"⚠️  No optimized parameters found at: {params_path}")
            return None
        
        try:
            with open(params_path, 'rb') as f:
                params = pickle.load(f)
            print(f"✅ Loaded optimized parameters")
            return params
        except Exception as e:
            print(f"❌ Error loading parameters: {e}")
            return None

    def _load_or_create_market_data_cache(self) -> pd.DataFrame:
        """Load or create the unified market data cache."""
        path = config.RetrainingConfig.MARKET_DATA_CACHE_PATH
        
        if os.path.exists(path):
            print(f"📂 Loading existing market data from cache")
            df = pd.read_parquet(path)
            df.index = pd.to_datetime(df.index)
            return df
        
        print("🔄 No cache found. Fetching initial historical data...")
        initial_df = self.data_manager.get_market_data(
            self.symbols, 
            config.DataConfig.TIMEFRAME,
            config.DataConfig.START_DATE_TRAIN, 
            config.DataConfig.END_DATE_TRAIN
        )
        
        if not initial_df.empty:
            print(f"💾 Saving initial data to cache")
            initial_df.to_parquet(path)
        
        return initial_df

    def on_new_candle(self, candle_data: dict):
        """
        Enhanced candle processing with realistic trading execution.
        CRITICAL: This is where agent decisions are translated to real broker orders.
        """
        if self.is_trading_paused:
            return
        
        # Process and cache the new candle
        self._process_and_cache_candle(candle_data)
        
        # Create observation for the agent
        observation = self._create_agent_observation()
        if observation is None:
            return

        # Get agent's RAW action - NO SIMPLIFICATION
        # The action space depends on the model architecture
        print(f"\n🧠 Agent Inference (Model: {self.model_name})")
        print(f"   Policy: {self.model_config['policy_type']}")
        print(f"   Recurrent: {self.is_recurrent}")
        
        action, self.lstm_states = self.agent.predict(
            observation, 
            state=self.lstm_states if self.is_recurrent else None, 
            episode_start=np.array([self.new_data_counter <= 1]), 
            deterministic=True
        )
        
        # Log the raw action for debugging
        print(f"   Raw Action Shape: {action.shape}")
        print(f"   Action Range: [{action.min():.4f}, {action.max():.4f}]")
        print(f"   Action Mean: {action.mean():.4f}")
        
        # Execute trades using the realistic environment
        # This function POSTS to the broker - no simplification of agent's decisions
        trade_summary = self._execute_realistic_trades(action)
        
        # Log trade execution results
        if trade_summary["total_trades"] > 0:
            print(f"\n💼 Trade Execution Summary:")
            print(f"   Environment Trades: {trade_summary['total_trades']}")
            print(f"   Broker Orders Posted: {len(trade_summary['broker_orders'])}")
            for i, trade in enumerate(trade_summary["trades"][:3], 1):  # Show first 3
                print(f"   {i}. {trade}")
        
        # Update environment state
        self._sync_environment_with_broker()
        
        # Broadcast to Unity (if connected)
        if self.connected_unity_clients:
            asyncio.run(self._broadcast_to_unity({
                "dataType": "marketUpdate",
                "symbol": candle_data['k']['s'].upper(),
                "candle": {
                    "t": candle_data['k']['t'],
                    "o": candle_data['k']['o'],
                    "h": candle_data['k']['h'],
                    "l": candle_data['k']['l'],
                    "c": candle_data['k']['c'],
                    "v": candle_data['k']['v']
                },
                "portfolio": self._get_portfolio_summary(),
                "tradeAction": trade_summary,
                "positions": self._get_positions_summary(),
                "agent_info": {
                    "model_name": self.model_name,
                    "policy_type": self.model_config['policy_type'],
                    "action_shape": action.shape,
                    "lstm_state_active": self.lstm_states is not None
                }
            }))
        
        # Check for retraining trigger
        self._check_and_trigger_retraining()

    def _process_and_cache_candle(self, candle_data: dict):
        """Process new candle and update cache."""
        k = candle_data['k']
        symbol_upper = k['s'].upper()
        
        if symbol_upper not in self.symbols:
            return

        new_record = {
            'Open': float(k['o']),
            'High': float(k['h']),
            'Low': float(k['l']),
            'Close': float(k['c']),
            'Volume': float(k['v']),
            'symbol': symbol_upper
        }
        
        timestamp = pd.to_datetime(k['t'], unit='ms')
        self.latest_prices[symbol_upper] = new_record['Close']
        
        new_df = pd.DataFrame([new_record], index=[timestamp])
        self.market_data_cache = pd.concat([self.market_data_cache, new_df])
        self.market_data_cache = self.market_data_cache[~self.market_data_cache.index.duplicated(keep='last')]
        self.market_data_cache.to_parquet(config.RetrainingConfig.MARKET_DATA_CACHE_PATH)
        
        self.new_data_counter += 1
        print(f"📊 [{timestamp.strftime('%H:%M:%S')}] {symbol_upper}: ${new_record['Close']:.2f} | Data count: {self.new_data_counter}")

    def _create_agent_observation(self) -> Optional[dict]:
        """Create observation for the agent from current market data."""
        seq_len = config.TrainingConfig.SEQUENCE_LENGTH
        
        # Get recent data for processing
        df_for_processing = self.market_data_cache.groupby('symbol').tail(seq_len + 50)
        processed_df = add_technical_indicators(df_for_processing)
        
        # Process with RLDataProcessor
        processor = RLDataProcessor(
            features_to_use=config.DataConfig.FEATURES,
            sequence_length=seq_len
        )
        market_frame, _, _ = processor.process(processed_df.groupby('symbol').tail(seq_len + 1))
        
        if market_frame is None or len(market_frame) == 0:
            return None

        # Get portfolio state from realistic environment
        env_info = self.trading_env._get_info()
        
        portfolio_obs = [
            self.trading_env.cash / self.trading_env.equity if self.trading_env.equity > 0 else 1.0,
            self.trading_env.buying_power / self.trading_env.equity if self.trading_env.equity > 0 else 1.0,
            self.trading_env.margin_used / self.trading_env.equity if self.trading_env.equity > 0 else 0.0,
            self.trading_env.realized_pnl / config.TrainingConfig.INITIAL_BALANCE,
            self.trading_env.unrealized_pnl / self.trading_env.equity if self.trading_env.equity > 0 else 0.0
        ]
        
        # Add position details
        for symbol in self.symbols:
            position = self.trading_env.positions.get(symbol, self.trading_env._empty_position())
            current_price = self.latest_prices.get(symbol, 1.0)
            
            position_size = (position['qty'] * current_price / self.trading_env.equity 
                           if self.trading_env.equity > 0 else 0.0)
            avg_entry_norm = (position['avg_entry'] / current_price 
                            if current_price > 0 and position['avg_entry'] > 0 else 1.0)
            unrealized_pnl_norm = (position['unrealized_pnl'] / self.trading_env.equity 
                                 if self.trading_env.equity > 0 else 0.0)
            side_encoded = float(position['side'].value)
            
            portfolio_obs.extend([position_size, avg_entry_norm, unrealized_pnl_norm, side_encoded])
        
        portfolio_obs = np.array(portfolio_obs, dtype=np.float32)
        portfolio_obs = np.nan_to_num(portfolio_obs, nan=0.0, posinf=1.0, neginf=-1.0)
        portfolio_obs = np.clip(portfolio_obs, -10.0, 10.0)
        
        market_obs = np.nan_to_num(market_frame[-1].astype(np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
        
        return {"market": market_obs, "portfolio": portfolio_obs}

    def _execute_realistic_trades(self, action: np.ndarray) -> dict:
        """
        Execute trades using the realistic trading environment logic.
        CRITICAL: Actually posts trades to the connected broker - no simplification.
        The agent's raw action is fully respected and translated to broker orders.
        
        Action Space Architecture:
        - Continuous: [position_size_change, order_type, limit_price_offset] per asset
        - Shape: (num_assets * 3,)
        - position_size_change: -1.0 (full short) to +1.0 (full long)
        - order_type: 0.0-1.0 discretized to 8 order types (MARKET_BUY, MARKET_SELL, etc.)
        - limit_price_offset: -0.3 to +0.3 (percentage offset for limit/stop orders)
        
        Returns a summary of executed trades.
        """
        # Update environment's price history BEFORE incrementing step
        self._update_environment_prices()
        
        # Now increment step (will be within bounds)
        self.trading_env.current_step = len(self.trading_env.price_history) - 1
        
        
        # Decode agent's action - this is the FULL agent decision
        # NO SIMPLIFICATION - we respect every component of the action vector
        print(f"\n📊 Decoding Agent Action Vector")
        print(f"   Action Vector Length: {len(action)}")
        print(f"   Expected Length: {len(self.symbols) * 3}")
        
        decisions = self.trading_env._decode_action(action)
        print(f"   Decoded Decisions: {len(decisions)}")
        
        # Log each decision in detail
        for i, (symbol, pos_change, order_type, price_offset) in enumerate(decisions):
            print(f"   Decision {i+1}: {symbol}")
            print(f"      Position Change: {pos_change:+.4f} (-1=full short, +1=full long)")
            print(f"      Order Type: {order_type.name}")
            print(f"      Price Offset: {price_offset:+.4f} ({price_offset*100:+.2f}%)")
        
        trade_summary = {
            "total_trades": 0,
            "trades": [],
            "pending_orders": len(self.trading_env.pending_orders),
            "broker_orders": [],  # Track actual broker submissions
            "agent_decisions": len(decisions),
            "decisions_executed": 0,
            "decisions_filtered": 0
        }
        
        # Process pending orders first (check if any limit/stop orders should fill)
        filled_orders = len(self.trading_env.pending_orders)
        self.trading_env._process_pending_orders()
        filled_orders = filled_orders - len(self.trading_env.pending_orders)
        if filled_orders > 0:
            print(f"   ✅ {filled_orders} pending orders filled")
        
        # Execute new trades based on agent's decisions
        for symbol, position_change, order_type, price_offset in decisions:
            # Respect agent's threshold - if it wants to act, we act
            if abs(position_change) < 0.05:
                trade_summary["decisions_filtered"] += 1
                continue
            
            # Calculate exact target position based on agent's signal
            qty_delta = self.trading_env._calculate_target_position(symbol, position_change)
            
            if abs(qty_delta) < 0.001:
                trade_summary["decisions_filtered"] += 1
                continue
            
            original_idx = self.symbols.index(symbol)
            current_price = self.latest_prices.get(symbol, 0.0)
            
            if current_price == 0.0:
                print(f"   ⚠️  No price data for {symbol}, skipping")
                trade_summary["decisions_filtered"] += 1
                continue
            
            print(f"\n   🎯 Executing Agent Decision for {symbol}:")
            print(f"      Current Price: ${current_price:.4f}")
            print(f"      Target Qty Delta: {qty_delta:+.6f}")
            print(f"      Order Type: {order_type.name}")
            
            # Execute based on the agent's chosen order type
            trade = None
            broker_order = None
            
            if order_type == OrderType.CLOSE_POSITION:
                position = self.trading_env.positions[symbol]
                if position['qty'] != 0:
                    close_qty = -position['qty']
                    print(f"      Action: CLOSE {position['side'].name} position of {abs(close_qty):.6f}")
                    trade = self.trading_env._execute_market_order(symbol, close_qty, current_price)
                    
                    # POST TO BROKER: Close position
                    if trade and self.trading_env.mode == 'live':
                        broker_order = self._post_to_broker(
                            symbol=symbol,
                            side='sell' if position['side'] == PositionSide.LONG else 'buy',
                            quantity=abs(close_qty),
                            order_type='market'
                        )
                else:
                    print(f"      Action: No position to close, skipping")
                    trade_summary["decisions_filtered"] += 1
                    
            elif order_type in [OrderType.MARKET_BUY, OrderType.MARKET_SELL]:
                print(f"      Action: MARKET {order_type.name.split('_')[1]} {abs(qty_delta):.6f}")
                trade = self.trading_env._execute_market_order(symbol, qty_delta, current_price)
                
                # POST TO BROKER: Market order
                if trade and self.trading_env.mode == 'live':
                    broker_order = self._post_to_broker(
                        symbol=symbol,
                        side='buy' if qty_delta > 0 else 'sell',
                        quantity=abs(qty_delta),
                        order_type='market'
                    )
                
            elif order_type in [OrderType.LIMIT_BUY, OrderType.LIMIT_SELL]:
                limit_price = current_price * (1 + price_offset)
                print(f"      Action: LIMIT {order_type.name.split('_')[1]} {abs(qty_delta):.6f} @ ${limit_price:.4f}")
                order_obj = self.trading_env._create_order(symbol, order_type, qty_delta, limit_price)
                trade = {
                    "type": "limit_order_created",
                    "symbol": symbol,
                    "limit_price": limit_price,
                    "quantity": qty_delta,
                    "side": "buy" if qty_delta > 0 else "sell"
                }
                
                # POST TO BROKER: Limit order
                if order_obj and self.trading_env.mode == 'live':
                    broker_order = self._post_to_broker(
                        symbol=symbol,
                        side='buy' if qty_delta > 0 else 'sell',
                        quantity=abs(qty_delta),
                        order_type='limit',
                        price=limit_price
                    )
                    
            elif order_type == OrderType.STOP_LOSS:
                position = self.trading_env.positions[symbol]
                if position['qty'] != 0:
                    # Calculate stop price based on agent's price_offset signal
                    if position['side'] == PositionSide.LONG:
                        stop_price = current_price * (1 - abs(price_offset))
                    else:
                        stop_price = current_price * (1 + abs(price_offset))
                    
                    close_qty = -position['qty']
                    print(f"      Action: STOP-LOSS for {position['side'].name} @ ${stop_price:.4f}")
                    order_obj = self.trading_env._create_order(symbol, OrderType.STOP_LOSS, close_qty, stop_price)
                    trade = {
                        "type": "stop_loss_created",
                        "symbol": symbol,
                        "stop_price": stop_price,
                        "quantity": close_qty,
                        "side": "sell" if position['side'] == PositionSide.LONG else "buy"
                    }
                    
                    # POST TO BROKER: Stop-loss order
                    if order_obj and self.trading_env.mode == 'live':
                        broker_order = self._post_to_broker(
                            symbol=symbol,
                            side='sell' if position['side'] == PositionSide.LONG else 'buy',
                            quantity=abs(close_qty),
                            order_type='stop',
                            price=stop_price
                        )
                else:
                    print(f"      Action: No position for stop-loss, skipping")
                    trade_summary["decisions_filtered"] += 1
                        
            elif order_type == OrderType.TAKE_PROFIT:
                position = self.trading_env.positions[symbol]
                if position['qty'] != 0:
                    # Calculate take-profit price based on agent's price_offset signal
                    if position['side'] == PositionSide.LONG:
                        target_price = current_price * (1 + abs(price_offset))
                    else:
                        target_price = current_price * (1 - abs(price_offset))
                    
                    close_qty = -position['qty']
                    print(f"      Action: TAKE-PROFIT for {position['side'].name} @ ${target_price:.4f}")
                    order_obj = self.trading_env._create_order(symbol, OrderType.TAKE_PROFIT, close_qty, target_price)
                    trade = {
                        "type": "take_profit_created",
                        "symbol": symbol,
                        "target_price": target_price,
                        "quantity": close_qty,
                        "side": "sell" if position['side'] == PositionSide.LONG else "buy"
                    }
                    
                    # POST TO BROKER: Take-profit order (limit order at target)
                    if order_obj and self.trading_env.mode == 'live':
                        broker_order = self._post_to_broker(
                            symbol=symbol,
                            side='sell' if position['side'] == PositionSide.LONG else 'buy',
                            quantity=abs(close_qty),
                            order_type='limit',
                            price=target_price
                        )
                else:
                    print(f"      Action: No position for take-profit, skipping")
                    trade_summary["decisions_filtered"] += 1
            
            elif order_type == OrderType.HOLD:
                print(f"      Action: HOLD (no change)")
                trade_summary["decisions_filtered"] += 1
            
            if trade:
                trade_summary["total_trades"] += 1
                trade_summary["decisions_executed"] += 1
                trade_summary["trades"].append(trade)
                self.total_trades += 1
                print(f"      ✅ Trade executed in environment")
                
            if broker_order:
                trade_summary["broker_orders"].append(broker_order)
                print(f"      ✅ Order posted to broker: {broker_order.get('order_id', 'N/A')}")
        
        # Update account metrics after all trades
        self.trading_env._calculate_account_metrics()
        
        print(f"\n📈 Trade Execution Complete:")
        print(f"   Agent Decisions: {trade_summary['agent_decisions']}")
        print(f"   Decisions Executed: {trade_summary['decisions_executed']}")
        print(f"   Decisions Filtered: {trade_summary['decisions_filtered']}")
        print(f"   Broker Orders Posted: {len(trade_summary['broker_orders'])}")
        
        return trade_summary
    
    def _post_to_broker(self, symbol: str, side: str, quantity: float, 
                       order_type: str, price: float = None) -> Optional[dict]:
        """
        CRITICAL FUNCTION: Actually posts the order to the connected broker.
        This is where the agent's decisions become real trades.
        
        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT', 'AAPL')
            side: 'buy' or 'sell'
            quantity: Amount to trade
            order_type: 'market', 'limit', 'stop'
            price: Limit/stop price (optional for market orders)
            
        Returns:
            Broker's order confirmation or None if failed
        """
        try:
            # Format symbol for broker (e.g., Binance needs 'BTCUSDT', Alpaca needs 'BTC/USD')
            formatted_symbol = self._format_symbol_for_broker(symbol)
            
            # Round quantity based on broker requirements
            rounded_qty = self._round_quantity_for_broker(formatted_symbol, quantity)
            
            if rounded_qty == 0:
                print(f"⚠️  Quantity too small for {formatted_symbol}: {quantity}")
                return None
            
            # Post order to broker
            print(f"📤 POSTING TO BROKER: {side.upper()} {rounded_qty} {formatted_symbol} @ {order_type.upper()}" + 
                  (f" ${price:.2f}" if price else ""))
            
            broker_response = self.broker.create_order(
                symbol=formatted_symbol,
                order_type=side,
                quantity=rounded_qty,
                price=price
            )
            
            if broker_response.get('status') in ['ACCEPTED', 'FILLED', 'NEW']:
                print(f"✅ BROKER CONFIRMED: {broker_response.get('order_id', 'N/A')}")
                self.successful_trades += 1
            else:
                print(f"❌ BROKER REJECTED: {broker_response.get('reason', 'Unknown')}")
            
            return broker_response
            
        except Exception as e:
            print(f"❌ BROKER POST FAILED for {symbol}: {e}")
            traceback.print_exc()
            return None
    
    def _format_symbol_for_broker(self, symbol: str) -> str:
        """
        Format symbol according to broker requirements.
        Different brokers have different symbol formats.
        """
        account_type = config.LiveTraderConfig.ACTIVE_ACCOUNT
        
        if 'binance' in account_type:
            # Binance: 'BTCUSDT' (no separator)
            return symbol.replace('/', '').replace('-', '')
        
        elif 'alpaca' in account_type:
            # Alpaca: 'BTC/USD' or just 'AAPL' for stocks
            if 'USDT' in symbol:
                return symbol.replace('USDT', '/USD')
            return symbol
        
        elif 'oanda' in account_type:
            # OANDA: 'EUR_USD' (underscore separator)
            return symbol.replace('/', '_').replace('USDT', 'USD')
        
        return symbol
    
    def _round_quantity_for_broker(self, symbol: str, quantity: float) -> float:
        """
        Round quantity to broker's precision requirements.
        """
        account_type = config.LiveTraderConfig.ACTIVE_ACCOUNT
        
        if 'binance' in account_type:
            # Crypto typically allows many decimals
            if 'BTC' in symbol:
                return round(quantity, 6)  # BTC: 6 decimals
            else:
                return round(quantity, 3)  # Altcoins: 3 decimals
        
        elif 'alpaca' in account_type:
            # Stocks can be fractional or whole shares
            if config.RealisticTradingConfig.FRACTIONAL_SHARES:
                return round(quantity, 9)  # Alpaca supports 9 decimal places
            else:
                return int(quantity)  # Whole shares only
        
        elif 'oanda' in account_type:
            # Forex typically in units
            return int(quantity)
        
        return round(quantity, 8)  # Default: 8 decimals

    def _sync_environment_with_broker(self):
        """
        Synchronize the environment state with actual broker positions.
        Important for live trading to ensure consistency.
        """
        if config.RealisticTradingConfig.SYNC_WITH_BROKER:
            try:
                broker_positions = self.broker.get_positions()
                broker_summary = self.broker.get_account_summary(self.latest_prices)
                
                # Update environment with actual broker state
                if 'cash' in broker_summary:
                    self.trading_env.cash = broker_summary['cash']
                if 'equity' in broker_summary or 'portfolio_value' in broker_summary:
                    self.trading_env.equity = broker_summary.get('equity', broker_summary.get('portfolio_value', self.trading_env.equity))
                
                print(f"🔄 Synced with broker - Cash: ${self.trading_env.cash:,.2f}, Equity: ${self.trading_env.equity:,.2f}")
            except Exception as e:
                print(f"⚠️  Failed to sync with broker: {e}")

    def _get_portfolio_summary(self) -> dict:
        """Get current portfolio summary."""
        return {
            "equity": float(self.trading_env.equity),
            "cash": float(self.trading_env.cash),
            "buying_power": float(self.trading_env.buying_power),
            "margin_used": float(self.trading_env.margin_used),
            "realized_pnl": float(self.trading_env.realized_pnl),
            "unrealized_pnl": float(self.trading_env.unrealized_pnl),
            "max_drawdown": float(self.trading_env.max_drawdown),
            "total_trades": self.total_trades
        }

    def _get_positions_summary(self) -> List[dict]:
        """Get summary of all active positions."""
        positions = []
        for symbol, pos in self.trading_env.positions.items():
            if pos['qty'] != 0:
                positions.append({
                    "symbol": symbol,
                    "quantity": float(pos['qty']),
                    "side": pos['side'].name,
                    "avg_entry": float(pos['avg_entry']),
                    "market_value": float(pos['market_value']),
                    "unrealized_pnl": float(pos['unrealized_pnl']),
                    "current_price": float(self.latest_prices.get(symbol, 0.0))
                })
        return positions

    async def _data_broadcaster(self, websocket, path):
        """Handle Unity client connections."""
        print(f"🔌 Unity client connected from {websocket.remote_address}")
        self.connected_unity_clients.add(websocket)
        try:
            await websocket.wait_closed()
        finally:
            print("🔌 Unity client disconnected")
            self.connected_unity_clients.remove(websocket)

    async def _start_server(self):
        """Start WebSocket server for Unity."""
        async with websockets.serve(self._data_broadcaster, "localhost", self.websocket_server_port):
            print(f"🌐 WebSocket Server started on ws://localhost:{self.websocket_server_port}")
            await asyncio.Future()

    async def _broadcast_to_unity(self, data_dict):
        """Send data to all connected Unity clients."""
        if self.connected_unity_clients:
            payload = json.dumps(data_dict)
            await asyncio.gather(
                *[client.send(payload) for client in self.connected_unity_clients],
                return_exceptions=True
            )

    def _check_and_trigger_retraining(self):
        """Check if retraining threshold is met and start retraining."""
        if self.new_data_counter >= config.RetrainingConfig.RETRAIN_TRIGGER_COUNT:
            print("\n" + "=" * 70)
            print("🔄 RETRAINING TRIGGERED!")
            print("=" * 70)
            self.is_trading_paused = True
            
            try:
                print("🎓 Starting retraining with updated data...")
                
                self.agent = continue_model_training(
                    agent=self.agent,
                    data_df=self.market_data_cache,
                    model_name=self.model_name,
                    symbols=self.symbols,
                    optimized_params=self.optimized_params
                )
                
                print("✅ Retraining successful! Model updated.")
                
            except Exception as e:
                print(f"❌ Retraining failed: {e}")
                traceback.print_exc()
            
            self.lstm_states = None
            self.new_data_counter = 0
            self.is_trading_paused = False
            print("=" * 70)
            print("▶️  Trading Resumed with Retrained Model")
            print("=" * 70 + "\n")

    def run(self):
        """Start the enhanced live trading system."""
        print("\n" + "=" * 70)
        print("🚀 STARTING ENHANCED LIVE TRADING")
        print("=" * 70)
        
        self.broker.connect()
        
        # Start appropriate data feed based on broker type
        if self.use_websocket:
            print("📡 Starting WebSocket data feed...")
            self.websocket_manager.start()
        else:
            print(f"📡 Starting REST API polling (interval: {self.polling_interval}s)...")
        
        # Start Unity WebSocket server in separate thread
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        server_thread = threading.Thread(
            target=lambda: loop.run_until_complete(self._start_server()),
            daemon=True
        )
        server_thread.start()
        
        print("\n✅ All systems operational")
        print("📊 Press Ctrl+C to stop\n")
        
        try:
            if self.use_websocket:
                # WebSocket mode - wait for callbacks
                while self.websocket_manager.is_running:
                    self._display_status_update()
                    time.sleep(config.LiveTraderConfig.STATUS_UPDATE_INTERVAL_SECONDS)
            else:
                # Polling mode - actively fetch data
                while True:
                    self._poll_market_data()
                    self._display_status_update()
                    time.sleep(self.polling_interval)
                    
        except KeyboardInterrupt:
            print("\n⏹️  Stopping trading system...")
        finally:
            if self.websocket_manager:
                self.websocket_manager.stop()
            self._display_final_summary()
    
    def _poll_market_data(self):
        """
        Poll market data from REST API (for non-WebSocket brokers like Alpaca).
        Simulates the candle update that would come from WebSocket.
        """
        try:
            print(f"\n🔄 Polling market data at {datetime.now().strftime('%H:%M:%S')}...")
            
            successful_polls = 0
            failed_symbols = []
            
            for symbol in self.symbols:
                # Fetch latest bar from broker/data source
                latest_bar = self._fetch_latest_bar(symbol)
                
                if latest_bar is None:
                    failed_symbols.append(symbol)
                    continue
                
                # Check if this is a new candle
                bar_time = latest_bar['timestamp']
                if self.last_candle_time[symbol] == bar_time:
                    continue  # Already processed this candle
                
                self.last_candle_time[symbol] = bar_time
                
                # Format as candle_data (similar to WebSocket format)
                candle_data = {
                    'k': {
                        's': symbol,
                        't': int(bar_time.timestamp() * 1000),
                        'o': str(latest_bar['open']),
                        'h': str(latest_bar['high']),
                        'l': str(latest_bar['low']),
                        'c': str(latest_bar['close']),
                        'v': str(latest_bar['volume'])
                    }
                }
                
                # Process the new candle
                self.on_new_candle(candle_data)
                successful_polls += 1
            
            print(f"✅ Successfully polled {successful_polls}/{len(self.symbols)} symbols")
            
            if failed_symbols and successful_polls == 0:
                # All symbols failed - show helpful message
                print(f"\n⚠️  WARNING: No symbols returned data!")
                print(f"   This usually means:")
                print(f"   1. Symbols are not available on {config.LiveTraderConfig.ACTIVE_ACCOUNT}")
                print(f"   2. Market is closed (US stocks trade Mon-Fri 9:30am-4pm EST)")
                print(f"   3. Your data feed subscription doesn't include these symbols")
                print(f"\n   💡 TIP: Use well-known symbols like AAPL, TSLA, MSFT, GOOGL, AMZN")
                print(f"   Or enable SYMBOL_MODE='dynamic' in config to auto-discover valid symbols")
            elif failed_symbols:
                print(f"⚠️  Failed to fetch: {', '.join(failed_symbols[:5])}" + 
                      (f" and {len(failed_symbols)-5} more" if len(failed_symbols) > 5 else ""))
                
        except Exception as e:
            print(f"❌ Error polling market data: {e}")
            traceback.print_exc()
    
    def _fetch_latest_bar(self, symbol: str) -> Optional[dict]:
        """
        Fetch the latest price bar for a symbol from the broker.
        """
        try:
            account_type = config.LiveTraderConfig.ACTIVE_ACCOUNT
            
            if 'alpaca' in account_type:
                # For Alpaca, use latest trade/quote instead of bars
                # Paper accounts have limited bar access but can get latest trades
                try:
                    # Get latest trade for the symbol
                    latest_trade = self.broker.client.get_latest_trade(symbol)
                    
                    if not latest_trade:
                        return None
                    
                    # Create a synthetic bar from the latest trade
                    # Since we don't have OHLCV from a single trade, we use the trade price
                    trade_price = float(latest_trade.price)
                    trade_time = latest_trade.timestamp
                    
                    # Handle timezone
                    if hasattr(trade_time, 'tz_localize'):
                        trade_time = trade_time.tz_localize(None)
                    elif hasattr(trade_time, 'tz_convert'):
                        trade_time = trade_time.tz_convert(None).replace(tzinfo=None)
                    
                    # For live trading, we create a synthetic OHLC bar
                    # This is acceptable since we're trading on the latest price
                    return {
                        'timestamp': trade_time,
                        'open': trade_price,
                        'high': trade_price,
                        'low': trade_price,
                        'close': trade_price,
                        'volume': float(latest_trade.size) if hasattr(latest_trade, 'size') else 1.0
                    }
                    
                except AttributeError:
                    # Fallback: Try to get latest quote instead
                    try:
                        latest_quote = self.broker.client.get_latest_quote(symbol)
                        
                        if not latest_quote:
                            return None
                        
                        # Use bid-ask midpoint
                        mid_price = (float(latest_quote.ask_price) + float(latest_quote.bid_price)) / 2
                        quote_time = latest_quote.timestamp
                        
                        if hasattr(quote_time, 'tz_localize'):
                            quote_time = quote_time.tz_localize(None)
                        elif hasattr(quote_time, 'tz_convert'):
                            quote_time = quote_time.tz_convert(None).replace(tzinfo=None)
                        
                        return {
                            'timestamp': quote_time,
                            'open': mid_price,
                            'high': float(latest_quote.ask_price),
                            'low': float(latest_quote.bid_price),
                            'close': mid_price,
                            'volume': float(latest_quote.ask_size + latest_quote.bid_size) if hasattr(latest_quote, 'ask_size') else 1.0
                        }
                    except Exception as e2:
                        if not hasattr(self, '_logged_invalid_symbols'):
                            self._logged_invalid_symbols = set()
                        if symbol not in self._logged_invalid_symbols:
                            print(f"   ⚠️  Cannot get data for {symbol}: {str(e2)[:50]}")
                            self._logged_invalid_symbols.add(symbol)
                        return None
                
                except Exception as e:
                    # Symbol might not exist or not be tradeable
                    if 'symbol' in str(e).lower() or 'not found' in str(e).lower() or 'subscription' in str(e).lower():
                        if not hasattr(self, '_logged_invalid_symbols'):
                            self._logged_invalid_symbols = set()
                        if symbol not in self._logged_invalid_symbols:
                            print(f"   ⚠️  Cannot access {symbol}: Limited data feed")
                            self._logged_invalid_symbols.add(symbol)
                        return None
                    raise
            
            elif 'oanda' in account_type:
                # Use OANDA API to get latest candles
                # Map timeframe to OANDA granularity
                granularity_map = {
                    '1m': 'M1',
                    '5m': 'M5',
                    '15m': 'M15',
                    '30m': 'M30',
                    '1h': 'H1',
                    '4h': 'H4',
                    '1d': 'D'
                }
                oanda_granularity = granularity_map.get(
                    config.DataConfig.TIMEFRAME,
                    'M1'
                )
                
                # Format symbol for OANDA (e.g., EUR_USD)
                oanda_symbol = symbol.replace('/', '_').replace('-', '_')
                
                try:
                    # Fetch candles using broker's get_candles method
                    candles = self.broker.get_candles(
                        instrument=oanda_symbol,
                        granularity=oanda_granularity,
                        count=5  # Get last 5 candles
                    )
                    
                    if not candles:
                        return None
                    
                    # Get the latest complete candle
                    latest = candles[-1]
                    
                    # Check if candle is complete
                    if not latest.get('complete', True):
                        # Use second-to-last if latest is incomplete
                        if len(candles) > 1:
                            latest = candles[-2]
                        else:
                            return None
                    
                    # Parse OANDA candle format
                    mid = latest.get('mid', {})
                    timestamp = pd.to_datetime(latest['time'])
                    
                    return {
                        'timestamp': timestamp,
                        'open': float(mid.get('o', 0)),
                        'high': float(mid.get('h', 0)),
                        'low': float(mid.get('l', 0)),
                        'close': float(mid.get('c', 0)),
                        'volume': float(latest.get('volume', 0))
                    }
                    
                except Exception as e:
                    if 'instrument' in str(e).lower() or 'invalid' in str(e).lower():
                        if not hasattr(self, '_logged_invalid_symbols'):
                            self._logged_invalid_symbols = set()
                        if symbol not in self._logged_invalid_symbols:
                            print(f"   ⚠️  Invalid OANDA instrument: {symbol}")
                            self._logged_invalid_symbols.add(symbol)
                        return None
                    raise
            
            else:
                print(f"⚠️  Polling not supported for {account_type}")
                return None
                
        except Exception as e:
            # Suppress repetitive errors
            if not hasattr(self, '_logged_fetch_errors'):
                self._logged_fetch_errors = {}
            
            error_key = f"{symbol}_{str(e)[:50]}"
            if error_key not in self._logged_fetch_errors:
                print(f"⚠️  Error fetching bar for {symbol}: {e}")
                self._logged_fetch_errors[error_key] = True
            
            return None

    
    def _update_environment_prices(self):
        """
        Update the trading environment's price history with latest market prices.
        This prevents index out-of-bounds errors in live mode.
        """
        # Create a new price row with current prices
        current_prices = pd.Series(self.latest_prices, name=datetime.now())
        
        # Append to environment's price history
        new_price_row = pd.DataFrame([current_prices], columns=self.symbols)
        self.trading_env.price_history = pd.concat(
            [self.trading_env.price_history, new_price_row],
            ignore_index=False
        )
        
        # Keep only the most recent data to prevent memory bloat
        # Keep last 1000 rows (configurable)
        max_history_rows = 1000
        if len(self.trading_env.price_history) > max_history_rows:
            self.trading_env.price_history = self.trading_env.price_history.tail(max_history_rows)
            # Reset current_step to valid range
            self.trading_env.current_step = len(self.trading_env.price_history) - 1

    
    def _display_status_update(self):
        """Display formatted status update."""
        timestamp = datetime.now().strftime('%H:%M:%S')
        
        print("\n" + "=" * 70)
        print(f"📊 PORTFOLIO STATUS - {timestamp}")
        print("=" * 70)
        print(f"Broker: {config.LiveTraderConfig.ACTIVE_ACCOUNT}")
        print(f"Equity: ${self.trading_env.equity:,.2f} | "
              f"Cash: ${self.trading_env.cash:,.2f} | "
              f"Buying Power: ${self.trading_env.buying_power:,.2f}")
        print(f"P&L: Realized ${self.trading_env.realized_pnl:,.2f} | "
              f"Unrealized ${self.trading_env.unrealized_pnl:,.2f}")
        print(f"Max Drawdown: {self.trading_env.max_drawdown*100:.2f}% | "
              f"Total Trades: {self.total_trades}")
        
        # Show active positions
        active_positions = [p for p in self.trading_env.positions.values() if p['qty'] != 0]
        if active_positions:
            print(f"\n📈 Active Positions: {len(active_positions)}")
            for symbol, pos in self.trading_env.positions.items():
                if pos['qty'] != 0:
                    side = "🟢 LONG" if pos['side'] == PositionSide.LONG else "🔴 SHORT"
                    pnl_color = "+" if pos['unrealized_pnl'] >= 0 else ""
                    print(f"   {side} {symbol}: {abs(pos['qty']):.4f} @ ${pos['avg_entry']:.2f} | "
                          f"P&L: {pnl_color}${pos['unrealized_pnl']:.2f}")
        
        # Show pending orders
        if self.trading_env.pending_orders:
            print(f"\n⏳ Pending Orders: {len(self.trading_env.pending_orders)}")
            for order in self.trading_env.pending_orders[:5]:  # Show first 5
                print(f"   {order.order_type.name}: {abs(order.quantity):.4f} {order.symbol} @ ${order.price:.2f}")
        
        print("=" * 70)

    def _display_final_summary(self):
        """Display final trading session summary."""
        session_duration = datetime.now() - self.episode_start_time
        
        print("\n" + "=" * 70)
        print("📊 TRADING SESSION SUMMARY")
        print("=" * 70)
        print(f"Duration: {session_duration}")
        print(f"Total Trades: {self.total_trades}")
        print(f"Final Equity: ${self.trading_env.equity:,.2f}")
        print(f"Total P&L: ${self.trading_env.realized_pnl + self.trading_env.unrealized_pnl:,.2f}")
        print(f"Return: {((self.trading_env.equity / config.TrainingConfig.INITIAL_BALANCE - 1) * 100):.2f}%")
        print(f"Max Drawdown: {self.trading_env.max_drawdown*100:.2f}%")
        print("=" * 70 + "\n")


if __name__ == '__main__':
    trader = EnhancedLiveTrader()
    
    # Test broker connection
    print("\n🔍 Testing broker connection...")
    trader.broker.connect()
    summary = trader.broker.get_account_summary(trader.latest_prices)
    positions = trader.broker.get_positions()
    
    print(f"\n✅ Broker connected successfully!")
    print(f"Account Summary: {summary}")
    print(f"Positions: {positions}\n")
    
    # Uncomment to start live trading
    trader.run()
