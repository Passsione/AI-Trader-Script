# realistic_trading_environment.py
"""
A realistic multi-asset trading environment that mirrors actual broker capabilities.
Integrates with Alpaca Paper Trading for transferable agent training.

Key Features:
- Long and short positions
- Margin trading
- Multiple order types (market, limit, stop-loss, take-profit)
- Position sizing constraints
- Broker-specific rules and fees
- Account equity tracking
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from enum import Enum
import alpaca_trade_api as tradeapi
from datetime import datetime

import config
from symbol_manager import get_symbol_manager


class OrderType(Enum):
    """Types of orders the agent can place"""
    MARKET_BUY = 0
    MARKET_SELL = 1
    LIMIT_BUY = 2
    LIMIT_SELL = 3
    STOP_LOSS = 4
    TAKE_PROFIT = 5
    CLOSE_POSITION = 6
    HOLD = 7


class PositionSide(Enum):
    """Position direction"""
    LONG = 1
    SHORT = -1
    FLAT = 0


class Order:
    """Represents a pending order"""
    def __init__(self, order_id: int, symbol: str, order_type: OrderType, 
                 quantity: float, price: float, created_step: int):
        self.order_id = order_id
        self.symbol = symbol
        self.order_type = order_type
        self.quantity = quantity
        self.price = price
        self.created_step = created_step
        self.status = 'PENDING'
        self.filled_price = None
        self.filled_step = None


class RealisticTradingEnv(gym.Env):
    """
    A realistic multi-asset trading environment for RL.
    
    Action Space:
    - Continuous: [position_size_change, order_type, limit_price_offset]
      * position_size_change: -1 (full short) to +1 (full long)
      * order_type: 0-7 (discretized order types)
      * limit_price_offset: -0.1 to +0.1 (percentage offset for limit orders)
    
    Observation Space:
    - Market data: (num_assets, seq_len, num_features)
    - Portfolio state: [equity, cash, margin_used, buying_power, positions...]
    - Position details: [size, avg_entry, unrealized_pnl, side] per asset
    """
    
    metadata = {'render_modes': ['human']}

    def __init__(
        self,
        market_frames: np.ndarray,
        price_history: pd.DataFrame,
        symbols: List[str],
        initial_balance: float=100000,
        broker_type: str = 'alpaca_paper',
        use_margin: bool = True,
        margin_multiplier: float = 2.0,
        allow_shorting: bool = True,
        transaction_fee_percent: float = 0.0,
        min_order_value: float = 1.0,
        shuffle_assets: bool = False,
        mode: str = 'training'  # 'training' or 'live'
    ):
        super().__init__()
        
        # Core data
        self.market_frames = market_frames
        self.price_history = price_history
        self.original_symbols = tuple(symbols)
        self.num_timesteps, self.num_assets, self.seq_len, self.num_features = market_frames.shape
        
        # Trading parameters
        self.initial_balance = initial_balance
        self.broker_type = broker_type
        self.use_margin = use_margin
        self.margin_multiplier = margin_multiplier if use_margin else 1.0
        self.allow_shorting = allow_shorting
        self.transaction_fee = transaction_fee_percent
        self.min_order_value = min_order_value
        self.shuffle_assets = shuffle_assets
        self.mode = mode
        
        
        # Account state
        self.current_step = 0
        self.cash = initial_balance
        self.equity = initial_balance
        self.excess_equity = 0.0
        self.margin_used = 0.0
        self.margin_requirement = 0.0
        self.buying_power = initial_balance * self.margin_multiplier
        
        # Position tracking: {symbol: {'qty': float, 'side': PositionSide, 'avg_entry': float, 'market_value': float}}
        self.positions: Dict[str, Dict] = {symbol: self._empty_position() for symbol in symbols}
        
        # Broker integration
        self.broker_client = None
        if mode == 'live' and broker_type == 'alpaca_paper':
            self._init_alpaca_client()
        
        # Order management
        self.pending_orders: List[Order] = []
        self.order_id_counter = 0
        self.trade_history = []
        self.trades_this_step = []
        
        # Performance tracking
        self.realized_pnl = 0.0
        self.unrealized_pnl = 0.0
        self.peak_equity = self.equity
        self.max_drawdown = 0.0
        
        # Shuffling support
        self.current_asset_order = np.arange(self.num_assets)
        self.current_symbols_in_order = self.original_symbols
        
        # Symbol manager
        self.symbol_manager = get_symbol_manager()
        self.symbol_ids = [self.symbol_manager.get_symbol_id(s) for s in self.original_symbols]
        self.symbol_to_original_index = {sid: i for i, sid in enumerate(self.symbol_ids)}
        
        # Define action space: [position_change, order_type, price_offset] per asset
        self.action_space = spaces.Box(
            low=np.array([[-1.0, 0.0, -0.3]] * self.num_assets).flatten(),
            high=np.array([[1.0, 1.0, 0.3]] * self.num_assets).flatten(),
            dtype=np.float32
        )
        
        # Define observation space
        self.observation_space = spaces.Dict({
            "market": spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(self.num_assets, self.seq_len, self.num_features),
                dtype=np.float32
            ),
            "portfolio": spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(5 + self.num_assets * 4,),
                dtype=np.float32
            )
        })

    def _init_alpaca_client(self):
        """Initialize connection to Alpaca paper trading"""
        try:
            broker_config = config.LiveTraderConfig.BROKER_CONFIGS[self.broker_type]
            self.broker_client = tradeapi.REST(
                broker_config['api_key'],
                broker_config['api_secret'],
                base_url=broker_config['paper_url'],
                api_version='v2'
            )
            account = self.broker_client.get_account()
            print(f"Connected to Alpaca Paper Trading. Account: {account.account_number}")
            
            # Sync initial state with broker
            self.cash = float(account.cash)
            self.equity = float(account.equity)
            self.buying_power = float(account.buying_power)
            
        except Exception as e:
            print(f"Failed to connect to Alpaca: {e}")
            raise

    def _empty_position(self) -> Dict:
        """Create an empty position dictionary"""
        return {
            'qty': 0.0,
            'side': PositionSide.FLAT,
            'avg_entry': 0.0,
            'market_value': 0.0,
            'unrealized_pnl': 0.0
        }

    # def _get_current_prices(self) -> np.ndarray:
    #     """Get current prices for all assets"""
    #     return self.price_history.iloc[self.current_step].values

    def _get_current_prices(self) -> np.ndarray:
        """
        Get current market prices for all symbols.
        Handles both training mode (using price_history) and live mode (using latest prices).
        """
        if self.mode == 'live':
            # In live mode, use the last available prices
            if len(self.price_history) > 0:
                return self.price_history.iloc[-1].values
            else:
                # Fallback: return zeros if no history
                return np.zeros(len(self.symbols))
        else:
            # Training mode: use current_step
            if self.current_step < len(self.price_history):
                return self.price_history.iloc[self.current_step].values
            else:
                # Fallback to last row if out of bounds
                return self.price_history.iloc[-1].values

    def _update_positions_market_value(self):
        """Update market value and unrealized PnL for all positions"""
        current_prices = self._get_current_prices()
        
        for i, symbol in enumerate(self.original_symbols):
            position = self.positions[symbol]
            if position['qty'] != 0:
                current_price = current_prices[i]
                position['market_value'] = abs(position['qty']) * current_price
                
                # Calculate unrealized PnL
                if position['side'] == PositionSide.LONG:
                    position['unrealized_pnl'] = position['qty'] * (current_price - position['avg_entry'])
                elif position['side'] == PositionSide.SHORT:
                    position['unrealized_pnl'] = abs(position['qty']) * (position['avg_entry'] - current_price)
                else:
                    position['unrealized_pnl'] = 0.0

    def _calculate_account_metrics(self):
        """Calculate current account equity, margin, and buying power"""
        current_prices = self._get_current_prices()
        
        # Calculate total market value of positions
        total_position_value = 0.0
        total_long_value = 0.0
        total_short_value = 0.0
        total_unrealized_pnl = 0.0
        
        for i, symbol in enumerate(self.original_symbols):
            position = self.positions[symbol]
            if position['qty'] != 0:
                current_price = current_prices[i]
                position_value = abs(position['qty']) * current_price
                total_position_value += position_value
                
                # Update unrealized PnL
                if position['side'] == PositionSide.LONG:
                    market_value = position['qty'] * current_price
                    total_long_value += market_value
                    pnl = position['qty'] * (current_price - position['avg_entry'])
                elif position['side'] == PositionSide.SHORT:
                    market_value = -abs(position['qty']) * current_price
                    total_short_value += market_value  # This will be negative

                    pnl = abs(position['qty']) * (position['avg_entry'] - current_price)
                else:
                    pnl = 0.0
                
                position['unrealized_pnl'] = pnl
                total_unrealized_pnl += pnl
        
        # Calculate equity
        self.unrealized_pnl = total_unrealized_pnl
        self.equity = self.cash + total_long_value + total_short_value + total_unrealized_pnl

        # Reg T initial margin: 50% of position value
        # Maintenance margin: 25% of position value (typically)
        
        # For long positions: need to maintain 25% of market value
        long_margin_requirement = total_long_value * 0.25
        
        # For short positions: need to maintain 30% of market value (shorts are riskier)
        short_margin_requirement = abs(total_short_value) * 0.30
        

        # Calculate margin used (for short positions and leveraged longs)
        self.margin_used = long_margin_requirement + short_margin_requirement if self.use_margin else 0.0

        self.margin_requirement =  long_margin_requirement + short_margin_requirement

        self.excess_equity = self.equity - self.margin_requirement

        # Calculate buying power
        if self.use_margin:
            self.buying_power = self.excess_equity * self.margin_multiplier
            # Cap buying power (can't exceed total leveraged equity)
            max_buying_power = (self.equity * self.margin_multiplier) - (total_long_value + abs(total_short_value))
            self.buying_power = min(self.buying_power, max_buying_power)
        else:
            self.buying_power = self.cash
        
        self.buying_power = max(0, self.buying_power)
        
        # Track drawdown
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity
        
        current_drawdown = (self.peak_equity - self.equity) / self.peak_equity if self.peak_equity > 0 else 0
        self.max_drawdown = max(self.max_drawdown, current_drawdown)

    def _create_order(self, symbol: str, order_type: OrderType, qty_delta: float, 
                     limit_price: Optional[float] = None) -> Optional[Order]:
        """
        Create a new order (market, limit, stop-loss, or take-profit)
        """
        current_prices = self._get_current_prices()
        symbol_idx = self.original_symbols.index(symbol)
        current_price = current_prices[symbol_idx]
        
        # Validate order size
        if abs(qty_delta) * current_price < self.min_order_value:
            return None
        
        # Create order object
        self.order_id_counter += 1
        order = Order(
            order_id=self.order_id_counter,
            symbol=symbol,
            order_type=order_type,
            quantity=qty_delta,
            price=limit_price if limit_price else current_price,
            created_step=self.current_step
        )
        
        # Market orders execute immediately
        if order_type in [OrderType.MARKET_BUY, OrderType.MARKET_SELL, OrderType.CLOSE_POSITION]:
            return self._execute_market_order(symbol, qty_delta, current_price)
        
        # Other orders are queued
        self.pending_orders.append(order)
        return order

    def _process_pending_orders(self):
        """
        Check all pending orders and execute if conditions are met
        """
        current_prices = self._get_current_prices()
        
        filled_orders = []
        
        for order in self.pending_orders:
            symbol_idx = self.original_symbols.index(order.symbol)
            current_price = current_prices[symbol_idx]
            
            should_fill = False
            fill_price = None
            
            # Limit buy: fill if price drops to or below limit
            if order.order_type == OrderType.LIMIT_BUY and current_price <= order.price:
                should_fill = True
                fill_price = order.price
            
            # Limit sell: fill if price rises to or above limit
            elif order.order_type == OrderType.LIMIT_SELL and current_price >= order.price:
                should_fill = True
                fill_price = order.price
            
            # Stop-loss: trigger if price drops below stop price
            elif order.order_type == OrderType.STOP_LOSS:
                position = self.positions[order.symbol]
                if position['side'] == PositionSide.LONG and current_price <= order.price:
                    should_fill = True
                    fill_price = current_price  # Market execution after trigger
                elif position['side'] == PositionSide.SHORT and current_price >= order.price:
                    should_fill = True
                    fill_price = current_price
            
            # Take-profit: trigger if price reaches profit target
            elif order.order_type == OrderType.TAKE_PROFIT:
                position = self.positions[order.symbol]
                if position['side'] == PositionSide.LONG and current_price >= order.price:
                    should_fill = True
                    fill_price = current_price
                elif position['side'] == PositionSide.SHORT and current_price <= order.price:
                    should_fill = True
                    fill_price = current_price
            
            if should_fill:
                # Execute the order
                trade = self._execute_market_order(order.symbol, order.quantity, fill_price)
                
                if trade:
                    order.status = 'FILLED'
                    order.filled_price = fill_price
                    order.filled_step = self.current_step
                    filled_orders.append(order)
        
        # Remove filled orders from pending
        for order in filled_orders:
            self.pending_orders.remove(order)

    def _execute_market_order(self, symbol: str, qty_delta: float, current_price: float) -> Optional[Dict]:
        """
        Execute a market order to change position by qty_delta
        qty_delta > 0: buy/cover
        qty_delta < 0: sell/short
        """
        if abs(qty_delta) * current_price < self.min_order_value:
            return None
        
        position = self.positions[symbol]
        current_qty = position['qty']
        current_side = position['side']
        
        # Calculate order details
        order_value = abs(qty_delta) * current_price
        fee = order_value * self.transaction_fee
        
        # Check if we have sufficient buying power
        if qty_delta > 0:  # Buying/covering
            total_cost = order_value + fee
            if total_cost > self.buying_power:
                # Scale down the order to fit buying power
                affordable_qty = (self.buying_power - fee) / current_price
                qty_delta = min(qty_delta, affordable_qty)
                order_value = qty_delta * current_price
                fee = order_value * self.transaction_fee
                total_cost = order_value + fee
                
                if total_cost < self.min_order_value:
                    return None
        
        # Check shorting permission
        if qty_delta < 0 and current_qty + qty_delta < 0 and not self.allow_shorting:
            return None
        
        # Determine if this is opening, closing, or reversing a position
        new_qty = current_qty + qty_delta
        
        # Execute the trade
        if qty_delta > 0:  # Buying
            self.cash -= (order_value + fee)
        else:  # Selling
            self.cash += (order_value - fee)
        
        # Update position
        if new_qty == 0:
            # Closing position - realize PnL
            realized_pnl = position['unrealized_pnl']
            self.realized_pnl += realized_pnl
            self.positions[symbol] = self._empty_position()
            
        elif (current_qty >= 0 and new_qty >= 0) or (current_qty <= 0 and new_qty <= 0):
            # Adding to position - update average entry
            if current_qty == 0:
                # Opening new position
                position['avg_entry'] = current_price
                position['side'] = PositionSide.LONG if new_qty > 0 else PositionSide.SHORT
            else:
                # Adding to existing position
                total_cost = (position['avg_entry'] * abs(current_qty)) + (current_price * abs(qty_delta))
                position['avg_entry'] = total_cost / abs(new_qty)
            
            position['qty'] = new_qty
            
        else:
            # Reversing position - close old and open new
            # First realize PnL from closing the old position
            close_qty = -current_qty
            if current_side == PositionSide.LONG:
                close_pnl = close_qty * (current_price - position['avg_entry'])
            else:
                close_pnl = abs(close_qty) * (position['avg_entry'] - current_price)
            
            self.realized_pnl += close_pnl
            
            # Then open new position in opposite direction
            remaining_qty = new_qty
            position['qty'] = remaining_qty
            position['avg_entry'] = current_price
            position['side'] = PositionSide.LONG if remaining_qty > 0 else PositionSide.SHORT
            position['unrealized_pnl'] = 0.0
        
        # Record trade
        trade = {
            'step': self.current_step,
            'symbol': symbol,
            'type': 'market',
            'side': 'buy' if qty_delta > 0 else 'sell',
            'quantity': abs(qty_delta),
            'price': current_price,
            'fee': fee,
            'new_position_qty': new_qty
        }
        
        self.trades_this_step.append(trade)
        return trade

    def _execute_live_order(self, symbol: str, qty_delta: float):
        """Execute order on actual Alpaca paper account"""
        if self.broker_client is None:
            return
        
        try:
            # Determine side
            side = 'buy' if qty_delta > 0 else 'sell'
            
            # Submit market order to Alpaca
            order = self.broker_client.submit_order(
                symbol=symbol,
                qty=int(abs(qty_delta)),
                side=side,
                type='market',
                time_in_force=config.AlpacaIntegrationConfig.TIME_IN_FORCE
            )
            
            print(f"Live order submitted: {side.upper()} {abs(qty_delta)} {symbol}")
            return order
            
        except Exception as e:
            print(f"Failed to execute live order: {e}")
            return None

    def _decode_action(self, action: np.ndarray) -> List[Tuple[str, float, OrderType, float]]:
        """
        Decode the continuous action array into trading decisions
        Returns: [(symbol, qty_delta, order_type, limit_price_offset), ...]
        """
        # Reshape action: (num_assets * 3) -> (num_assets, 3)
        action_matrix = action.reshape(self.num_assets, 3)
        
        decisions = []
        
        for i, symbol in enumerate(self.current_symbols_in_order):
            position_change = action_matrix[i, 0]  # -1 to 1
            order_type_raw = action_matrix[i, 1]    # 0 to 1
            price_offset = action_matrix[i, 2]      # -0.1 to 0.1
            
            # Skip if change is too small
            if abs(position_change) < 0.05:
                continue
            
            # Discretize order type (0-7)
            order_type_idx = int(order_type_raw * 7.99)  # 0-7
            order_type = OrderType(order_type_idx)
            
            decisions.append((symbol, position_change, order_type, price_offset))
        
        return decisions

    def _calculate_target_position(self, symbol: str, position_change: float) -> float:
        """
        Calculate target quantity change based on position_change signal
        position_change: -1 (max short) to +1 (max long)
        """
        current_prices = self._get_current_prices()
        symbol_idx = self.original_symbols.index(symbol)
        current_price = current_prices[symbol_idx]
        
        # Calculate maximum position size based on buying power
        max_position_value = self.buying_power * 0.95  # Leave 5% buffer
        max_qty = max_position_value / current_price
        
        # Scale position change to actual quantity
        target_qty_delta = position_change * max_qty
        
        return target_qty_delta

    def reset(self, seed=None):
        """Reset the environment to initial state"""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.cash = self.initial_balance
        self.equity = self.initial_balance
        self.excess_equity = 0.0
        self.margin_used = 0.0
        self.margin_requirement = 0.0
        self.buying_power = self.initial_balance * self.margin_multiplier
        
        self.positions = {symbol: self._empty_position() for symbol in self.original_symbols}
        self.pending_orders = []
        self.order_id_counter = 0
        self.trade_history = []
        self.trades_this_step = []
        
        self.realized_pnl = 0.0
        self.unrealized_pnl = 0.0
        self.peak_equity = self.initial_balance
        self.max_drawdown = 0.0
        
        return self._get_obs(), self._get_info()

    def _get_obs(self):
        """Construct observation for the agent"""
        if self.shuffle_assets:
            self.current_asset_order = np.random.permutation(self.num_assets)
        else:
            self.current_asset_order = np.arange(self.num_assets)
        
        # Shuffle market data
        market_obs = self.market_frames[self.current_step][self.current_asset_order]
        self.current_symbols_in_order = [self.original_symbols[i] for i in self.current_asset_order]
        
        # Build portfolio observation
        if self.equity <= 0:
            self.equity = 1.0  # Prevent division by zero
        
        # Account metrics (normalized)
        portfolio_obs = [
            self.cash / self.equity if self.equity > 0 else 0.0,
            self.buying_power / self.equity if self.equity > 0 else 0.0,
            self.margin_used / self.equity if self.equity > 0 else 0.0,
            self.realized_pnl / self.initial_balance,
            self.unrealized_pnl / self.equity if self.equity > 0 else 0.0
        ]
        
        # Position details for each asset (in shuffled order)
        current_prices = self._get_current_prices()
        for i in self.current_asset_order:
            symbol = self.original_symbols[i]
            position = self.positions[symbol]
            current_price = current_prices[i]
            
            # Normalize position metrics
            position_size = position['qty'] * current_price / self.equity if self.equity > 0 else 0.0
            avg_entry_norm = position['avg_entry'] / current_price if current_price > 0 else 1.0
            unrealized_pnl_norm = position['unrealized_pnl'] / self.equity if self.equity > 0 else 0.0
            side_encoded = float(position['side'].value)
            
            portfolio_obs.extend([position_size, avg_entry_norm, unrealized_pnl_norm, side_encoded])
        
        portfolio_obs = np.array(portfolio_obs, dtype=np.float32)
        portfolio_obs = np.nan_to_num(portfolio_obs, nan=0.0, posinf=1.0, neginf=-1.0)
        portfolio_obs = np.clip(portfolio_obs, -10.0, 10.0)
        
        market_obs = np.nan_to_num(market_obs, nan=0.0, posinf=1.0, neginf=-1.0)
        
        return {"market": market_obs, "portfolio": portfolio_obs}

    def _get_info(self):
        """Return auxiliary information"""
        return {
            "step": self.current_step,
            "equity": self.equity,  # Total account value
            "free_equity": self.excess_equity,  # "Free and clear" value
            "margin_requirement": self.margin_requirement,  # Pledged as collateral
            "cash": self.cash,
            "buying_power": self.buying_power,
            "margin_used": self.margin_used,
            "realized_pnl": self.realized_pnl,
            "unrealized_pnl": self.unrealized_pnl,
            "portfolio_value": self.equity - self.unrealized_pnl,
            "max_drawdown": self.max_drawdown,
            "num_positions": sum(1 for p in self.positions.values() if p['qty'] != 0),
            "num_pending_orders": len(self.pending_orders),
            "trades_this_step": self.trades_this_step.copy(),
            "positions": {s: p.copy() for s, p in self.positions.items() if p['qty'] != 0},
            # Useful ratios
            "margin_utilization": self.margin_used / self.equity if self.equity > 0 else 0,
            "excess_equity_ratio": self.excess_equity / self.equity if self.equity > 0 else 0,
            
            # Risk metrics
            "leverage_ratio": (self.margin_used / self.equity) if self.use_margin and self.equity > 0 else 0,
            "distance_to_margin_call": (self.equity - self.margin_used) / self.margin_used if self.margin_used > 0 else float('inf'),
        }

    def should_extract_profits(self, current_equity):
        """
        When to take profits for living expenses
        """
        # Only extract if we're profitable
        if current_equity <= self.capital:
            return 0
        
        # Calculate excess profits
        profit = current_equity - self.capital
        
        # Extract quarterly (not monthly, for tax efficiency)
        # Extract 20% of profits (let 80% compound)
        if self.current_month % 3 == 0:
            extract_amount = min(
                profit * 0.2,
                self.monthly_expenses * 3  # 3 months expenses
            )
            return extract_amount
        
        return 0
    
    def rebalance_portfolio(self, agent_equity):
        """
        Periodic rebalancing
        """
        extraction = self.should_extract_profits(agent_equity)
        
        if extraction > 0:
            # Agent realizes profits
            self.reserve_cash += extraction
            self.trading_capital = agent_equity - extraction
            
            print(f"Extracted ${extraction:,.2f} for living expenses")
            print(f"Remaining trading capital: ${self.trading_capital:,.2f}")

    def step(self, action):
        """Execute one time step"""
        self.current_step += 1
        self.trades_this_step = []
        
        # Process pending orders first
        self._process_pending_orders()
        
        # Decode action into trading decisions
        decisions = self._decode_action(action)
        
        # Get current prices
        current_prices = self._get_current_prices()
        
        # Execute trades based on order type
        for symbol, position_change, order_type, price_offset in decisions:
            # Calculate target quantity change
            qty_delta = self._calculate_target_position(symbol, position_change)
            
            if abs(qty_delta) < 0.01:  # Skip very small orders
                continue
            
            # Get symbol index in original order
            original_idx = self.original_symbols.index(symbol)
            current_price = current_prices[original_idx]
            
            # Handle different order types
            if order_type == OrderType.HOLD:
                continue
            
            elif order_type == OrderType.CLOSE_POSITION:
                # Close entire position
                position = self.positions[symbol]
                if position['qty'] != 0:
                    close_qty = -position['qty']
                    self._execute_market_order(symbol, close_qty, current_price)
            
            elif order_type in [OrderType.MARKET_BUY, OrderType.MARKET_SELL]:
                # Market order - execute immediately
                self._execute_market_order(symbol, qty_delta, current_price)
            
            elif order_type in [OrderType.LIMIT_BUY, OrderType.LIMIT_SELL]:
                # Limit order - set limit price with offset
                limit_price = current_price * (1 + price_offset)
                self._create_order(symbol, order_type, qty_delta, limit_price)
            
            elif order_type == OrderType.STOP_LOSS:
                # Stop-loss order
                position = self.positions[symbol]
                if position['qty'] != 0:
                    # Set stop price below current for longs, above for shorts
                    if position['side'] == PositionSide.LONG:
                        stop_price = current_price * (1 - abs(price_offset))
                    else:
                        stop_price = current_price * (1 + abs(price_offset))
                    
                    close_qty = -position['qty']
                    self._create_order(symbol, OrderType.STOP_LOSS, close_qty, stop_price)
            
            elif order_type == OrderType.TAKE_PROFIT:
                # Take-profit order
                position = self.positions[symbol]
                if position['qty'] != 0:
                    # Set target price above current for longs, below for shorts
                    if position['side'] == PositionSide.LONG:
                        target_price = current_price * (1 + abs(price_offset))
                    else:
                        target_price = current_price * (1 - abs(price_offset))
                    
                    close_qty = -position['qty']
                    self._create_order(symbol, OrderType.TAKE_PROFIT, close_qty, target_price)
            
            # Execute on live broker if in live mode
            if self.mode == 'live' and order_type in [OrderType.MARKET_BUY, OrderType.MARKET_SELL]:
                self._execute_live_order(symbol, qty_delta)
        
        # Update all positions' market values and unrealized PnL
        self._calculate_account_metrics()
        
        # Calculate reward
        reward = self._calculate_reward()
        
        # Check termination conditions
        terminated = self.current_step >= self.num_timesteps - 1
        truncated = self._check_truncation()
        
        # Record trades
        self.trade_history.extend(self.trades_this_step)
        
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def _calculate_reward(self) -> float:
        """
        Calculate reward based on multiple factors:
        - Equity change (profit/loss)
        - Risk-adjusted returns
        - Drawdown penalty
        """

        # Initialize tracking variables on first call
        if not hasattr(self, 'prev_equity'):
            self.prev_equity = self.initial_balance
            self.daily_returns = []
            self.win_count = 0
            self.loss_count = 0
            self.consecutive_losses = 0
            self.max_consecutive_losses = 0
            self.equity_history = [self.initial_balance]

        """
        Humanoid - Reward model, designed for consistent income generation.
        Optimizes for: reliable profits, capital preservation, professional risk management.
        
        
        # ============= PRIMARY REWARD: STEP RETURN =============
        step_return = (self.equity - self.prev_equity) / self.prev_equity
        base_reward = step_return * 100  # Scale to percentage
        
        
        # ============= CAPITAL PRESERVATION PENALTIES =============
        
        # 1. SEVERE penalty for large drawdowns (professional traders protect capital)
        current_drawdown = (self.peak_equity - self.equity) / self.peak_equity
        if current_drawdown > 0.05:  # More than 5% drawdown
            drawdown_penalty = -current_drawdown * 10  # Heavy penalty
        else:
            drawdown_penalty = -current_drawdown * 2
        
        # 2. Account protection - exponential penalty as we approach margin call
        equity_ratio = self.equity / self.initial_balance
        if equity_ratio < 0.9:  # Down more than 10%
            account_penalty = -(1 - equity_ratio) ** 2 * 5
        else:
            account_penalty = 0
        
        # 3. Consecutive loss penalty (professional traders cut losing streaks)
        if step_return < -0.001:  # Losing step
            self.consecutive_losses += 1
            self.max_consecutive_losses = max(self.max_consecutive_losses, self.consecutive_losses)
            if self.consecutive_losses >= 3:
                streak_penalty = -0.5 * self.consecutive_losses
            else:
                streak_penalty = 0
        else:
            self.consecutive_losses = 0
            streak_penalty = 0
        
        
        # ============= CONSISTENT PROFIT BONUSES =============
        
        # 4. Bonus for consistent small wins (bread and butter of day trading)
        if 0.001 < step_return < 0.01:  # 0.1% to 1% gain
            consistency_bonus = 0.5
        elif step_return >= 0.01:  # Large win
            consistency_bonus = 0.3  # Slightly less bonus - we want consistency over home runs
        else:
            consistency_bonus = 0
        
        # 5. Win rate tracking and bonus
        if step_return > 0.001:
            self.win_count += 1
        elif step_return < -0.001:
            self.loss_count += 1
        
        total_trades = self.win_count + self.loss_count
        if total_trades >= 20:
            win_rate = self.win_count / total_trades
            if win_rate > 0.55:  # Above 55% win rate
                win_rate_bonus = (win_rate - 0.5) * 2
            else:
                win_rate_bonus = 0
        else:
            win_rate_bonus = 0
        
        
        # ============= RISK MANAGEMENT REWARDS =============
        
        # 6. Position sizing discipline
        total_position_value = sum(abs(p['market_value']) for p in self.positions.values())
        position_utilization = total_position_value / self.equity if self.equity > 0 else 0
        
        if 0.5 <= position_utilization <= 0.85:  # Optimal range: invested but not overleveraged
            position_bonus = 0.2
        elif position_utilization > 0.95:  # Too aggressive
            position_bonus = -0.5
        elif position_utilization < 0.2:  # Too passive (not making money)
            position_bonus = -0.3
        else:
            position_bonus = 0
        
        # 7. Diversification bonus (don't put all eggs in one basket)
        active_positions = sum(1 for p in self.positions.values() if abs(p['qty']) > 0)
        if active_positions >= 3:  # Diversified
            diversification_bonus = 0.1
        elif active_positions == 1:  # All-in on one position - risky
            diversification_bonus = -0.2
        else:
            diversification_bonus = 0
        
        # 8. Stop-loss discipline (professional traders use stops)
        positions_with_stops = sum(1 for order in self.pending_orders 
                                if order.order_type == OrderType.STOP_LOSS)
        active_positions = sum(1 for p in self.positions.values() if abs(p['qty']) > 0)
        
        if active_positions > 0:
            stop_coverage = positions_with_stops / active_positions
            if stop_coverage >= 0.8:  # Most positions have stops
                stop_discipline_bonus = 0.2
            elif stop_coverage < 0.3:  # Not using stops
                stop_discipline_bonus = -0.3
            else:
                stop_discipline_bonus = 0
        else:
            stop_discipline_bonus = 0
        
        
        # ============= TRADING EFFICIENCY =============
        
        # 9. Transaction cost penalty (overtrading kills profits)
        step_fees = sum(trade['fee'] for trade in self.trades_this_step)
        fee_penalty = -(step_fees / self.equity) * 100 if self.equity > 0 else 0
        
        # 10. Overtrading penalty
        num_trades = len(self.trades_this_step)
        if num_trades > 10:  # Too many trades in one step
            overtrading_penalty = -(num_trades - 10) * 0.1
        elif num_trades == 0 and active_positions == 0:  # Doing nothing when should be trading
            overtrading_penalty = -0.1
        else:
            overtrading_penalty = 0
        
        
        # ============= PROFESSIONAL TRADER BEHAVIORS =============
        
        # 11. Profit-taking discipline
        closed_positions_today = sum(1 for trade in self.trades_this_step 
                                    if trade.get('new_position_qty', 0) == 0)
        if closed_positions_today > 0:
            # Check if we closed winners
            profitable_closes = sum(1 for symbol, pos in self.positions.items() 
                                if pos['qty'] == 0 and symbol in [t['symbol'] for t in self.trades_this_step])
            if profitable_closes > 0:
                profit_taking_bonus = 0.3
            else:
                profit_taking_bonus = 0
        else:
            profit_taking_bonus = 0
        
        # 12. Holding winners, cutting losers
        for position in self.positions.values():
            if position['qty'] != 0:
                unrealized_pnl_pct = position['unrealized_pnl'] / (abs(position['qty']) * position['avg_entry'])
                
                # Reward holding winners
                if unrealized_pnl_pct > 0.02:  # Position up >2%
                    base_reward += 0.1
                
                # Penalize holding big losers
                elif unrealized_pnl_pct < -0.03:  # Position down >3%
                    base_reward -= 0.3
        
        
        # ============= COMBINE ALL COMPONENTS =============
        
        total_reward = (
            base_reward +                 # Core profit/loss
            drawdown_penalty +            # Protect capital
            account_penalty +             # Don't blow up account
            streak_penalty +              # Avoid losing streaks
            consistency_bonus +           # Reward steady profits
            win_rate_bonus +              # High win rate
            position_bonus +              # Smart position sizing
            diversification_bonus +       # Spread risk
            stop_discipline_bonus +       # Use stop-losses
            fee_penalty +                 # Minimize costs
            overtrading_penalty +         # Trade efficiently
            profit_taking_bonus           # Lock in profits
        )
        
        # Update state
        self.prev_equity = self.equity
        self.daily_returns.append(step_return)
        
        return total_reward
        """
        """
        Minimal constraints. Let the agent find superhuman strategies.
        Only enforce: (1) Don't die, (2) Make money, (3) Be efficient
        """
    
        # ============= CORE OBJECTIVE: RISK-ADJUSTED RETURNS =============
        
        # Step-wise return
        step_return = (self.equity - self.prev_equity) / self.prev_equity
        
        # Running Sharpe-like calculation (what investors actually care about)
        self.equity_history.append(self.equity)
        
        if len(self.equity_history) >= 30:  # Need history for meaningful calculation
            equity_array = np.array(self.equity_history[-30:])  # Get last 30 values
            returns = np.diff(equity_array) / equity_array[:-1]
            mean_return = np.mean(returns)
            std_return = np.std(returns) + 1e-8
            sharpe = mean_return / std_return
            
            # Scale Sharpe to reasonable reward range
            sharpe_reward = sharpe * 0.1
        else:
            sharpe_reward = 0
        
        # Base reward: just the return
        base_reward = step_return * 100  # Scale to percentage
        
        
        # ============= SURVIVAL CONSTRAINTS (Hard limits only) =============
        
        # 1. Catastrophic loss prevention (account wipeout)
        if self.equity < self.initial_balance * 0.5:  # Down 50%
            survival_penalty = -10  # Massive penalty
        elif self.equity < self.initial_balance * 0.7:  # Down 30%
            survival_penalty = -5
        else:
            survival_penalty = 0
        
        # 2. Margin call prevention (if using margin)
        if self.use_margin:
            # Maintenance margin is typically 25%
            if self.equity < self.margin_used * 0.3:  # Close to margin call
                margin_penalty = -5
            else:
                margin_penalty = 0
        else:
            margin_penalty = 0
        
        
        # ============= EFFICIENCY INCENTIVES =============
        
        # 3. Transaction cost awareness (not penalty for trading, just cost awareness)
        step_fees = sum(trade['fee'] for trade in self.trades_this_step)
        # Simply subtract costs from reward - let agent decide if trade is worth it
        cost_impact = -(step_fees / self.equity) * 100 if self.equity > 0 else 0
        
        # 4. Capital efficiency bonus (reward for using capital productively)
        total_position_value = sum(abs(p['market_value']) for p in self.positions.values())
        capital_utilization = min(total_position_value / self.equity, 2.0) if self.equity > 0 else 0
        
        # Reward for being invested (but not overleveraged)
        if capital_utilization > 0.3:  # At least 30% deployed
            efficiency_bonus = min(capital_utilization * 0.1, 0.3)
        else:
            efficiency_bonus = 0 # -0.2  # Penalty for sitting on cash (opportunity cost)
        
        
        # ============= INFORMATION RATIO (Reward consistency) =============
        
        # Track drawdown from peak, but DON'T constrain strategy
        current_drawdown = (self.peak_equity - self.equity) / self.peak_equity
        
        # Gentle incentive for consistency, not hard constraint
        # This naturally emerges if agent is good, but we nudge it
        if len(self.equity_history) >= 20:
            # Calculate rolling max drawdown
            window = self.equity_history[-20:]
            rolling_peak = np.maximum.accumulate(window)
            rolling_drawdowns = (rolling_peak - window) / rolling_peak
            avg_drawdown = np.mean(rolling_drawdowns)
            
            # Reward low drawdown, but don't over-penalize exploration
            consistency_reward = -avg_drawdown * 2  # Mild penalty
        else:
            consistency_reward = 0
        
        # Secondary: Reward quarterly profit realization
        # (Enough to prove it works, not so much to hamper growth)
        if self.current_step % (63 * 390) == 0:  # Quarterly (~63 trading days)
            quarterly_realized = sum(
                trade.get('pnl', 0) for trade in self.trade_history[-63*390:]
            )
            
            # Target: 5% realized gains per quarter
            target = self.initial_balance * 0.05
            
            if quarterly_realized >= target:
                profit_taking_bonus = 5
            elif quarterly_realized > 0:
                profit_taking_bonus = (quarterly_realized / target) * 2
            else:
                profit_taking_bonus = -2
        else:
            profit_taking_bonus = 0
        
        # ============= COMBINE =============
        
        total_reward = (
            # base_reward +           # Make money (primary)
            # profit_taking_bonus +   # Reward quarterly profit realization
            sharpe_reward +         # Risk-adjusted returns (what matters)
            survival_penalty +      # Don't die (hard constraint)
            # margin_penalty +     # Don't get margin called (hard constraint)
            # cost_impact +           # Be cost-aware (information)
            # efficiency_bonus +      # Use capital productively
            consistency_reward      # Mild consistency nudge
        )
        
        self.prev_equity = self.equity
        return total_reward


    def _check_truncation(self) -> bool:
        """Check if episode should be truncated early"""
        # Truncate if equity drops too low
        if self.equity < self.initial_balance * 0.3:
            return True
        
        # Truncate if margin call would occur
        if self.use_margin and self.prev_equity < self.margin_used:
            return True
        
        return False

    def _calculate_professional_metrics(self):
        """Calculate metrics that professional traders care about"""
        if not hasattr(self, 'metrics'):
            self.metrics = {
                'daily_pnl': [],
                'win_rate': 0,
                'profit_factor': 0,
                'sharpe_ratio': 0,
                'max_consecutive_wins': 0,
                'max_consecutive_losses': 0,
                'avg_win': 0,
                'avg_loss': 0,
                'largest_win': 0,
                'largest_loss': 0
            }
        
        # Track wins/losses
        if self.trades_this_step:
            for trade in self.trades_this_step:
                # Calculate trade PnL
                # Update metrics
                pass
        
        return self.metrics

    def get_professional_report(self):
        """Generate a trader-style performance report"""
        metrics = self._calculate_professional_metrics()
        
        report = f"""
        ============ TRADING PERFORMANCE REPORT ============
        Account Value: ${self.equity:,.2f} ({(self.equity/self.initial_balance - 1)*100:+.2f}%)
        
        PROFITABILITY:
        - Realized P&L: ${self.realized_pnl:,.2f}
        - Unrealized P&L: ${self.unrealized_pnl:,.2f}
        - Win Rate: {metrics['win_rate']*100:.1f}%
        - Profit Factor: {metrics['profit_factor']:.2f}
        
        RISK METRICS:
        - Max Drawdown: {self.max_drawdown*100:.2f}%
        - Sharpe Ratio: {metrics['sharpe_ratio']:.2f}
        - Largest Loss: ${metrics['largest_loss']:,.2f}
        
        TRADING BEHAVIOR:
        - Total Trades: {len(self.trade_history)}
        - Avg Win: ${metrics['avg_win']:,.2f}
        - Avg Loss: ${metrics['avg_loss']:,.2f}
        - Max Consecutive Losses: {metrics['max_consecutive_losses']}
        ===================================================
        """
        return report

    def render(self, mode='human'):
        """Render the current state"""
        print(f"\n{'='*60}")
        print(f"Step: {self.current_step}")
        print(f"Equity: ${self.equity:,.2f} ({(self.equity/self.initial_balance - 1)*100:+.2f}%)")
        print(f"Cash: ${self.cash:,.2f}")
        print(f"Buying Power: ${self.buying_power:,.2f}")
        print(f"Realized PnL: ${self.realized_pnl:,.2f}")
        print(f"Unrealized PnL: ${self.unrealized_pnl:,.2f}")
        print(f"Max Drawdown: {self.max_drawdown*100:.2f}%")
        
        # Show positions
        active_positions = {s: p for s, p in self.positions.items() if p['qty'] != 0}
        if active_positions:
            print(f"\nActive Positions: {len(active_positions)}")
            for symbol, pos in active_positions.items():
                side_str = "LONG" if pos['side'] == PositionSide.LONG else "SHORT"
                print(f"  {symbol}: {side_str} {abs(pos['qty']):.2f} @ ${pos['avg_entry']:.2f} "
                      f"(PnL: ${pos['unrealized_pnl']:,.2f})")
        
        # Show pending orders
        if self.pending_orders:
            print(f"\nPending Orders: {len(self.pending_orders)}")
            for order in self.pending_orders:
                print(f"  {order.order_type.name}: {abs(order.quantity):.2f} {order.symbol} @ ${order.price:.2f}")
        
        if self.trades_this_step:
            print(f"\nTrades this step: {len(self.trades_this_step)}")
            for trade in self.trades_this_step:
                print(f"  {trade['side'].upper()} {trade['quantity']:.2f} {trade['symbol']} @ ${trade['price']:.2f}")
        
        print(f"{'='*60}\n")

    def get_all_trades(self):
        """Return complete trade history"""
        return self.trade_history.copy()