# trading_environment.py
"""
The core reinforcement learning environment.
Major upgrade: Includes optional shuffling of assets in the observation space
to prevent the agent from learning positional dependencies.
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from symbol_manager import get_symbol_manager
import random
import config
from config import PerformanceConfig

class MultiAssetTradingEnv(gym.Env):
    """
    A multi-asset trading environment for Reinforcement Learning.
    - Handles a "video" of market data (timesteps, assets, seq_len, features).
    - Optionally shuffles asset order at each step for robust training.
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, market_frames, price_history, symbols, 
                 initial_balance, transaction_fee_percent, shuffle_assets=True):
        super().__init__()
        # --- Core Data ---
        self.market_frames = market_frames
        self.price_history = price_history
        self.original_symbols = tuple(symbols) # Use tuple to ensure immutability
        self.num_timesteps, self.num_assets, self.seq_len, self.num_features = self.market_frames.shape
        
        # --- Environment Config ---
        self.initial_balance = initial_balance
        self.transaction_fee = transaction_fee_percent
        self.shuffle_assets = shuffle_assets

        # --- State Tracking ---
        self.current_step = 0
        self.balance = 0
        self.total_port_area_below = 0
        self.shares_held = np.zeros(self.num_assets)
        self.last_portfolio_value = 0
        self.last_port_gradient = 0
        self.last_balance = 0
        self.trade_history = []
        self.trades_this_step = []
        
        # *** ADDED: New variables for performance tracking ***
        self.dynamic_baseline = self.initial_balance
        self.secured_profits = 0.0
        self.tax_rate = PerformanceConfig.TAX_RATE
        self.reset_threshold = PerformanceConfig.BASELINE_RESET_THRESHOLD
        
        # For shuffled environments, we need to track the current order
        self.current_asset_order = np.arange(self.num_assets)
        self.current_symbols_in_order = self.original_symbols

        # The action space is a continuous vector where each element corresponds to an asset.
        # The value is between -1 (sell) and 1 (buy). This is compatible with SB3 agents.
        self.action_space = spaces.Box(
            low=-1, high=1, shape=(self.num_assets,), dtype=np.float32
        )

        # These mappings are still needed by the step function to process the action array
        symbol_manager = get_symbol_manager()
        self.symbol_ids = [symbol_manager.get_symbol_id(s) for s in self.original_symbols]
        self.symbol_to_original_index = {
            sid: i for i, sid in enumerate(self.symbol_ids)
        }

        # Observation: A dictionary containing market data and portfolio state
        # Portfolio state is: [norm_cash, norm_holdings..., norm_dynamic_baseline]
        self.observation_space = spaces.Dict({
            "market": spaces.Box(low=-np.inf, high=np.inf, 
                                 shape=(self.num_assets, self.seq_len, self.num_features), 
                                 dtype=np.float32),
            "portfolio": spaces.Box(low=-np.inf, high=np.inf, shape=(self.num_assets + 2,), dtype=np.float32)
        })

    def _get_obs(self):
        """
        Constructs the observation dictionary for the current step.
        If shuffling is enabled, it randomizes the asset order.
        """
        if self.shuffle_assets:
            # Create a new random order for the assets
            self.current_asset_order = np.random.permutation(self.num_assets)
        else:
            # Keep the original order
            self.current_asset_order = np.arange(self.num_assets)

        # Shuffle market data and portfolio holdings according to the new order
        market_obs = self.market_frames[self.current_step][self.current_asset_order]
        shuffled_shares = self.shares_held[self.current_asset_order]
        
        # Update the symbols to reflect the current shuffled order
        self.current_symbols_in_order = [self.original_symbols[i] for i in self.current_asset_order]

        # Calculate portfolio value with safety checks
        portfolio_value = self._calculate_portfolio_value()
        
        # Prevent division by zero and ensure valid normalization
        if portfolio_value <= 0:
            portfolio_value = self.initial_balance
            norm_cash = 0.0
            norm_holdings = np.zeros(self.num_assets)
            # *** ADDED: Normalized baseline for observation ***
            norm_dynamic_baseline = 1.0
        else:
            norm_cash = max(0.0, self.balance / portfolio_value)
            
            # Get current prices in original order, then shuffle them
            current_prices_original = self.price_history.iloc[self.current_step].values
            current_prices_shuffled = current_prices_original[self.current_asset_order]
            
            holdings_value = shuffled_shares * current_prices_shuffled
            norm_holdings = holdings_value / portfolio_value
            # *** ADDED: Normalized baseline for observation ***
            norm_dynamic_baseline = self.dynamic_baseline / portfolio_value
        
        # Ensure no NaN or infinite values
        norm_cash = np.clip(norm_cash, 0.0, 1.0)
        norm_holdings = np.clip(norm_holdings, 0.0, 1.0)
        
        portfolio_obs = np.concatenate(([norm_cash], norm_holdings, [norm_dynamic_baseline]))
        
        # Final safety check
        market_obs = np.nan_to_num(market_obs.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        portfolio_obs = np.nan_to_num(portfolio_obs.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        
        return {"market": market_obs, "portfolio": portfolio_obs}

    def _get_info(self):
        """Returns auxiliary information about the current step."""
        current_prices = self.price_history.iloc[self.current_step].values
        holdings_value = self.shares_held * current_prices
        return {
            "step": self.current_step,
            "portfolio_value": self._calculate_portfolio_value(),
            "balance": self.balance,
            "area_below": self.total_port_area_below,
            "shares_held": dict(zip(self.original_symbols, self.shares_held)),
            "holdings_value": dict(zip(self.original_symbols, holdings_value)),
            "trades_this_step": self.trades_this_step.copy(),
            # *** ADDED: Info about the performance metrics ***
            "dynamic_baseline": self.dynamic_baseline,
            "secured_profits": self.secured_profits
        }

    # *** ADDED: New method to handle the core logic ***
    def _update_performance_metrics(self, current_portfolio_value):
        """
        Updates the dynamic baseline and secures profits based on performance.
        This is the high-water mark implementation.
        """
        # 1. Check for a new high-water mark to secure profits
        if current_portfolio_value > self.dynamic_baseline:
            profit = current_portfolio_value - self.dynamic_baseline
            tax_amount = profit * self.tax_rate
            
            # Only tax if there is enough cash balance to cover it
            actual_tax = min(tax_amount, self.balance)
            
            if actual_tax > 0:
                self.balance -= actual_tax
                self.secured_profits += actual_tax
                # print(f"Step {self.current_step}: Secured ${actual_tax:.2f} in profit.") # Optional: for debugging

            # The new high-water mark is the current portfolio value
            self.dynamic_baseline = current_portfolio_value

        # 2. Check for a grave loss to reset the baseline
        # Avoid division by zero if baseline is 0
        if self.dynamic_baseline > 0:
            drawdown = (self.dynamic_baseline - current_portfolio_value) / self.dynamic_baseline
            if drawdown > self.reset_threshold:
                # print(f"Step {self.current_step}: Baseline reset triggered. Drawdown: {drawdown:.2%}") # Optional: for debugging
                self.dynamic_baseline = self.initial_balance

    def _calculate_portfolio_value(self):
        """Calculates the total value of the portfolio."""
        # Prices must be in the original, unshuffled order for this calculation
        current_prices = self.price_history.iloc[self.current_step].values
        value_of_holdings = np.sum(self.shares_held * current_prices)
        return self.balance + value_of_holdings

    def _calculate_total_area_below(self, current_portfolio_value):
        
        area_rect = min(current_portfolio_value, self.last_portfolio_value)
        large = max(current_portfolio_value, self.last_portfolio_value)
        height_tri = large - area_rect
        self.total_port_area_below += (0.5 * height_tri + area_rect )

    def reset(self, seed=None):
        super().reset(seed=seed)
        self.balance = self.initial_balance
        self.last_balance = self.initial_balance
        self.last_port_gradient = -1
        self.total_port_area_below = self.initial_balance
        self.shares_held = np.zeros(self.num_assets)
        self.current_step = 0
        self.last_portfolio_value = self.initial_balance
        self.trade_history = []
        # *** ADDED: Reset new performance variables ***
        self.dynamic_baseline = self.initial_balance
        self.secured_profits = 0.0
        return self._get_obs(), self._get_info()

    def step(self, action):
        """
        Executes one time step.
        UPGRADE: The 'action' is now a dictionary mapping symbol_id to an action array.
        The unshuffling logic is no longer needed.
        """

        self.current_step += 1
        self.trades_this_step = []
        current_prices = self.price_history.iloc[self.current_step].values
        
        action_dict = {}
        # --- FIX: Reconstruct the action dictionary if a numpy array is received ---
        if isinstance(action, np.ndarray):
            symbol_manager = get_symbol_manager()
            # The order of actions in the flat array corresponds to self.current_symbols_in_order
            current_symbol_ids = symbol_manager.get_symbol_ids(self.current_symbols_in_order)
            flat_action = action.flatten()

            if len(flat_action) != self.num_assets:
                raise ValueError(f"Received action of length {len(flat_action)} but expected {self.num_assets}")

            # Recreate the dictionary the function expects
            action_dict = {
                str(sid): np.array([act_val])
                for sid, act_val in zip(current_symbol_ids, flat_action)
            }
        elif isinstance(action, dict):
            # If the action is already a dictionary, use it directly.
            action_dict = action
        else:
            raise TypeError(f"Unsupported action type: {type(action)}")

        # --- UPGRADE: Execute Trades based on the action dictionary ---

        for symbol_id_str, act_array in action_dict.items():
            act = act_array[0] # The action is a 1-element array
            
            # 1. Process Sells First
            if act <= -0.05: # Sell
                symbol_id = int(symbol_id_str)
                original_idx = self.symbol_to_original_index[symbol_id]
                
                proportion_to_sell = -act 

                shares_to_sell = self.shares_held[original_idx] * proportion_to_sell
                
                if shares_to_sell * current_prices[original_idx] >= 5: # Minimum of $5
                    self.balance += shares_to_sell * current_prices[original_idx] * (1 - self.transaction_fee)
                    self.shares_held[original_idx] -= shares_to_sell
                    trade = {
                        'step': self.current_step,
                        'symbol': self.original_symbols[original_idx],
                        'type': 'sell',
                        'amount': shares_to_sell,
                        'price': current_prices[original_idx]
                    }
                    self.trades_this_step.append(trade)

            elif act >= 0.05: # Buy
                # Calculate total buy strength from the actions
                total_buy_strength = sum(
                    act[0] for act in action_dict.values() if act[0] >= 0.05
                )
                
                if total_buy_strength > 0 and self.balance > 0: # Min balance to trade
                    cash_for_buying = self.balance

                    symbol_id = int(symbol_id_str)
                    original_idx = self.symbol_to_original_index[symbol_id]
                    
                    buy_proportion = act / total_buy_strength
                    cash_to_invest = cash_for_buying * buy_proportion
                    
                    if cash_to_invest >= 5:  # Minimum of $5
                        shares_to_buy = (cash_to_invest / (1 + self.transaction_fee)) / current_prices[original_idx]
                        self.balance -= cash_to_invest
                        self.shares_held[original_idx] += shares_to_buy
                        trade = {
                            'step': self.current_step,
                            'symbol': self.original_symbols[original_idx],
                            'type': 'buy',
                            'amount': shares_to_buy,
                            'price': current_prices[original_idx]
                        }
                        self.trades_this_step.append(trade)
            

        self.trade_history.extend(self.trades_this_step)

        # --- Calculate Reward ---
        current_portfolio_value = self._calculate_portfolio_value()
        self._calculate_total_area_below(current_portfolio_value)
        self._update_performance_metrics(current_portfolio_value)

        reward = self._reward_model(current_portfolio_value)
        truncated = self.truncate(current_portfolio_value)

        self.last_port_gradient = (current_portfolio_value - self.last_portfolio_value)
        self.last_portfolio_value = current_portfolio_value
        self.last_balance = self.balance

        terminated = self.current_step >= self.num_timesteps - 1
        
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def _reward_model(self, current_portfolio_value):
        # RM 17
        return_reward = 0
        return_reward += (current_portfolio_value - self.last_portfolio_value) + self.last_port_gradient 
            
        #  A simple reward: profit/loss relative to the current dynamic baseline
        if self.dynamic_baseline > 0:
            return_reward += (current_portfolio_value - self.dynamic_baseline)  

        # # drawdown 
        max_drawdown = (current_portfolio_value - self.initial_balance) / (self.initial_balance )
        return_reward += self.initial_balance * (max_drawdown)

        return_reward /= self.initial_balance

        return return_reward
    
    def truncate(self, current_portfolio_value)-> bool :
        return current_portfolio_value < self.initial_balance * 0.5
    
    def get_all_trades(self):
        """Return complete trade history"""
        return self.trade_history.copy()

    def render(self, mode='human'):
        current_value = self._calculate_portfolio_value()
        return_pct = (current_value - self.initial_balance) / self.initial_balance * 100
        
        print(f"Step: {self.current_step}")
        print(f"Portfolio Value: ${current_value:.2f} ({return_pct:+.2f}%)")
        print(f"Cash: ${self.balance:.2f}")
        print(f"Holdings: {dict(zip(self.symbols, self.shares_held))}")
        if self.trades_this_step:
            print(f"Trades this step: {len(self.trades_this_step)}")
        print("-" * 50)