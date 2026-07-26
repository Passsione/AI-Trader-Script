# visualizer.py
"""
UPDATED: Compatible with RealisticTradingEnv and two-tier caching
Evaluates a trained RL agent and launches an interactive web dashboard with Flask.
"""
import json
import os
import threading
import webbrowser
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import torch
from flask import Flask, jsonify, render_template
from stable_baselines3.common.monitor import Monitor

import config
from data_manager import EnhancedDataManager as DataManager  # Updated import
from data_processing import EnhancedRLDataProcessor as RLDataProcessor, add_technical_indicators  # Updated import
from realistic_trading_environment import RealisticTradingEnv  # NEW: Use realistic env
from rl_index import AGENT_MAP
from symbol_manager import get_symbol_manager

# --- Global variable to store backtest data ---
backtest_data = {}

# --- Flask App Initialization ---
app = Flask(__name__, template_folder='templates')


def make_json_serializable(obj):
    """Recursively converts numpy/pandas types to native Python types for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                        np.int16, np.int32, np.int64, np.uint8,
                        np.uint16, np.uint32, np.uint64)):
        return int(obj)
    if isinstance(obj, (np.float16, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.str_, str)):
        return str(obj)
    if isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [make_json_serializable(i) for i in obj]
    if pd.isna(obj) or (isinstance(obj, float) and np.isnan(obj)):
        return None
    return obj


def load_trained_model():
    """
    Load the trained model and return model info
    
    Returns:
        tuple: (model, model_name, processed_symbols)
    """
    print("--- Loading Trained Model ---")
    
    # Find the most recent model
    models_dir = config.MODELS_DIR
    
    if not os.path.exists(models_dir):
        raise FileNotFoundError(f"Models directory not found: {models_dir}")
    
    # Look for model directories
    model_dirs = [d for d in os.listdir(models_dir) 
                  if os.path.isdir(os.path.join(models_dir, d))]
    
    if not model_dirs:
        raise FileNotFoundError(f"No models found in {models_dir}")
    
    # Try to find a model matching current config
    agent_type = config.TrainingConfig.AGENT_TYPE
    policy_type = config.TrainingConfig.POLICY_TYPE
    
    # Look for matching models
    matching_models = [d for d in model_dirs 
                       if d.startswith(f"{agent_type}_{policy_type}")]
    
    if not matching_models:
        print(f"⚠️  No models found matching {agent_type}_{policy_type}")
        print(f"   Available models: {model_dirs}")
        model_name = model_dirs[0]  # Use first available
        print(f"   Using: {model_name}")
    else:
        model_name = matching_models[0]  # Use first matching
        print(f"✅ Found matching model: {model_name}")
    
    model_path = os.path.join(models_dir, model_name, f"{model_name}.zip")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Extract symbol count from model name (format: agent_policy_30syms_15seq)
    import re
    symbol_match = re.search(r'(\d+)syms', model_name)
    expected_symbols = int(symbol_match.group(1)) if symbol_match else None
    
    print(f"   Model path: {model_path}")
    if expected_symbols:
        print(f"   Expected symbols: {expected_symbols}")
    
    # Load model
    AgentClass = AGENT_MAP.get(agent_type)
    if not AgentClass:
        raise ValueError(f"Unknown agent type: {agent_type}")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"   Loading on device: {device}")
    
    model = AgentClass.load(model_path, device=device)
    
    if hasattr(model.policy, 'eval'):
        model.policy.eval()
    
    print(f"✅ Model loaded successfully")
    
    return model, model_name, expected_symbols


def prepare_evaluation_data(expected_symbols=None):
    """
    Prepare data for evaluation, ensuring symbol count matches model
    
    Args:
        expected_symbols: Number of symbols the model expects (from model name)
    
    Returns:
        tuple: (market_frames, price_history, processed_symbols)
    """
    print("\n--- Preparing Evaluation Data ---")
    
    data_manager = DataManager()
    symbol_manager = get_symbol_manager()
    
    # Get symbols
    if config.DataConfig.SYMBOL_MODE == 'dynamic':
        # Get symbols from symbol manager
        all_symbols = list(symbol_manager.get_all_symbols())
        
        if expected_symbols and len(all_symbols) >= expected_symbols:
            # Use exact number expected by model
            symbols = all_symbols[config.DataConfig.SYMBOL_OFFSET : config.DataConfig.SYMBOL_OFFSET + expected_symbols]
            print(f"Using {expected_symbols} symbols to match model")
        else:
            symbols = all_symbols[config.DataConfig.SYMBOL_OFFSET : config.DataConfig.SYMBOL_OFFSET + config.DataConfig.SYMBOL_COUNT]
            print(f"Using {len(symbols)} symbols from symbol manager")
    else:
        symbols = config.DataConfig.SYMBOLS_TO_TRADE
        print(f"Using {len(symbols)} configured symbols")
    
    print(f"Initial symbols: {symbols}")
    
    # Fetch evaluation data
    print(f"Fetching data from {config.DataConfig.TEST_START_DATE} to {config.DataConfig.TEST_END_DATE}")
    
    raw_eval_df = data_manager.get_market_data(
        symbols,
        config.DataConfig.TIMEFRAME,
        config.DataConfig.TEST_START_DATE,
        config.DataConfig.TEST_END_DATE
    )
    
    if raw_eval_df.empty:
        raise ValueError("Failed to fetch evaluation data")
    
    print(f"Fetched data for {raw_eval_df['symbol'].nunique()} symbols")
    
    # Add technical indicators
    print("Adding technical indicators...")
    processed_eval_df = add_technical_indicators(raw_eval_df)
    
    # Process for RL
    print("Processing data for RL environment...")
    rl_processor = RLDataProcessor(
        features_to_use=config.DataConfig.FEATURES,
        sequence_length=config.TrainingConfig.SEQUENCE_LENGTH
    )
    
    market_frames, price_history, processed_symbols = rl_processor.process(processed_eval_df)
    
    print(f"✅ Data processed:")
    print(f"   Market frames shape: {market_frames.shape}")
    print(f"   Price history shape: {price_history.shape}")
    print(f"   Processed symbols: {len(processed_symbols)}")
    
    # Check if symbol count matches expected
    if expected_symbols and len(processed_symbols) != expected_symbols:
        print(f"\n⚠️  WARNING: Symbol count mismatch!")
        print(f"   Model expects: {expected_symbols}")
        print(f"   Data has: {len(processed_symbols)}")
        print(f"   This may cause errors during evaluation")
    
    return market_frames, price_history, processed_symbols


def run_evaluation(max_steps=None, fast_mode=True):
    """
    Main function to run the backtest and populate the global `backtest_data`.
    """
    global backtest_data
    
    try:
        print("="*60)
        print("STARTING AGENT EVALUATION")
        print("="*60)
        
        # Step 1: Load model
        model, model_name, expected_symbols = load_trained_model()
        
        # Step 2: Prepare data
        market_frames, price_history, processed_symbols = prepare_evaluation_data(expected_symbols)
        
        # Step 3: Create evaluation environment (using RealisticTradingEnv)
        print("\n--- Creating Evaluation Environment ---")
        print(f"Using RealisticTradingEnv with {len(processed_symbols)} symbols")
        
        eval_env = RealisticTradingEnv(
            market_frames=market_frames,
            price_history=price_history,
            symbols=processed_symbols,
            initial_balance=config.TrainingConfig.INITIAL_BALANCE,
            broker_type='alpaca_paper',
            use_margin=False,
            allow_shorting=False,
            transaction_fee_percent=config.TrainingConfig.TRANSACTION_FEE_PERCENT,
            mode='training'  # Use training mode for evaluation
        )
        
        # Wrap in Monitor for better tracking
        eval_env = Monitor(eval_env)
        
        print(f"✅ Environment created")
        print(f"   Observation space: {eval_env.observation_space}")
        print(f"   Action space: {eval_env.action_space}")
        
        # Step 4: Run backtest
        print("\n--- Running Backtest ---")
        
        obs, info = eval_env.reset()
        
        all_trades = []
        portfolio_values = [config.TrainingConfig.INITIAL_BALANCE]
        balance_values = [config.TrainingConfig.INITIAL_BALANCE]
        equity_values = [config.TrainingConfig.INITIAL_BALANCE]
        margin_used=[0]
        unrealized = [0]
        realized = [0]
        reward_values = []
        
        # For LSTM/recurrent policies
        lstm_states = None
        episode_starts = np.ones((1,), dtype=bool)
        
        total_steps = len(market_frames) - 1
        if max_steps:
            total_steps = min(total_steps, max_steps)
        
        print(f"Running backtest for {total_steps} steps...")
        
        for step in range(total_steps):
            # Get action from model
            with torch.no_grad():
                action, lstm_states = model.predict(
                    obs,
                    state=lstm_states,
                    episode_start=episode_starts,
                    deterministic=True
                )
            
            # Step environment
            obs, reward, terminated, truncated, info = eval_env.step(action)
            done = terminated or truncated
            episode_starts = np.array([done])
            
            # Record metrics
            equity_values.append(info.get('equity', info.get('portfolio_value', 0)))
            portfolio_values.append(info.get('portfolio_value', 0))
            unrealized.append(info.get('unrealized_pnl', 0))
            realized.append(info.get('realized_pnl', 0))
            margin_used.append(info.get('margin_used', 0))
            balance_values.append(info.get('cash', info.get('balance', 0)))
            reward_values.append(reward)
            
            # Record trades
            trades_this_step = info.get('trades_this_step', [])
            if trades_this_step:
                all_trades.extend(trades_this_step)
            
            # Progress update
            if (step + 1) % 10 == 0:
                print(f"  Step {step + 1}/{total_steps} - "
                      f"Equity: ${equity_values[-1]:,.2f} - "
                    #   f"Portfolio Values: ${portfolio_values[-1]:,.2f} - "
                      f"Trades: {len(all_trades)}")
            
            if done:
                print(f"Episode finished at step {step}")
                break
        
        final_info = info
        
        print("\n✅ Backtest complete!")
        print(f"   Total steps: {len(equity_values)}")
        print(f"   Total trades: {len(all_trades)}")
        print(f"   Final equity: ${equity_values[-1]:,.2f}")
        
        # Step 5: Process results for dashboard
        print("\n--- Processing Results for Dashboard ---")
        
        # Create proper time index
        dates = price_history.index[:len(equity_values)]
        
        # Convert to series
        equity_series = pd.Series(equity_values, index=dates)
        balance_series = pd.Series(balance_values, index=dates)
        
        # Calculate returns
        returns = equity_series.pct_change().dropna()
        
        # Performance metrics
        final_value = equity_series.iloc[-1]
        total_return_pct = ((final_value - config.TrainingConfig.INITIAL_BALANCE) / 
                           config.TrainingConfig.INITIAL_BALANCE * 100)
        
        sharpe_ratio = 0
        if returns.std() > 0:
            # Annualized Sharpe (assuming hourly data)
            sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252 * 24)
        
        # Max drawdown
        cummax = equity_series.cummax()
        drawdown = (cummax - equity_series) / cummax
        max_drawdown = drawdown.max()
        
        # Trades analysis
        trades_df = pd.DataFrame(all_trades) if all_trades else pd.DataFrame()
        
        # PnL by symbol
        pnl_by_symbol = {}
        if not trades_df.empty and 'symbol' in trades_df.columns:
            for symbol in processed_symbols:
                symbol_trades = trades_df[trades_df['symbol'] == symbol]
                
                buy_value = symbol_trades[symbol_trades['side'] == 'buy']['quantity'].sum() if 'side' in symbol_trades else 0
                sell_value = symbol_trades[symbol_trades['side'] == 'sell']['quantity'].sum() if 'side' in symbol_trades else 0
                
                # Simplified PnL calculation
                pnl_by_symbol[symbol] = float(sell_value - buy_value)
        else:
            pnl_by_symbol = {s: 0.0 for s in processed_symbols}
        
        # Price history for chart
        price_history_json = []
        for idx in dates:
            if idx not in price_history.index:
                continue
                
            price_entry = {"Date": idx.strftime('%Y-%m-%d %H:%M:%S')}
            
            for symbol in processed_symbols:
                if symbol in price_history.columns:
                    price = price_history.loc[idx, symbol]
                    price_entry[symbol] = {
                        "open": float(price) if not pd.isna(price) else None,
                        "high": float(price) if not pd.isna(price) else None,
                        "low": float(price) if not pd.isna(price) else None,
                        "close": float(price) if not pd.isna(price) else None
                    }
                else:
                    price_entry[symbol] = {
                        "open": None, "high": None, "low": None, "close": None
                    }
            
            price_history_json.append(price_entry)
        
        # Trades for timeline
        trades_json = []
        if not trades_df.empty:
            for _, trade in trades_df.iterrows():
                trade_step = int(trade.get('step', 0))
                if trade_step < len(dates):
                    trades_json.append({
                        "step": trade_step,
                        "symbol": str(trade.get('symbol', '')),
                        "type": str(trade.get('side', trade.get('type', ''))),
                        "amount": float(trade.get('quantity', trade.get('amount', 0))),
                        "price": float(trade.get('price', 0)),
                        "timestamp": dates[trade_step].strftime('%Y-%m-%d %H:%M:%S')
                    })
        
        # Correlation matrix
        price_df_for_corr = pd.DataFrame()
        for symbol in processed_symbols:
            if symbol in price_history.columns:
                price_df_for_corr[symbol] = price_history[symbol]
        
        if not price_df_for_corr.empty and len(price_df_for_corr) > 1:
            correlation_matrix = price_df_for_corr.pct_change().corr()
            correlation_data = {
                "symbols": correlation_matrix.columns.tolist(),
                "values": correlation_matrix.values.tolist()
            }
        else:
            correlation_data = {
                "symbols": processed_symbols,
                "values": [[1.0 if i == j else 0.0 for j in range(len(processed_symbols))] 
                          for i in range(len(processed_symbols))]
            }
        
        # Volatility
        volatility_data = {
            "dates": dates.strftime('%Y-%m-%d %H:%M:%S').tolist(),
            "values": {}
        }
        
        for symbol in processed_symbols:
            if symbol in price_history.columns:
                symbol_prices = price_history[symbol]
                symbol_returns = symbol_prices.pct_change()
                volatility = symbol_returns.rolling(window=20).std() * np.sqrt(252 * 24) * 100
                volatility_data["values"][symbol] = [float(v) if not pd.isna(v) else None 
                                                    for v in volatility.dropna().tolist()]
            else:
                volatility_data["values"][symbol] = []
        
        # Final allocation
        final_positions = final_info.get('positions', {})
        final_allocation = {'Cash': float(balance_values[-1])}
        
        for symbol, position in final_positions.items():
            if isinstance(position, dict) and position.get('qty', 0) != 0:
                final_allocation[symbol] = float(position.get('market_value', 0))
        
        # Assemble final data
        processed_data = {
            "model_name": model_name,
            "symbols": processed_symbols,
            "metrics": {
                "initial_balance": float(config.TrainingConfig.INITIAL_BALANCE),
                "final_value": float(final_value),
                "total_return_pct": float(total_return_pct),
                "sharpe_ratio": float(sharpe_ratio),
                "max_drawdown_pct": float(max_drawdown * 100),
                "total_trades": len(all_trades),
            },
            "portfolio_over_time": {
                "dates": dates.strftime('%Y-%m-%d %H:%M:%S').tolist(),
                "equity_value": [float(x) for x in equity_values],
                "unrealized": [float(x) for x in unrealized],
                "margin_used": [float(x) for x in margin_used],
                "realized": [float(x) for x in realized],
                "balance_value": [float(x) for x in balance_values],
                "portfolio_value":[float(x) for x in portfolio_values],
            },
            "price_history": price_history_json,
            "trades": trades_json,
            "rewards": {
                "values": [float(x) for x in reward_values],
                "cumulative": [float(x) for x in np.cumsum(reward_values).tolist()]
            },
            "pnl_by_symbol": pnl_by_symbol,
            "correlation_matrix": correlation_data,
            "volatility": volatility_data,
            "returns_distribution": [float(x) for x in returns.tolist()],
            "final_allocation": final_allocation
        }
        
        # Make JSON serializable
        backtest_data = make_json_serializable(processed_data)
        
        print("\n✅ Data processing complete!")
        print("   Dashboard ready")
        
    except Exception as e:
        print(f"\n❌ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        
        # Set error state
        backtest_data = {
            "error": str(e),
            "traceback": traceback.format_exc()
        }


# --- Flask Routes ---
@app.route('/')
def dashboard():
    """Renders the main dashboard page."""
    return render_template('dashboard.html', title='Agent Performance Dashboard')


@app.route('/api/data')
def get_data():
    """Provides the backtest data as a JSON response."""
    if not backtest_data:
        return jsonify({
            "error": "Backtest data not generated yet. Please wait for evaluation to complete."
        }), 503
    
    if "error" in backtest_data:
        return jsonify(backtest_data), 500
    
    return jsonify(backtest_data)


@app.route('/api/status')
def get_status():
    """Check if data is ready"""
    return jsonify({
        "ready": bool(backtest_data and "error" not in backtest_data),
        "has_error": "error" in backtest_data if backtest_data else False
    })


if __name__ == '__main__':
    # Ensure templates directory exists
    if not os.path.exists('templates'):
        os.makedirs('templates')
        print("Created 'templates' directory. Please place 'dashboard.html' inside it.")
    
    # Run evaluation in separate thread
    print("\n" + "="*60)
    print("STARTING DASHBOARD SERVER")
    print("="*60)
    
    eval_thread = threading.Thread(target=run_evaluation, kwargs={'max_steps': None})
    eval_thread.daemon = True  # Daemon thread will exit when main thread exits
    eval_thread.start()
    
    # Start Flask server
    port = 5001
    url = f"http://127.0.0.1:{port}"
    
    # Open browser after delay
    def open_browser():
        import time
        time.sleep(3)
        webbrowser.open(url)
    
    threading.Thread(target=open_browser, daemon=True).start()
    
    print(f"\n🚀 Dashboard URL: {url}")
    print(f"⏳ Waiting for evaluation to complete...")
    print(f"   This may take a few minutes depending on data size")
    print("="*60 + "\n")
    
    # Run Flask app
    app.run(host='127.0.0.1', port=port, debug=False, use_reloader=False)