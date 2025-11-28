# visualizer.py
"""
Evaluates a trained RL agent and launches an interactive web dashboard with Flask.
- Runs a backtest on unseen data.
- Serves the results via a JSON API.
- Renders an interactive dashboard using Flask, Plotly.js, and Tailwind CSS.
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

# Assuming the following files are in the same directory or accessible in the python path
import config
from data_manager import DataManager
from data_processing import RLDataProcessor, add_technical_indicators
from rl_index import AGENT_MAP
from symbol_manager import get_symbol_manager
from trading_environment import MultiAssetTradingEnv

# --- Global variable to store backtest data ---
backtest_data = {}

# --- Flask App Initialization ---
app = Flask(__name__, template_folder='templates')

# --- FIX: Helper function to make data JSON serializable ---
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
        return None # Convert pandas/numpy NaN to None
    return obj


def run_evaluation(max_steps=None, fast_mode=True):
    """
    Main function to run the backtest and populate the global `backtest_data`.
    """
    global backtest_data
    print("--- [1/3] Starting Agent Evaluation ---")

    # --- Load Data ---
    data_manager = DataManager()
    symbol_manager = get_symbol_manager()
    symbols = list(symbol_manager.get_all_symbols())[:config.DataConfig.SYMBOL_COUNT]

    print(f"Fetching evaluation data for {len(symbols)} symbols from {config.DataConfig.EVAL_START_DATE} to {config.DataConfig.EVAL_END_DATE}...")
    raw_eval_df = data_manager.get_market_data(
        symbols, config.DataConfig.TIMEFRAME, config.DataConfig.EVAL_START_DATE, config.DataConfig.EVAL_END_DATE
    )
    if raw_eval_df.empty:
        raise ValueError("Failed to fetch evaluation data. Check your data source and date ranges.")

    processed_eval_df = add_technical_indicators(raw_eval_df)
    
    market_frames, price_history, processed_symbols = RLDataProcessor(
        features_to_use=config.DataConfig.FEATURES,
        sequence_length=config.TrainingConfig.SEQUENCE_LENGTH
    ).process(processed_eval_df)
    
    print(f"Data processed. Market frames shape: {market_frames.shape}")

    # --- Load Agent ---
    agent_type = config.TrainingConfig.AGENT_TYPE
    policy_type = config.TrainingConfig.POLICY_TYPE
    model_name = f"{config.TrainingConfig.MODEL_ARCHITECTURE}_{len(processed_symbols)}syms_{config.TrainingConfig.SEQUENCE_LENGTH}seq"
    model_path = os.path.join(config.MODELS_DIR, model_name, f"{model_name}.zip")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found at {model_path}. Please run training first.")
        
    AgentClass = AGENT_MAP.get(agent_type)
    model = AgentClass.load(model_path, device='cuda' if torch.cuda.is_available() and fast_mode else 'cpu')
    if hasattr(model.policy, 'eval'):
        model.policy.eval()
    print(f"Agent loaded from {model_path}")

    # --- Setup Environment ---
    eval_env = MultiAssetTradingEnv(
        market_frames=market_frames,
        price_history=price_history,
        symbols=processed_symbols,
        initial_balance=config.TrainingConfig.INITIAL_BALANCE,
        transaction_fee_percent=config.TrainingConfig.TRANSACTION_FEE_PERCENT,
        shuffle_assets=config.TrainingConfig.SHUFFLE_ASSETS
    )

    # --- Run Backtest ---
    print("--- [2/3] Running Backtest ---")
    obs, info = eval_env.reset()
    all_trades = []
    portfolio_values = [config.TrainingConfig.INITIAL_BALANCE]
    balance_values = [config.TrainingConfig.INITIAL_BALANCE]
    reward_values = []
    
    lstm_states = None
    episode_starts = np.ones((1,), dtype=bool)
    total_steps = len(market_frames) - 1
    if max_steps:
        total_steps = min(total_steps, max_steps)

    for step in range(total_steps):
        with torch.no_grad():
            action, lstm_states = model.predict(obs, state=lstm_states, episode_start=episode_starts, deterministic=True)
        
        obs, reward, done, truncated, info = eval_env.step(action)
        episode_starts = np.array([done or truncated])
        
        portfolio_values.append(info['portfolio_value'])
        balance_values.append(info['balance'])
        reward_values.append(reward)
        if info.get('trades_this_step'):
            all_trades.extend(info['trades_this_step'])
        
        if (step + 1) % 100 == 0:
            print(f"  ...step {step + 1}/{total_steps}")

        if done or truncated:
            print(f"Backtest finished early at step {step}.")
            final_info = info
            break
    
    final_info = info # Capture the last info state
    
    print("Backtest complete.")

    # --- [3/3] Process and Store Data for API ---
    print("--- [3/3] Processing data for dashboard ---")
    trades_df = pd.DataFrame(all_trades)
    portfolio_series = pd.Series(portfolio_values, index=price_history.index[:len(portfolio_values)])
    returns = portfolio_series.pct_change().dropna()

    # Performance Metrics
    final_value = portfolio_series.iloc[-1]
    total_return_pct = (final_value - config.TrainingConfig.INITIAL_BALANCE) / config.TrainingConfig.INITIAL_BALANCE * 100
    sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252 * 24) if returns.std() > 0 else 0
    max_drawdown = ((portfolio_series.cummax() - portfolio_series) / portfolio_series.cummax()).max()
    
    # FIX: Prepare price history in the correct format for JavaScript
    price_history_json = []
    for idx, row in price_history.iterrows():
        price_entry = {"Date": idx.strftime('%Y-%m-%d %H:%M:%S')}
        for symbol in processed_symbols:
            # Assuming price_history has OHLC data for each symbol
            if symbol in row.index:
                price_entry[symbol] = {
                    "open": float(row[symbol]) if not pd.isna(row[symbol]) else None,
                    "high": float(row[symbol]) if not pd.isna(row[symbol]) else None,
                    "low": float(row[symbol]) if not pd.isna(row[symbol]) else None,
                    "close": float(row[symbol]) if not pd.isna(row[symbol]) else None
                }
            # If price_history has separate columns for OHLC
            elif f"{symbol}_close" in row.index:
                price_entry[symbol] = {
                    "open": float(row[f"{symbol}_open"]) if not pd.isna(row[f"{symbol}_open"]) else None,
                    "high": float(row[f"{symbol}_high"]) if not pd.isna(row[f"{symbol}_high"]) else None,
                    "low": float(row[f"{symbol}_low"]) if not pd.isna(row[f"{symbol}_low"]) else None,
                    "close": float(row[f"{symbol}_close"]) if not pd.isna(row[f"{symbol}_close"]) else None
                }
            else:
                # Fallback: use the symbol value as close price
                price_entry[symbol] = {
                    "open": float(row[symbol]) if symbol in row.index and not pd.isna(row[symbol]) else None,
                    "high": float(row[symbol]) if symbol in row.index and not pd.isna(row[symbol]) else None,
                    "low": float(row[symbol]) if symbol in row.index and not pd.isna(row[symbol]) else None,
                    "close": float(row[symbol]) if symbol in row.index and not pd.isna(row[symbol]) else None
                }
        price_history_json.append(price_entry)
    
    # FIX: Prepare trades data with proper indexing
    trades_json = []
    if not trades_df.empty:
        for _, trade in trades_df.iterrows():
            trades_json.append({
                "step": int(trade.get('step', 0)),
                "symbol": str(trade.get('symbol', '')),
                "type": str(trade.get('type', '')),  # 'buy' or 'sell'
                "amount": float(trade.get('amount', 0)),
                "price": float(trade.get('price', 0)),
                "timestamp": price_history.index[min(int(trade.get('step', 0)), len(price_history.index)-1)].strftime('%Y-%m-%d %H:%M:%S') if 'step' in trade else None
            })
    
    # FIX: Realized P&L Calculation
    pnl_by_symbol = {}
    if not trades_df.empty:
        for symbol in processed_symbols:
            symbol_trades = trades_df[trades_df['symbol'] == symbol]
            buy_cost = 0
            sell_revenue = 0
            
            for _, trade in symbol_trades.iterrows():
                if trade['type'] == 'buy':
                    buy_cost += trade['amount'] * trade['price']
                elif trade['type'] == 'sell':
                    sell_revenue += trade['amount'] * trade['price']
            
            pnl_by_symbol[symbol] = float(sell_revenue - buy_cost)

    # FIX: Correlation matrix calculation
    # Create a DataFrame with just the close prices for correlation
    price_df_for_corr = pd.DataFrame()
    for symbol in processed_symbols:
        if symbol in price_history.columns:
            price_df_for_corr[symbol] = price_history[symbol]
        elif f"{symbol}_close" in price_history.columns:
            price_df_for_corr[symbol] = price_history[f"{symbol}_close"]
    
    if not price_df_for_corr.empty:
        correlation_matrix = price_df_for_corr.pct_change().corr()
        correlation_data = {
            "symbols": correlation_matrix.columns.tolist(),
            "values": correlation_matrix.values.tolist()
        }
    else:
        correlation_data = {
            "symbols": processed_symbols,
            "values": [[1.0 if i == j else 0.0 for j in range(len(processed_symbols))] for i in range(len(processed_symbols))]
        }

    # FIX: Volatility calculation
    volatility_data = {
        "dates": price_history.index.strftime('%Y-%m-%d %H:%M:%S').tolist(),
        "values": {}
    }
    
    for symbol in processed_symbols:
        symbol_prices = None
        if symbol in price_history.columns:
            symbol_prices = price_history[symbol]
        elif f"{symbol}_close" in price_history.columns:
            symbol_prices = price_history[f"{symbol}_close"]
        
        if symbol_prices is not None:
            symbol_returns = symbol_prices.pct_change()
            volatility = symbol_returns.rolling(window=20).std() * np.sqrt(252 * 24) * 100
            volatility_data["values"][symbol] = volatility.dropna().tolist()
        else:
            volatility_data["values"][symbol] = []

    # Final Portfolio Allocation
    final_holdings_value = final_info.get('holdings_value', {})
    final_balance = final_info.get('balance', 0)
    final_allocation = {'Cash': float(final_balance)}
    for symbol, value in final_holdings_value.items():
        final_allocation[symbol] = float(value)

    # Assemble the final data dictionary
    processed_data = {
        "symbols": processed_symbols,
        "metrics": {
            "initial_balance": float(config.TrainingConfig.INITIAL_BALANCE),
            "final_value": float(final_value),
            "total_return_pct": float(total_return_pct),
            "sharpe_ratio": float(sharpe_ratio),
            "max_drawdown_pct": float(max_drawdown * 100),
            "total_trades": len(trades_df),
        },
        "portfolio_over_time": {
            "dates": portfolio_series.index.strftime('%Y-%m-%d %H:%M:%S').tolist(),
            "portfolio_value": [float(x) for x in portfolio_series.tolist()],
            "balance_value": [float(x) for x in balance_values],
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

    # --- FIX: Apply the conversion function before storing the data ---
    backtest_data = make_json_serializable(processed_data)
    
    print("--- Data processing complete. Ready for dashboard. ---")


# --- Flask Routes ---
@app.route('/')
def dashboard():
    """Renders the main dashboard page."""
    return render_template('dashboard.html', title='Agent Performance Dashboard')

@app.route('/api/data')
def get_data():
    """Provides the backtest data as a JSON response."""
    if not backtest_data:
        return jsonify({"error": "Backtest data not generated yet. Please wait."}), 503
    return jsonify(backtest_data)


if __name__ == '__main__':
    # Ensure the templates directory exists
    if not os.path.exists('templates'):
        os.makedirs('templates')
        print("Created 'templates' directory. Please place 'dashboard.html' inside it.")

    # Step 1: Run the evaluation in a separate thread to not block the main thread
    print("Starting evaluation process...")
    eval_thread = threading.Thread(target=run_evaluation)
    eval_thread.start()

    # Step 2: Start the Flask server
    port = 5001
    url = f"http://127.0.0.1:{port}"
    
    # Open the web browser automatically after a short delay
    threading.Timer(2.5, lambda: webbrowser.open(url)).start()
    
    print(f"\n==========================================================")
    print(f"🚀 Dashboard will be available at: {url}")
    print(f"Please wait for the evaluation to complete...")
    print(f"==========================================================")
    
    app.run(port=port, debug=False)