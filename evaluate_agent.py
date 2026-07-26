# evaluate_agent.py
"""
Evaluates a trained RL agent.
- Loads configuration from the central config file.
- Runs a backtest on unseen data.
- Generates a single, consolidated visualization dashboard showing:
  1. Portfolio value and asset prices.
  2. A market heatmap for the final day.
  3. A bar chart of total trades per symbol.
  4. A heatmap of the agent's observation "market frame".
"""
from datetime import datetime, timedelta
import json
import os
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import seaborn as sns
import torch
from matplotlib.patches import Rectangle
import threading
from matplotlib.lines import Line2D
import matplotlib.dates as mdates


import config
from data_manager import EnhancedDataManager as DataManager
from realistic_trading_environment import RealisticTradingEnv as MultiAssetTradingEnv
from data_processing import add_technical_indicators, EnhancedRLDataProcessor as RLDataProcessor
from symbol_manager import get_symbol_manager
from rl_index import AGENT_MAP, RecurrentPPO # Import agent map

# Helper function to convert numpy types to native Python types for JSON serialization
def convert_to_json_serializable(obj):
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
        return {k: convert_to_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [convert_to_json_serializable(i) for i in obj]
    return obj

import matplotlib.pyplot as plt

def generate_distinct_colors(n):
    """
    Generates n visually distinct colors using a matplotlib colormap.
    
    Args:
        n (int): The number of distinct colors to generate.
        
    Returns:
        list: A list of RGBA color tuples.
    """
    if n <= 20:
        # Corrected: Use plt.get_cmap() instead of cm.get_cmap()
        colormap = plt.get_cmap('tab20', n)
    else:
        # Corrected: Use plt.get_cmap() instead of cm.get_cmap()
        colormap = plt.get_cmap('viridis', n)
    
    return [colormap(i) for i in range(n)]


def run_evaluation(eval_days=None, max_steps=None, fast_mode=True):
    """
    Main function to run the backtest and generate visualizations.
    
    Args:
        eval_days: Number of days to evaluate (None = use config)
        max_steps: Maximum steps to run (None = run all)
        fast_mode: Enable optimizations for faster evaluation
    """
    print("--- Starting Agent Evaluation ---")

    # --- 1. Load Data for Evaluation Period ---
    data_manager = DataManager()
    
    symbols = config.DataConfig.SYMBOLS_TO_TRADE
    if 'dynamic' in config.DataConfig.SYMBOL_MODE :
        symbol_manager = get_symbol_manager()
        symbols = list(symbol_manager.get_all_symbols())[config.DataConfig.SYMBOL_OFFSET: config.DataConfig.SYMBOL_OFFSET + config.DataConfig.SYMBOL_COUNT]

    # Optimize evaluation period
    if eval_days is not None:
        end_date = datetime.strptime(config.DataConfig.EVAL_END_DATE, '%Y-%m-%d')
        start_date = end_date - timedelta(days=eval_days)
        start_date_str = start_date.strftime('%Y-%m-%d')
        print(f"Using optimized evaluation period: {eval_days} days ({start_date_str} to {config.DataConfig.EVAL_END_DATE})")
    else:
        start_date_str = config.DataConfig.EVAL_START_DATE
        print(f"Using full evaluation period: {start_date_str} to {config.DataConfig.EVAL_END_DATE}")

    raw_eval_df = data_manager.get_market_data(
        symbols, config.DataConfig.TIMEFRAME, start_date_str, config.DataConfig.EVAL_END_DATE
    )
    if raw_eval_df.empty:
        raise ValueError("Failed to fetch evaluation data.")

    processed_eval_df = add_technical_indicators(raw_eval_df)
    
    market_frames, price_history, processed_symbols = RLDataProcessor(
        features_to_use=config.DataConfig.FEATURES,
        sequence_length=config.TrainingConfig.SEQUENCE_LENGTH
    ).process(processed_eval_df)
    
    print(f"Evaluation data shape: {market_frames.shape}")
    print(f"Price history shape: {price_history.shape}")
    
    # --- 2. Load Trained Agent and Set Up Environment ---
    agent_type = config.TrainingConfig.AGENT_TYPE
    policy_type = config.TrainingConfig.POLICY_TYPE
    
    model_name = f"{config.TrainingConfig.MODEL_ARCHITECTURE}_{len(processed_symbols)}syms_{config.TrainingConfig.SEQUENCE_LENGTH}seq"
    model_path = f"{config.MODELS_DIR}/{model_name}/{model_name}.zip"
    # model_path = os.path.join(config.MODELS_DIR, "best_model.zip")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found. Please run training first.")

    if policy_type == 'MlpLstmPolicy': 
        agent_type = 'RecurrentPPO'

    print(f"Loading trained agent from: {model_path}")
    AgentClass = AGENT_MAP.get(agent_type)
    
    # Load model with optimizations
    if fast_mode and torch.cuda.is_available():
        # Clear GPU cache before loading
        torch.cuda.empty_cache()
    
    model = AgentClass.load(model_path, device='cuda' if torch.cuda.is_available() else 'cpu')
    
    # Set model to evaluation mode for faster inference
    if hasattr(model.policy, 'eval'):
        model.policy.eval()

    # Create the evaluation environment
    eval_env = MultiAssetTradingEnv(
        market_frames=market_frames,
        price_history=price_history,
        symbols=processed_symbols,
        initial_balance=config.TrainingConfig.INITIAL_BALANCE,
        transaction_fee_percent=config.TrainingConfig.TRANSACTION_FEE_PERCENT,
        shuffle_assets=config.TrainingConfig.SHUFFLE_ASSETS
    )

    # --- 3. Run the Backtest ---
    print("Running backtest...")
    obs, info = eval_env.reset()
    all_trades = []
    portfolio_values = [config.TrainingConfig.INITIAL_BALANCE]
    balance_values = [config.TrainingConfig.INITIAL_BALANCE]  # Track balance separately
    reward_values = []  # Track rewards
    secured_profits = []
    dynamic_baseline = []
    
    # For recurrent policies, we need to manage the LSTM states
    lstm_states = None
    num_envs = 1 
    episode_starts = np.ones((num_envs,), dtype=bool)

    # Determine max steps
    total_steps = len(market_frames) - 1
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)
        print(f"Running evaluation for {total_steps} steps (limited from {len(market_frames) - 1})")
    
    # Progress tracking
    print_freq = max(1, total_steps // 20)  # Print progress 20 times
    
    # Performance tracking
    start_time = datetime.now()

    # List to hold the data for each step
    visualization_data = []
    
    for step in range(total_steps):
        # Progress reporting
        if step % print_freq == 0:
            progress = (step / total_steps) * 100
            elapsed = datetime.now() - start_time
            estimated_total = elapsed * (total_steps / max(step, 1))
            remaining = estimated_total - elapsed
            print(f"Progress: {progress:.1f}% ({step}/{total_steps}) - "
                  f"Elapsed: {elapsed.seconds}s, Remaining: {remaining.seconds}s")
        
        # Use torch.no_grad() for efficient inference
        with torch.no_grad():
            if agent_type == 'RecurrentPPO':
                action, lstm_states = model.predict(
                    obs, state=lstm_states, episode_start=episode_starts, deterministic=True
                )
            else:
                action, _ = model.predict(obs, deterministic=True)
        
        # Collect data for JSON before stepping
        step_data = {
            "step": step,
            "symbols": eval_env.current_symbols_in_order,
            "observation": obs,
            "action": action,
            "info": info
        }
        
        visualization_data.append(step_data)

        obs, reward, done, truncated, info = eval_env.step(action)
        episode_starts = np.array([done or truncated])
        
        portfolio_values.append(info['portfolio_value'])
        balance_values.append(info['balance'])  # Track balance at each step
        reward_values.append(reward)  # Track reward at each step
        dynamic_baseline.append(info["dynamic_baseline"])
        secured_profits.append(info['secured_profits'])
        if info.get('trades_this_step'):
            all_trades.extend(info['trades_this_step'])
        
        # Memory cleanup during evaluation
        if fast_mode and step % 100 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        if done or truncated:
            print(f"Backtest finished early at step {step}")
            break

    # Add the final step's data
    final_step_data = {
        "step": len(market_frames) - 1,
        "symbols": eval_env.current_symbols_in_order,
        "observation": obs,
        "action": np.zeros(eval_env.num_assets), # No action on final step
        "info": info
    }
    visualization_data.append(final_step_data)

    # --- 4. Analyze and Visualize Results and Save Visualization Data to JSON  ---
    print("--- Backtest Performance Analysis ---")
    print("\nSaving backtest data for visualization...")
    # Convert all numpy types in the collected data to native Python types
    serializable_data = convert_to_json_serializable(visualization_data)
    
    json_output_path = f"{config.MODELS_DIR}/{model_name}/backtest_visualization_data.json"
    with open(json_output_path, 'w') as f:
        json.dump(serializable_data, f, indent=4)
    print(f"Successfully saved visualization data to: {os.path.abspath(json_output_path)}")

    trades_df = pd.DataFrame(all_trades)
    final_value = portfolio_values[-1]
    total_return_pct = (final_value - config.TrainingConfig.INITIAL_BALANCE) / config.TrainingConfig.INITIAL_BALANCE * 100
    
    print(f"Final Portfolio Value: ${final_value:,.2f}")
    print(f"Final Balance: ${balance_values[-1]:,.2f}")
    print(f"Total Return: {total_return_pct:.2f}%")
    if not trades_df.empty:
        print(f"Total Trades: {len(trades_df)}")
        print(f"Trades per hour: {len(trades_df) / (total_steps / 60):.2f}")  # Assuming hourly data
    
    # Calculate additional metrics
    portfolio_series = pd.Series(portfolio_values)
    returns = portfolio_series.pct_change().dropna()
    
    if len(returns) > 0:
        sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252 * 24) if returns.std() > 0 else 0
        max_drawdown = ((portfolio_series.cummax() - portfolio_series) / portfolio_series.cummax()).max()
        print(f"Sharpe Ratio (annualized): {sharpe_ratio:.3f}")
        print(f"Maximum Drawdown: {max_drawdown:.2%}")

    # --- Create the Consolidated Dashboard ---
    print("Creating visualization dashboard...")
    plot_evaluation_dashboard(
        portfolio_values, 
        balance_values, 
        reward_values, 
        dynamic_baseline, 
        secured_profits, 
        price_history, 
        trades_df, 
        processed_symbols, 
        obs['market']
    )
    
    # Save results
    if not trades_df.empty:
        results_path = os.path.join(config.MODELS_DIR, f"{model_name}", "_evaluation_results.csv")
        trades_df.to_csv(results_path, index=False)
        print(f"Trades saved to: {results_path}")
    
    return {
        'final_value': final_value,
        'total_return_pct': total_return_pct,
        'num_trades': len(trades_df),
        'sharpe_ratio': sharpe_ratio if 'sharpe_ratio' in locals() else None,
        'max_drawdown': max_drawdown if 'max_drawdown' in locals() else None
    }

def plot_evaluation_dashboard(portfolio_values, balance_values, reward_values, dynamic_baseline, secured_profits, price_history, trades_df, symbols, final_obs):
    """Creates an enhanced multi-window dashboard with comprehensive evaluation metrics."""
    
    # Close any existing figures
    plt.close('all')
    
    # --- Auto Color Generation ---
    # 1. Generate a unique color for each symbol.
    colors = generate_distinct_colors(len(symbols))
    symbol_colours = {symbol: colors[i] for i, symbol in enumerate(symbols)}
    

    # Create windows asynchronously
    windows = {}
    
    # Window 1: Main Portfolio Performance
    windows['portfolio'] = create_portfolio_window(portfolio_values, balance_values, reward_values, dynamic_baseline, secured_profits, price_history, trades_df)
    
    # --- New Separate Window ---
    # 2. Create the dedicated asset price window.
    windows['prices'] = create_asset_price_window(price_history, trades_df, symbols, symbol_colours)
    
    # Window 3: Market Analysis & ML Data
    windows['market'] = create_market_window(price_history, symbols, final_obs, symbol_colours)
    
    # Window 4: Trading Analytics
    windows['trading'] = create_trading_window(trades_df, portfolio_values, symbols, price_history, symbol_colours)
    
    # Show all windows
    plt.show()
    
    return windows

def create_portfolio_window(portfolio_values, balance_values, reward_values, dynamic_baseline, secured_profits, price_history, trades_df):
    """
    Main portfolio performance window with rewards, metrics, drawdown, and allocation.
    """
    fig = plt.figure(figsize=(18, 14))
    fig.canvas.manager.set_window_title('Portfolio Performance')
    fig.suptitle('Portfolio Performance Dashboard', fontsize=22, fontweight='bold', y=0.98)

    # Use a 4x2 grid to accommodate all charts cleanly
    gs = fig.add_gridspec(4, 2,
                          height_ratios=[3, 2.5, 2.5, 1.5],
                          hspace=0.6, wspace=0.2,
                          left=0.06, right=0.96, top=0.92, bottom=0.08)

    # === ax1: Main Portfolio Chart ===
    ax1 = fig.add_subplot(gs[0, :])
    min_length = min(len(portfolio_values), len(balance_values), len(dynamic_baseline), len(secured_profits))
    portfolio_index = price_history.index[:min_length]
    portfolio_values_trimmed = portfolio_values[:min_length]
    balance_values_trimmed = balance_values[:min_length]
    dynamic_baseline_trimmed = dynamic_baseline[:min_length]

    ax1.plot(portfolio_index, portfolio_values_trimmed, label='Portfolio Value', color='#2E86C1', linewidth=2)
    ax1.plot(portfolio_index, balance_values_trimmed, label='Cash Balance', color='#28B463', linewidth=1.5, linestyle='--')
    ax1.plot(portfolio_index, dynamic_baseline_trimmed, label='Baseline', color="#ED321D", linewidth=1.5, linestyle=':')
    initial_balance = portfolio_values_trimmed[0]
    ax1.axhline(y=initial_balance, color='#95A5A6', linestyle=':', label=f'Initial Balance (${initial_balance:,.0f})', linewidth=2)
    ax1.set_title('Portfolio Value Over Time', fontsize=16, fontweight='bold')
    ax1.set_ylabel('Value ($)', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.legend(loc='lower left', fontsize=6)
    ax1.tick_params(axis='x', rotation=15, labelsize=10)
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter('${x:,.0f}'))
    
    # === ax_reward: Reward Analysis (Moved Here) ===
    ax_reward = fig.add_subplot(gs[1, 0])
    if reward_values:
        reward_index = price_history.index[1:len(reward_values)+1]
        ax_reward.plot(reward_index, reward_values, color='#8E44AD', lw=1.5, alpha=0.7, label='Reward')
        if len(reward_values) > 10:
            window = min(20, len(reward_values) // 5)
            moving_avg = pd.Series(reward_values).rolling(window=window, center=True).mean()
            ax_reward.plot(reward_index, moving_avg, color='#E74C3C', lw=2, label=f'MA({window})')
        ax_reward.axhline(y=0, color='black', linestyle='-', alpha=0.5, lw=1)
        ax_reward.set_title('Reward Analysis (per step)', fontsize=16, fontweight='bold')
        ax_reward.set_ylabel('Reward', fontsize=12)
        ax_reward.legend(loc='upper right', fontsize=10)
        ax_reward.grid(True, linestyle='--', alpha=0.4)

    # === ax_cum_reward: Cumulative Rewards (Moved Here) ===
    ax_cum_reward = fig.add_subplot(gs[1, 1])
    if reward_values:
        reward_index = price_history.index[1:len(reward_values)+1]
        cumulative_rewards = np.cumsum(reward_values)
        ax_cum_reward.plot(reward_index, cumulative_rewards, color='#F39C12', lw=2.5, label='Cumulative Reward')
        ax_cum_reward.set_title('Cumulative Rewards', fontsize=16, fontweight='bold')
        ax_cum_reward.set_ylabel('Total Reward', fontsize=12)
        ax_cum_reward.grid(True, linestyle='--', alpha=0.4)

    
   # === ax3: Performance Metrics (FIXED LABELS) ===
    ax3 = fig.add_subplot(gs[2, 1]) # Corrected subplot assignment
    ax3.axis('off')
    ax3.set_title('Performance Metrics', fontsize=16, fontweight='bold')
    final_value = portfolio_values_trimmed[-1]
    initial_value = portfolio_values_trimmed[0]
    total_return = (final_value - initial_value) / initial_value * 100
    
    portfolio_series = pd.Series(portfolio_values_trimmed)
    returns = portfolio_series.pct_change().dropna()
    
    # Calculate metrics
    volatility = returns.std() * np.sqrt(252 * 24) * 100 if len(returns) > 1 else 0
    sharpe = returns.mean() / returns.std() * np.sqrt(252 * 24) if len(returns) > 1 and returns.std() > 0 else 0
    
    rolling_max = portfolio_series.expanding().max()
    drawdown = (portfolio_series - rolling_max) / rolling_max
    max_drawdown = drawdown.min() * 100
    
    win_rate = (returns > 0).mean() * 100 if len(returns) > 0 else 0
    
    metrics = {
        'Total Return': f'{total_return:.2f}%',
        'Sharpe Ratio': f'{sharpe:.3f}',
        'Max Drawdown': f'{max_drawdown:.2f}%',
        'Volatility': f'{volatility:.2f}%',
        'Win Rate': f'{win_rate:.1f}%',
        'Final Value': f'${final_value:,.0f}',
        'Final Cash': f'${balance_values_trimmed[-1]:,.0f}',
        'Total Trades': f'{len(trades_df)}' if not trades_df.empty else '0'
    }
    
    ax3.axis('off')
    ax3.set_title('Performance Metrics', fontsize=14, fontweight='bold', pad=20)
    
    y_pos = 0.9
    for metric, value in metrics.items():
        # Color code based on performance
        if 'Return' in metric or 'Sharpe' in metric or 'Win' in metric:
            color = '#27AE60' if not value.startswith('-') else '#E74C3C'
        elif 'Drawdown' in metric:
            color = '#E74C3C'
        else:
            color = '#2C3E50'
        
        ax3.text(0.05, y_pos, f'{metric}:', fontweight='bold', fontsize=11, 
                transform=ax3.transAxes)
        ax3.text(0.75, y_pos, value, fontsize=11, transform=ax3.transAxes, 
                color=color, fontweight='bold')
        y_pos -= 0.1
    
    # === Drawdown Chart ===
    ax4 = fig.add_subplot(gs[2, 0])
    if len(portfolio_values_trimmed) > 1:
        drawdown_pct = drawdown * 100
        time_index = price_history.index[:len(drawdown_pct)]
        ax4.fill_between(time_index, drawdown_pct, 0, color='#E74C3C', alpha=0.6)
        ax4.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=1)
        
        ax4.set_title('Portfolio Drawdown', fontsize=14, fontweight='bold')
        ax4.set_ylabel('Drawdown (%)', fontsize=12)
        ax4.grid(True, linestyle='--', alpha=0.3, linewidth=0.5)

    
    # === ax5: Portfolio Allocation ===
    ax5 = fig.add_subplot(gs[3, :])
    cash_allocation = (pd.Series(balance_values_trimmed) / pd.Series(portfolio_values_trimmed) * 100).fillna(100)
    ax5.fill_between(portfolio_index, 0, cash_allocation, label='Cash %', color='#28B463', alpha=0.7)
    ax5.fill_between(portfolio_index, cash_allocation, 100, label='Invested %', color='#2E86C1', alpha=0.7)
    ax5.set_title('Portfolio Allocation Over Time', fontsize=16, fontweight='bold')
    ax5.set_ylabel('Allocation (%)', fontsize=12)
    ax5.set_ylim(0, 100)
    ax5.legend(loc='upper right', fontsize=11)
    ax5.grid(True, linestyle='--', alpha=0.4)
    ax5.yaxis.set_major_formatter(mticker.StrMethodFormatter('{x:.0f}%'))

    # Apply consistent date formatting to all time-series plots
    for ax in [ax1, ax_reward, ax_cum_reward, ax4, ax5]:
        ax.tick_params(axis='x', rotation=15, labelsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))

    
    return fig

def create_asset_price_window(price_history, trades_df, symbols, symbol_colors):
    """
    Creates a dedicated window for asset prices with trade markers.
    
    Args:
        price_history (pd.DataFrame): DataFrame of asset prices.
        trades_df (pd.DataFrame): DataFrame of executed trades.
        symbols (list): List of asset symbols.
        symbol_colors (dict): A dictionary mapping symbols to their unique colors.
    """
    fig = plt.figure(figsize=(20, 10), constrained_layout=True)
    fig.canvas.manager.set_window_title('Asset Prices')
    fig.suptitle('Asset Prices with Trade Execution Points', fontsize=22, fontweight='bold')

    # Create a 1x2 grid: 80% for the plot, 20% for the symbol table
    gs = fig.add_gridspec(1, 2, width_ratios=[4, 1])
    
    # --- Main Plot Panel ---
    ax = fig.add_subplot(gs[0, 0])
    
    # Plot asset price lines without individual labels
    for symbol in symbols:
        ax.plot(price_history.index, price_history[symbol],
                color=symbol_colors[symbol],
                linewidth=1.5, alpha=0.9)

    # Add trade markers
    if not trades_df.empty:
        for symbol in symbols:
            symbol_trades = trades_df[trades_df['symbol'] == symbol]
            if not symbol_trades.empty:
                buy_trades = symbol_trades[symbol_trades['type'] == 'buy']
                sell_trades = symbol_trades[symbol_trades['type'] == 'sell']
                
                if not buy_trades.empty:
                    buy_dates = price_history.index[buy_trades['step']]
                    buy_prices = buy_trades['price'].values
                    # CORRECTED: Removed the 'label' argument to fix the AttributeError
                    ax.scatter(buy_dates, buy_prices, 
                              marker='^', color='#27AE60', s=40, alpha=1.0, 
                              edgecolors='white', linewidth=1.5, zorder=10)

                if not sell_trades.empty:
                    sell_dates = price_history.index[sell_trades['step']]
                    sell_prices = sell_trades['price'].values
                    # CORRECTED: Removed the 'label' argument to fix the AttributeError
                    ax.scatter(sell_dates, sell_prices, 
                              marker='v', color='#E74C3C', s=40, alpha=1.0,
                              edgecolors='white', linewidth=1.5, zorder=10)

    # Create a clean legend MANUALLY (this is the better way)
    handles, labels = ax.get_legend_handles_labels()
    
    # Create a minimal legend for only the Buy/Sell markers
    buy_marker = Line2D([0], [0], marker='^', color='w', label='Buy Trade',
                        markerfacecolor='#27AE60', markersize=10, markeredgecolor='k')
    sell_marker = Line2D([0], [0], marker='v', color='w', label='Sell Trade',
                         markerfacecolor='#E74C3C', markersize=10, markeredgecolor='k')
    ax.legend(handles=[buy_marker, sell_marker], loc='upper left', fontsize=11)
    
    ax.set_ylabel('Price ($)', fontsize=14)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.tick_params(axis='x', rotation=15, labelsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))

    # --- Symbol Table Panel ---
    ax_table = fig.add_subplot(gs[0, 1])
    ax_table.axis('off') # Hide the axes, ticks, etc.
    
    ax_table.set_title("Symbols", fontsize=16, fontweight='bold', pad=10)
    
    # Dynamically calculate spacing for the symbol list
    num_symbols = len(symbols)
    spacing = 1.0 / (num_symbols + 2) # Add padding
    
    for i, (symbol, color) in enumerate(symbol_colors.items()):
        y_pos = 1.0 - (i + 1.5) * spacing
        
        # Add a colored square
        ax_table.add_patch(Rectangle((0.05, y_pos - spacing/4), 0.1, spacing/2,
                                     facecolor=color, edgecolor='none'))
        # Add the symbol name
        ax_table.text(0.2, y_pos, symbol, fontsize=12, verticalalignment='center')
    
    return fig

def create_market_window(price_history, symbols, final_obs, symbol_colours):
    """
    A revised market analysis dashboard with a spacious vertical layout to prevent squashing.
    """
    # 1. Create a much taller figure to give every plot vertical space.
    fig = plt.figure(figsize=(16, 24), constrained_layout=True)
    fig.canvas.manager.set_window_title('Market Analysis')
    fig.suptitle('Market Analysis & ML Dashboard', fontsize=22, fontweight='bold')

    # 2. Use a simpler 4-row layout.
    gs = fig.add_gridspec(4, 1, height_ratios=[1.5, 1, 2, 1.5])

    # --- ROW 1: Heatmaps (Side-by-Side) ---
    gs_row1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], wspace=0.2)

    # Asset Returns Heatmap (with corrected time axis)
    ax_returns = fig.add_subplot(gs_row1[0])
    returns_data = price_history.pct_change().tail(20) * 100
    sns.heatmap(returns_data.T, cmap='RdYlGn', vmin=-3, vmax=3, ax=ax_returns,
                cbar_kws={'label': 'Return (%)'})
    ax_returns.set_title('Recent Returns Heatmap (%)', fontsize=16, fontweight='bold')
    # Format x-axis to show only HH:MM
    time_labels = [pd.to_datetime(label.get_text()).strftime('%H:%M') for label in ax_returns.get_xticklabels()]
    ax_returns.set_xticklabels(time_labels, rotation=45, ha='right')
    ax_returns.tick_params(axis='y', labelsize=8)


    # Asset Correlations Heatmap (with adaptive font size)
    ax_corr = fig.add_subplot(gs_row1[1])
    correlation_matrix = price_history.pct_change().corr()
    # Adaptive font size for labels
    label_fontsize = max(4, 10 - len(symbols) // 4)
    sns.heatmap(correlation_matrix, cmap='RdBu', vmin=-1, vmax=1, ax=ax_corr,
                cbar_kws={'label': 'Correlation'})
    ax_corr.set_title('Asset Correlations', fontsize=16, fontweight='bold')
    ax_corr.tick_params(axis='both', labelsize=label_fontsize)


    # --- ROW 2: Market State ---
    ax_market_state = fig.add_subplot(gs[1])
    if final_obs is not None and len(final_obs) > 0:
        reshaped_data = final_obs.reshape(-1, final_obs.shape[-1])
        sns.heatmap(reshaped_data, cmap='viridis', ax=ax_market_state, cbar_kws={'label': 'Scaled Value'})
        ax_market_state.set_title('Market State (Recent Observations)', fontsize=16, fontweight='bold')
        ax_market_state.set_xlabel('Features', fontsize=12)
        ax_market_state.set_ylabel('Asset Timesteps', fontsize=12)


    # --- ROW 3: Rolling Volatility ---
    ax_volatility = fig.add_subplot(gs[2])
    window = min(20, len(price_history) // 4)
    for symbol in symbols:
        returns = price_history[symbol].pct_change()
        rolling_vol = returns.rolling(window).std() * np.sqrt(252 * 24) * 100
        ax_volatility.plot(rolling_vol, color=symbol_colours[symbol], lw=1.5, alpha=0.8)
    ax_volatility.set_title(f'Rolling Volatility ({window}-period)', fontsize=16, fontweight='bold')
    ax_volatility.set_ylabel('Annualized Volatility (%)', fontsize=12)
    ax_volatility.grid(True, linestyle='--', alpha=0.5)
    ax_volatility.tick_params(axis='x', rotation=15, labelsize=10)


    # --- ROW 4: Risk/Return Profile and Symbol Key ---
    gs_row4 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[3], width_ratios=[2,1], wspace=0.2)
    
    # Risk-Return Profile
    ax_risk_return = fig.add_subplot(gs_row4[0])
    for symbol in symbols:
        asset_returns = price_history[symbol].pct_change().dropna()
        asset_return = asset_returns.mean() * 252 * 24 * 100
        asset_risk = asset_returns.std() * np.sqrt(252 * 24) * 100
        ax_risk_return.scatter(asset_risk, asset_return, color=symbol_colours[symbol], s=60, alpha=0.8, edgecolors='black')
    ax_risk_return.set_title('Risk-Return Profile', fontsize=16, fontweight='bold')
    ax_risk_return.set_xlabel('Annualized Volatility (%)', fontsize=12)
    ax_risk_return.set_ylabel('Annualized Return (%)', fontsize=12)
    ax_risk_return.grid(True, linestyle='--', alpha=0.5)

    # Symbol Table
    ax_table = fig.add_subplot(gs_row4[1])
    ax_table.axis('off')
    ax_table.set_title("Symbols", fontsize=16, fontweight='bold', pad=10)
    num_symbols = len(symbols)
    spacing = 1.0 / (num_symbols + 2)
    for i, (symbol, color) in enumerate(symbol_colours.items()):
        y_pos = 1.0 - (i + 1.5) * spacing
        ax_table.add_patch(Rectangle((0.05, y_pos - spacing/4), 0.1, spacing/2, facecolor=color))
        ax_table.text(0.2, y_pos, symbol, fontsize=12, va='center')

    return fig

def create_trading_window(trades_df, portfolio_values, symbols, price_history, symbol_colours):
    """Generates a polished trading analytics dashboard with improved readability."""
    
    # Handle the case of no trades gracefully
    if trades_df.empty:
        fig, ax = plt.subplots(figsize=(16, 10), constrained_layout=True)
        fig.canvas.manager.set_window_title('Trading Analytics')
        ax.text(0.5, 0.5, 'No Trades Executed During This Period', 
                ha='center', va='center', fontsize=20, style='italic', color='gray')
        ax.axis('off')
        return fig

    fig = plt.figure(figsize=(18, 14))
    fig.canvas.manager.set_window_title('Trading Analytics')
    fig.suptitle('Trading Analytics Dashboard', fontsize=22, fontweight='bold', y=0.98)

    gs = fig.add_gridspec(3, 2,
                          height_ratios=[3, 3, 1.5],
                          hspace=0.5, wspace=0.25,
                          left=0.06, right=0.96, top=0.9, bottom=0.1)

    # === ax1: Trade Distribution by Symbol ===
    ax1 = fig.add_subplot(gs[0, 0])
    trade_summary = trades_df.groupby(['symbol', 'type']).size().unstack(fill_value=0)
    trade_summary.plot(kind='bar', ax=ax1, 
                       color={'buy': '#27AE60', 'sell': '#E74C3C'}, 
                       width=0.8, alpha=0.85)
    
    ax1.set_title('Trade Count by Symbol', fontsize=16, fontweight='bold')
    ax1.set_ylabel('Number of Trades', fontsize=12)
    ax1.set_xlabel('') # Remove redundant x-label
    # Correctly rotate labels for readability
    ax1.tick_params(axis='x', rotation=45, labelsize=10)#ha='right')
    ax1.legend(['Buys', 'Sells'], fontsize=11)
    ax1.grid(True, axis='y', linestyle='--', alpha=0.5)


 # === ax_hourly: Trade Timing by Hour (NEW) ===
    ax_hourly = fig.add_subplot(gs[0, 1])
    trades_df_copy = trades_df.copy()
    trades_df_copy['datetime'] = price_history.index[trades_df_copy['step']]
    trades_df_copy['hour'] = trades_df_copy['datetime'].dt.hour
    hourly_symbol_trades = trades_df_copy.groupby(['hour', 'symbol']).size().unstack(fill_value=0)
    
    # Use the generated symbol colors for the stacked bar chart
    plot_colors = [symbol_colours.get(s, '#333333') for s in hourly_symbol_trades.columns]
    hourly_symbol_trades.plot(kind='bar', stacked=True, ax=ax_hourly,
                              color=plot_colors, width=0.8, alpha=0.85)
    ax_hourly.set_title('Trade Composition by Hour', fontsize=16, fontweight='bold')
    ax_hourly.set_xlabel('Hour of Day', fontsize=12)
    ax_hourly.set_ylabel('Number of Trades', fontsize=12)
    ax_hourly.tick_params(axis='x', rotation=0)
    ax_hourly.legend(fontsize=8, ncol=2)
    ax_hourly.grid(True, axis='y', linestyle='--', alpha=0.5)

    # === ax2: Realized P&L by Symbol ===
    ax2 = fig.add_subplot(gs[2, 1])
    pnl_by_symbol = {}
    for symbol in symbols:
        symbol_trades = trades_df[trades_df['symbol'] == symbol]
        buy_cost = (symbol_trades[symbol_trades['type'] == 'buy']['amount'] * symbol_trades[symbol_trades['type'] == 'buy']['price']).sum()
        sell_revenue = (symbol_trades[symbol_trades['type'] == 'sell']['amount'] * symbol_trades[symbol_trades['type'] == 'sell']['price']).sum()
        pnl_by_symbol[symbol] = sell_revenue - buy_cost
        
    pnl_series = pd.Series(pnl_by_symbol).sort_values()
    colors = ['#27AE60' if pnl >= 0 else '#E74C3C' for pnl in pnl_series]
    pnl_series.plot(kind='barh', ax=ax2, color=colors, alpha=0.85)
    ax2.set_title('Approx. Realized P&L by Symbol', fontsize=16, fontweight='bold')
    ax2.tick_params(axis='y', labelsize=8) # Smaller labels for symbols
    ax2.xaxis.set_major_formatter(mticker.StrMethodFormatter('${x:,.0f}'))
    ax2.grid(True, axis='x', linestyle='--', alpha=0.5)

    # === ax3: Trade Size (Value) Distribution ===
    ax3 = fig.add_subplot(gs[1, 0])
    trade_values = trades_df['amount'] * trades_df['price']
    buy_values = trade_values[trades_df['type'] == 'buy']
    sell_values = trade_values[trades_df['type'] == 'sell']
    
    bins = np.linspace(0, trade_values.max(), 20)
    ax3.hist(buy_values, bins=bins, alpha=0.8, label='Buy Value', color='#27AE60', edgecolor='white')
    ax3.hist(sell_values, bins=bins, alpha=0.8, label='Sell Value', color='#E74C3C', edgecolor='white')
    
    ax3.set_title('Distribution of Trade Value', fontsize=16, fontweight='bold')
    ax3.set_xlabel('Trade Value ($)', fontsize=12)
    ax3.set_ylabel('Frequency', fontsize=12)
    ax3.xaxis.set_major_formatter(mticker.StrMethodFormatter('${x:,.0f}'))
    ax3.legend(fontsize=11)
    ax3.grid(True, linestyle='--', alpha=0.5)

    # === ax4: Portfolio Returns Distribution ===
    ax4 = fig.add_subplot(gs[1, 1])
    returns = pd.Series(portfolio_values).pct_change().dropna() * 100
    
    if not returns.empty:
        mean_return = returns.mean()
        std_return = returns.std()
        
        returns.plot(kind='hist', ax=ax4, bins=40, alpha=0.75, color='#3498DB', density=True, edgecolor='white')
        ax4.axvline(mean_return, color='#E74C3C', linestyle='--', linewidth=2, label=f'Mean: {mean_return:.3f}%')
        ax4.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.7)
        
        ax4.set_title('Portfolio Returns Distribution (per step)', fontsize=16, fontweight='bold')
        ax4.set_xlabel('Return (%)', fontsize=12)
        ax4.set_ylabel('Density', fontsize=12)
        ax4.legend(fontsize=11)
        ax4.grid(True, linestyle='--', alpha=0.5)
        
        stats_text = f'Std. Dev: {std_return:.3f}%\nSkewness: {returns.skew():.3f}\nKurtosis: {returns.kurtosis():.3f}'
        ax4.text(0.03, 0.97, stats_text, transform=ax4.transAxes, fontsize=10,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # === ax5: Summary Statistics Table ===
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.axis('off')

    total_trades = len(trades_df)
    total_volume = (trades_df['amount'] * trades_df['price']).sum()
    avg_trade_size = total_volume / total_trades if total_trades > 0 else 0
    
    winning_trades = len(pnl_series[pnl_series > 0])
    losing_trades = len(pnl_series[pnl_series <= 0])
    win_rate = (winning_trades / len(pnl_series) * 100) if pnl_series.any() else 0
    
    summary_data = [
        ['Total Trades', f'{total_trades:,}'],
        ['Total Volume Traded', f'${total_volume:,.2f}'],
        ['Avg. Trade Value', f'${avg_trade_size:,.2f}'],
        ['Winning Symbols', f'{winning_trades}'],
        ['Losing Symbols', f'{losing_trades}'],
        ['Symbol Win Rate', f'{win_rate:.1f}%']
    ]
    
    table = ax5.table(cellText=summary_data, colLabels=['Metric', 'Value'],
                      cellLoc='left', loc='center', colWidths=[0.3, 0.3])
    
    table.auto_set_font_size(False)
    table.set_fontsize(14)
    table.scale(1, 2.5)

    # Style the table
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('none')
        cell.set_text_props(ha='left', va='center')
        if row == 0: # Header
            cell.set_text_props(weight='bold', color='white')
            cell.set_facecolor('#34495E')
        else: # Data rows
            cell.set_facecolor('#ECF0F1' if row % 2 == 0 else 'white')
            if col == 0:
                cell.set_text_props(weight='bold')

    ax5.set_title('Overall Trading Statistics', fontsize=18, fontweight='bold', pad=25)
    
    # This automatically adjusts subplot params so that the subplots fit into the figure area.
    fig.tight_layout(rect=[0, 0, 1, 0.95]) # Adjust for suptitle
    
    return fig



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

def display_optimized_params(params, model_name=None):
    """
    Display optimized parameters in a formatted way.
    
    Args:
        params: Dictionary of optimized parameters
        model_name: Optional model name for the header
    """
    if params is None:
        print("No parameters to display.")
        return
    
    if model_name:
        print(f"\n{'='*60}")
        print(f"OPTIMIZED PARAMETERS FOR: {model_name}")
        print(f"{'='*60}")
    else:
        print(f"\n{'='*40}")
        print("OPTIMIZED PARAMETERS")
        print(f"{'='*40}")
    
    # Separate different types of parameters
    basic_params = {}
    policy_params = {}
    agent_specific = {}
    
    for key, value in params.items():
        if key == 'policy_kwargs':
            policy_params = value
        elif key in ['learning_rate']:
            basic_params[key] = value
        else:
            agent_specific[key] = value
    
    # Display basic parameters
    if basic_params:
        print("\n📊 BASIC PARAMETERS:")
        for key, value in basic_params.items():
            if isinstance(value, float):
                print(f"  {key:<20}: {value:.6f}")
            else:
                print(f"  {key:<20}: {value}")
    
    # Display agent-specific parameters
    if agent_specific:
        print("\n🤖 AGENT-SPECIFIC PARAMETERS:")
        for key, value in agent_specific.items():
            if isinstance(value, float):
                print(f"  {key:<20}: {value:.6f}")
            else:
                print(f"  {key:<20}: {value}")
    
    # Display policy parameters
    if policy_params:
        print("\n🧠 POLICY PARAMETERS:")
        for key, value in policy_params.items():
            if key == 'net_arch':
                print(f"  {key:<20}: {value}")
            elif key == 'kan_arch':
                print(f"  {key:<20}: {value}")
            elif key == 'activation_fn':
                print(f"  {key:<20}: {str(value)}")
            elif isinstance(value, float):
                print(f"  {key:<20}: {value:.6f}")
            else:
                print(f"  {key:<20}: {value}")
    
    print(f"{'='*60}\n")

def save_params_as_json(params, model_name, filename="optimized_params.json"):
    """
    Save optimized parameters as a human-readable JSON file.
    
    Args:
        params: Dictionary of optimized parameters
        model_name: Name of the model directory
        filename: Name of the JSON file to save
    """
    if params is None:
        print("No parameters to save.")
        return
    
    # Convert parameters to JSON-serializable format
    json_params = {}
    for key, value in params.items():
        if key == 'policy_kwargs' and isinstance(value, dict):
            json_policy = {}
            for pk, pv in value.items():
                if hasattr(pv, '__name__'):  # For activation functions
                    json_policy[pk] = str(pv)
                elif hasattr(pv, '__class__'):  # For class objects
                    json_policy[pk] = str(pv.__class__.__name__)
                else:
                    json_policy[pk] = pv
            json_params[key] = json_policy
        elif hasattr(value, '__name__'):  # For functions
            json_params[key] = str(value)
        elif hasattr(value, '__class__') and not isinstance(value, (int, float, str, list, dict, bool)):
            json_params[key] = str(value.__class__.__name__)
        else:
            json_params[key] = value
    
    # Add metadata
    json_params['_metadata'] = {
        'model_name': model_name,
        'saved_at': datetime.now().isoformat(),
        'note': 'Parameters used for model optimization'
    }
    
    json_path = os.path.join(config.MODELS_DIR, model_name, filename)
    
    try:
        with open(json_path, 'w') as f:
            json.dump(json_params, f, indent=2)
        print(f"✅ Parameters saved as JSON: {json_path}")
    except Exception as e:
        print(f"❌ Error saving JSON: {e}")

def compare_parameters(model_names):
    """
    Compare optimized parameters across multiple models.
    
    Args:
        model_names: List of model names to compare
    """
    if not isinstance(model_names, list):
        model_names = [model_names]
    
    print(f"\n{'='*80}")
    print("PARAMETER COMPARISON")
    print(f"{'='*80}")
    
    all_params = {}
    for model_name in model_names:
        params = load_optimized_params(model_name)
        if params:
            all_params[model_name] = params
        else:
            print(f"⚠️  Could not load parameters for {model_name}")
    
    if not all_params:
        print("No parameters to compare.")
        return
    
    # Get all unique parameter keys
    all_keys = set()
    for params in all_params.values():
        all_keys.update(params.keys())
        if 'policy_kwargs' in params:
            all_keys.update([f"policy_kwargs.{k}" for k in params['policy_kwargs'].keys()])
    
    all_keys = sorted(all_keys)
    
    # Create comparison table
    comparison_data = []
    for key in all_keys:
        row = {'Parameter': key}
        for model_name in model_names:
            if model_name in all_params:
                params = all_params[model_name]
                if key.startswith('policy_kwargs.'):
                    sub_key = key.replace('policy_kwargs.', '')
                    value = params.get('policy_kwargs', {}).get(sub_key, 'N/A')
                else:
                    value = params.get(key, 'N/A')
                
                # Format value for display
                if isinstance(value, float):
                    row[model_name] = f"{value:.6f}"
                elif hasattr(value, '__name__'):
                    row[model_name] = value.__name__
                else:
                    row[model_name] = str(value)
            else:
                row[model_name] = 'N/A'
        comparison_data.append(row)
    
    # Display as DataFrame for better formatting
    df = pd.DataFrame(comparison_data)
    df.set_index('Parameter', inplace=True)
    
    print(df.to_string())
    print(f"{'='*80}\n")

def list_available_models():
    """
    List all available models with their optimized parameters.
    """
    print(f"\n{'='*60}")
    print("AVAILABLE MODELS WITH OPTIMIZED PARAMETERS")
    print(f"{'='*60}")
    
    if not os.path.exists(config.MODELS_DIR):
        print(f"Models directory not found: {config.MODELS_DIR}")
        return []
    
    available_models = []
    
    for item in os.listdir(config.MODELS_DIR):
        model_path = os.path.join(config.MODELS_DIR, item)
        if os.path.isdir(model_path):
            params_path = os.path.join(model_path, "optimized_params.pkl")
            results_path = os.path.join(model_path, "results.pkl")
            model_file = os.path.join(model_path, f"{item}.zip")
            
            status = "✅" if os.path.exists(params_path) else "❌"
            has_results = "📊" if os.path.exists(results_path) else "  "
            has_model = "🤖" if os.path.exists(model_file) else "  "
            
            print(f"{status} {has_results} {has_model} {item}")
            
            if os.path.exists(params_path):
                available_models.append(item)
    
    print(f"\nLegend: ✅=Has optimized params, 📊=Has results, 🤖=Has model file")
    print(f"{'='*60}\n")
    
    return available_models

def load_and_display_model_info(model_name):
    """
    Load and display comprehensive information about a model.
    
    Args:
        model_name: Name of the model directory
    """
    print(f"\n{'='*80}")
    print(f"COMPREHENSIVE MODEL INFO: {model_name}")
    print(f"{'='*80}")
    
    # Load optimized parameters
    params = load_optimized_params(model_name)
    if params:
        display_optimized_params(params)
    
    # Load results if available
    results_path = os.path.join(config.MODELS_DIR, model_name, "results.pkl")
    if os.path.exists(results_path):
        try:
            with open(results_path, 'rb') as f:
                results = pickle.load(f)
            
            print("📈 EVALUATION RESULTS:")
            eval_results = results.get('eval_results', {})
            if eval_results:
                print(f"  Average Reward: {eval_results.get('avg_reward', 'N/A'):.4f}")
                print(f"  Reward Std Dev: {eval_results.get('std_reward', 'N/A'):.4f}")
                print(f"  Avg Episode Length: {eval_results.get('avg_length', 'N/A'):.1f}")
            
            print(f"\n⚙️  MODEL CONFIGURATION:")
            config_info = results.get('config', {})
            for key, value in config_info.items():
                print(f"  {key:<20}: {value}")
            
            print(f"\n📅 METADATA:")
            print(f"  Symbols: {', '.join(results.get('symbols', []))}")
            print(f"  Timestamp: {results.get('timestamp', 'N/A')}")
            
        except Exception as e:
            print(f"❌ Error loading results: {e}")
    
    print(f"{'='*80}\n")

if __name__ == '__main__':

    available_models = list_available_models()    
    if available_models:
        for i in range(len(available_models)):
            model_name = available_models[i]
            print(f"Showing detailed info for: {model_name}")
            load_and_display_model_info(model_name)
        compare_parameters(available_models)
    else:
        print("No models with optimized parameters found.")

    run_evaluation()