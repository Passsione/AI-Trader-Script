# train_realistic_agent.py
"""
Training script for the realistic trading environment.
Supports curriculum learning and paper trading evaluation.
"""
import os
import numpy as np
from datetime import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
import config
from data_manager import EnhancedDataManager as DataManager
from data_processing import add_technical_indicators, EnhancedRLDataProcessor as RLDataProcessor
from realistic_trading_environment import RealisticTradingEnv
from config import (
    create_realistic_trading_env,
    RealisticTradingConfig,
    RealisticTrainingConfig
)


class PortfolioMetricsCallback(BaseCallback):
    """
    Custom callback to track portfolio-specific metrics during training
    """
    def __init__(self, eval_env, log_freq=1000, verbose=1):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.log_freq = log_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.sharpe_ratios = []
        self.max_drawdowns = []
        
    def _on_step(self) -> bool:
        # Log metrics every log_freq steps
        if self.n_calls % self.log_freq == 0:
            # Get info from the last step
            infos = self.locals.get('infos', [])
            
            if len(infos) > 0:
                info = infos[0]
                
                # Log to tensorboard
                self.logger.record('portfolio/equity', info.get('equity', 0))
                self.logger.record('portfolio/cash', info.get('cash', 0))
                self.logger.record('portfolio/buying_power', info.get('buying_power', 0))
                self.logger.record('portfolio/realized_pnl', info.get('realized_pnl', 0))
                self.logger.record('portfolio/unrealized_pnl', info.get('unrealized_pnl', 0))
                self.logger.record('portfolio/max_drawdown', info.get('max_drawdown', 0))
                self.logger.record('portfolio/num_positions', info.get('num_positions', 0))
                self.logger.record('portfolio/num_trades', len(info.get('trades_this_step', [])))
        
        return True
    
    def _on_rollout_end(self) -> None:
        """Evaluate on paper account periodically"""
        if RealisticTrainingConfig.EVAL_ON_PAPER_ACCOUNT and self.n_calls % 50000 == 0:
            print("\n" + "="*60)
            print("Evaluating on Alpaca Paper Account...")
            print("="*60)
            
            # This would evaluate the current policy on actual paper account
            # For safety, we'll just log that we would do this
            print("(Skipping actual paper account evaluation for safety)")
            print("In production, this would run eval episode on live paper account")


class CurriculumCallback(BaseCallback):
    """
    Implements curriculum learning by gradually increasing environment complexity
    """
    def __init__(self, env, curriculum_stages, verbose=1):
        super().__init__(verbose)
        self.env = env
        self.curriculum_stages = curriculum_stages
        self.current_stage = 0
        self.total_timesteps = 0
        
    def _on_step(self) -> bool:
        self.total_timesteps += 1
        
        # Check if we should advance to next curriculum stage
        if self.current_stage < len(self.curriculum_stages) - 1:
            stage = self.curriculum_stages[self.current_stage]
            if self.total_timesteps >= stage['timesteps']:
                self.current_stage += 1
                next_stage = self.curriculum_stages[self.current_stage]
                
                print(f"\n{'='*60}")
                print(f"Advancing to curriculum stage: {next_stage['name']}")
                print(f"{'='*60}\n")
                
                # Update environment settings
                if 'allow_shorting' in next_stage:
                    self.env.allow_shorting = next_stage['allow_shorting']
                if 'use_margin' in next_stage:
                    self.env.use_margin = next_stage['use_margin']
                    self.env.margin_multiplier = next_stage.get('margin_multiplier', 2.0)
        
        return True


def train_realistic_agent(
    symbols=None,
    use_curriculum=True,
    total_timesteps=1_000_000
):
    """
    Main training function for realistic trading agent
    """
    print("="*60)
    print("REALISTIC TRADING AGENT - TRAINING PIPELINE")
    print("="*60)
    
    # Setup
    config.setup_directories()
    
    # Step 1: Data Preparation
    print("\n--- Step 1: Fetching Data ---")
    data_manager = DataManager()
    
    if symbols is None:
        # Use Alpaca-compatible stock symbols
        symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'NVDA']
    
    print(f"Trading symbols: {symbols}")
    
    # Fetch historical data
    raw_df = data_manager.get_market_data(
        symbols,
        '1h',  # Hourly data for training
        config.DataConfig.START_DATE_TRAIN,
        config.DataConfig.END_DATE_TRAIN
    )
    
    if raw_df.empty:
        raise ValueError("Failed to fetch market data")
    
    # Process data
    print("\n--- Step 2: Processing Data ---")
    processed_df = add_technical_indicators(raw_df)
    
    rl_processor = RLDataProcessor(
        features_to_use=config.DataConfig.FEATURES,
        sequence_length=config.TrainingConfig.SEQUENCE_LENGTH
    )
    
    market_frames, price_history, processed_symbols = rl_processor.process(processed_df)
    
    if market_frames.size == 0:
        raise ValueError("Data processing failed")
    
    print(f"Market frames shape: {market_frames.shape}")
    print(f"Price history shape: {price_history.shape}")
    
    # Step 3: Create Environments
    print("\n--- Step 3: Creating Training Environment ---")
    
    # Training environment
    train_env = RealisticTradingEnv(
        market_frames=market_frames,
        price_history=price_history,
        symbols=processed_symbols,
        initial_balance=100000,
        broker_type='alpaca_paper',
        use_margin=RealisticTradingConfig.USE_MARGIN if not use_curriculum else False,
        margin_multiplier=RealisticTradingConfig.MARGIN_MULTIPLIER,
        allow_shorting=RealisticTradingConfig.ALLOW_SHORTING if not use_curriculum else False,
        transaction_fee_percent=RealisticTradingConfig.STOCK_TRANSACTION_FEE,
        min_order_value=RealisticTradingConfig.MIN_ORDER_VALUE,
        shuffle_assets=False,
        mode='training'
    )
    train_env = Monitor(train_env)
    
    # Evaluation environment (smaller)
    eval_df = data_manager.get_market_data(
        processed_symbols,
        '1h',
        config.DataConfig.EVAL_START_DATE,
        config.DataConfig.EVAL_END_DATE
    )
    eval_processed = add_technical_indicators(eval_df)
    eval_frames, eval_price_hist, _ = rl_processor.process(eval_processed)
    
    eval_env = RealisticTradingEnv(
        market_frames=eval_frames,
        price_history=eval_price_hist,
        symbols=processed_symbols,
        initial_balance=100000,
        broker_type='alpaca_paper',
        use_margin=RealisticTradingConfig.USE_MARGIN,
        margin_multiplier=RealisticTradingConfig.MARGIN_MULTIPLIER,
        allow_shorting=RealisticTradingConfig.ALLOW_SHORTING,
        transaction_fee_percent=RealisticTradingConfig.STOCK_TRANSACTION_FEE,
        min_order_value=RealisticTradingConfig.MIN_ORDER_VALUE,
        shuffle_assets=False,
        mode='training'
    )
    eval_env = Monitor(eval_env)
    
    # Step 4: Create Model
    print("\n--- Step 4: Creating RL Model ---")
    
    # Policy network configuration
    policy_kwargs = dict(
        net_arch=dict(
            pi=[512, 512, 256],  # Larger network for complex action space
            vf=[512, 512, 256]
        ),
        activation_fn=torch.nn.ReLU
    )
    
    model = PPO(
        'MultiInputPolicy',
        train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=os.path.join(config.MODELS_DIR, "realistic_agent", "tensorboard")
    )
    
    # Step 5: Setup Callbacks
    print("\n--- Step 5: Setting up Training Callbacks ---")
    
    callbacks = []
    
    # Portfolio metrics callback
    portfolio_callback = PortfolioMetricsCallback(
        eval_env=eval_env,
        log_freq=1000
    )
    callbacks.append(portfolio_callback)
    
    # Curriculum learning callback
    if use_curriculum and RealisticTrainingConfig.USE_CURRICULUM:
        curriculum_callback = CurriculumCallback(
            env=train_env,
            curriculum_stages=RealisticTrainingConfig.CURRICULUM_STAGES
        )
        callbacks.append(curriculum_callback)
    
    # Evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(config.MODELS_DIR, "realistic_agent"),
        log_path=os.path.join(config.MODELS_DIR, "realistic_agent", "logs"),
        eval_freq=10000,
        n_eval_episodes=5,
        deterministic=True,
        render=False
    )
    callbacks.append(eval_callback)
    
    # Step 6: Train
    print("\n--- Step 6: Training Agent ---")
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Curriculum learning: {use_curriculum}")
    print(f"Margin trading: {train_env.use_margin}")
    print(f"Short selling: {train_env.allow_shorting}")
    
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=True
    )
    
    # Step 7: Save Final Model
    print("\n--- Step 7: Saving Model ---")
    model_path = os.path.join(config.MODELS_DIR, "realistic_agent", "final_model.zip")
    model.save(model_path)
    print(f"Model saved to: {model_path}")
    
    # Step 8: Final Evaluation
    print("\n--- Step 8: Final Evaluation ---")
    evaluate_realistic_agent(model, eval_env, n_episodes=10)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("="*60)
    
    return model, train_env, eval_env


def evaluate_realistic_agent(model, eval_env, n_episodes=10):
    """
    Evaluate the trained agent and report detailed metrics
    """
    print(f"\nEvaluating agent over {n_episodes} episodes...")
    
    episode_metrics = []
    
    for episode in range(n_episodes):
        obs, info = eval_env.reset()
        episode_reward = 0
        done = False
        
        initial_equity = info['equity']
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            episode_reward += reward
            done = terminated or truncated
        
        # Collect episode metrics
        final_equity = info['equity']
        total_return = (final_equity - initial_equity) / initial_equity
        
        metrics = {
            'episode': episode + 1,
            'total_return': total_return,
            'final_equity': final_equity,
            'realized_pnl': info['realized_pnl'],
            'max_drawdown': info['max_drawdown'],
            'num_trades': len(eval_env.get_all_trades()),
            'reward': episode_reward
        }
        episode_metrics.append(metrics)
        
        print(f"Episode {episode + 1}: Return={total_return*100:.2f}%, "
              f"Equity=${final_equity:,.2f}, Drawdown={metrics['max_drawdown']*100:.2f}%")
    
    # Aggregate statistics
    returns = [m['total_return'] for m in episode_metrics]
    print(f"\n{'='*60}")
    print("EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"Average Return: {np.mean(returns)*100:.2f}%")
    print(f"Std Return: {np.std(returns)*100:.2f}%")
    print(f"Best Return: {np.max(returns)*100:.2f}%")
    print(f"Worst Return: {np.min(returns)*100:.2f}%")
    print(f"Win Rate: {sum(1 for r in returns if r > 0)/len(returns)*100:.1f}%")
    print(f"Average Max Drawdown: {np.mean([m['max_drawdown'] for m in episode_metrics])*100:.2f}%")
    print(f"{'='*60}\n")
    
    return episode_metrics


if __name__ == '__main__':
    import torch
    
    # Run training
    model, train_env, eval_env = train_realistic_agent(
        symbols=['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'NVDA'],
        use_curriculum=True,
        total_timesteps=500_000  # Start with 500k for testing
    )
