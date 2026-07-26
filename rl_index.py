# complete_rl_training.py
"""
Complete the RL training pipeline with proper model training and evaluation.
This fixes the incomplete pipeline in rl_index.py
"""
import os
import pandas as pd
import numpy as np
import torch
import optuna
from stable_baselines3 import PPO, A2C, DDPG, SAC, TD3
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
from stable_baselines3.common.torch_layers import CombinedExtractor
from stable_baselines3.common.monitor import Monitor
from sb3_contrib import RecurrentPPO
import pickle
import json
import gc
from datetime import datetime, timedelta

import config
from data_manager import EnhancedDataManager as DataManager
from realistic_trading_environment import RealisticTradingEnv
from data_processing import add_technical_indicators, EnhancedRLDataProcessor as RLDataProcessor
from symbol_manager import get_symbol_manager

from custom_kan_policy import CustomKANPolicy, RecurrentKANPolicy
from custom_transformer_policy import CustomTransformerPolicy

# --- Model and Policy Mapping ---
AGENT_MAP = {
    'PPO': PPO,
    'A2C': A2C,
    'RecurrentPPO': RecurrentPPO,
    # NOTE: DDPG, SAC, TD3 are off-policy and may require different environment setups or wrappers.
    'DDPG': DDPG,
    'SAC': SAC,
    'TD3': TD3
}

POLICY_MAP = {
    'MlpPolicy': 'MultiInputPolicy',
    'MlpLstmPolicy': 'MlpLstmPolicy', 
    'CustomKANPolicy': CustomKANPolicy,
    'RecurrentKANPolicy': RecurrentKANPolicy,
    'TransformerPolicy': CustomTransformerPolicy
}


def create_optimized_eval_env(symbols, eval_days=30, rl_processor=None):
    """
    Create evaluation environment that GUARANTEES same symbols as training
    
    CRITICAL: symbols parameter must be the PROCESSED symbols from training,
              not the original requested symbols
    
    Args:
        symbols: The ACTUAL processed symbols from training data (not config symbols!)
        eval_days: Number of days for evaluation
        rl_processor: Reuse the same processor from training to ensure consistency
    """
    data_manager = DataManager()
    
    # Calculate dates for evaluation period
    end_date = datetime.strptime(config.DataConfig.EVAL_END_DATE, '%Y-%m-%d')
    start_date = end_date - timedelta(days=eval_days)
    start_date_str = start_date.strftime('%Y-%m-%d')
    
    print(f"\n📊 Creating eval env for {len(symbols)} symbols: {symbols}")
    print(f"   Date range: {start_date_str} to {config.DataConfig.EVAL_END_DATE}")
    
    # Fetch data for the EXACT symbols from training
    eval_df = data_manager.get_market_data(
        symbols,  # Use exact symbols from training
        config.DataConfig.TIMEFRAME,
        start_date_str,
        config.DataConfig.EVAL_END_DATE
    )
    
    if eval_df.empty:
        print("⚠️  Warning: No evaluation data found, using training data subset")
        return None
    
    # Check which symbols actually have eval data
    symbols_in_eval = eval_df['symbol'].unique()
    missing_symbols = set(symbols) - set(symbols_in_eval)
    
    if missing_symbols:
        print(f"⚠️  WARNING: Missing symbols in eval data: {missing_symbols}")
        print(f"   This will cause shape mismatch!")
        print(f"   Train expects {len(symbols)} symbols, eval has {len(symbols_in_eval)}")
        
        # CRITICAL: If symbols are missing, we need to either:
        # 1. Fill them with dummy data, OR
        # 2. Use a longer date range to capture them
        
        # Option 2: Try longer date range
        print(f"   Trying longer date range to capture all symbols...")
        longer_start = end_date - timedelta(days=eval_days * 2)
        eval_df = data_manager.get_market_data(
            symbols,
            config.DataConfig.TIMEFRAME,
            longer_start.strftime('%Y-%m-%d'),
            config.DataConfig.EVAL_END_DATE
        )
        
        symbols_in_eval = eval_df['symbol'].unique()
        still_missing = set(symbols) - set(symbols_in_eval)
        
        if still_missing:
            print(f"   ❌ Still missing: {still_missing}")
            print(f"   Cannot create valid eval environment!")
            return None
    
    # Process with technical indicators
    eval_processed = add_technical_indicators(eval_df)
    
    # Use the SAME processor if provided, or create new one with same config
    if rl_processor is None:
        rl_processor = RLDataProcessor(
            features_to_use=config.DataConfig.FEATURES,
            sequence_length=config.TrainingConfig.SEQUENCE_LENGTH
        )
    
    # Process the eval data
    eval_frames, eval_price_hist, eval_processed_symbols = rl_processor.process(eval_processed)
    
    if eval_frames.size == 0:
        print("⚠️  Warning: Evaluation data processing failed")
        return None
    
    # CRITICAL CHECK: Verify symbols match exactly
    if len(eval_processed_symbols) != len(symbols):
        print(f"\n❌ SYMBOL COUNT MISMATCH DETECTED!")
        print(f"   Expected (from training): {len(symbols)} symbols")
        print(f"   Got (from eval processing): {len(eval_processed_symbols)} symbols")
        print(f"   Expected symbols: {symbols}")
        print(f"   Got symbols: {eval_processed_symbols}")
        
        missing = set(symbols) - set(eval_processed_symbols)
        extra = set(eval_processed_symbols) - set(symbols)
        
        if missing:
            print(f"   Missing from eval: {missing}")
        if extra:
            print(f"   Extra in eval: {extra}")
        
        print(f"\n   ⚠️  This WILL cause training to crash!")
        print(f"   Solution: Use longer eval period or ensure all symbols have eval data")
        return None
    
    # Check symbol order matches
    if eval_processed_symbols != symbols:
        print(f"⚠️  Symbol order mismatch, reordering eval data...")
        
        # Reorder eval data to match training order
        symbol_to_idx = {s: i for i, s in enumerate(eval_processed_symbols)}
        reorder_indices = [symbol_to_idx[s] for s in symbols]
        
        # Reorder market frames (axis 1 is symbols)
        eval_frames = eval_frames[:, reorder_indices, :, :]
        
        # Reorder price history columns
        eval_price_hist = eval_price_hist[symbols]
        
        eval_processed_symbols = symbols
        print(f"   ✅ Reordered to match training symbol order")
    
    print(f"✅ Eval environment validated:")
    print(f"   Symbols: {len(eval_processed_symbols)} (matches training)")
    print(f"   Frames shape: {eval_frames.shape}")
    print(f"   Price history shape: {eval_price_hist.shape}")
    
    # Create environment with validated data
    eval_env = RealisticTradingEnv(
        market_frames=eval_frames,
        price_history=eval_price_hist,
        symbols=eval_processed_symbols,  # Use validated symbols
        initial_balance=config.TrainingConfig.INITIAL_BALANCE, 
        broker_type='alpaca_paper',
        use_margin=False,
        allow_shorting=False,
        mode='training'
    )
    
    return Monitor(eval_env)


def print_symbol_info():
    """Print information about the universal symbol dictionary."""
    symbol_manager = get_symbol_manager()
    stats = symbol_manager.get_stats()
    
    print("\n" + "="*50)
    print("UNIVERSAL SYMBOL DICTIONARY INFO")
    print("="*50)
    print(f"Total symbols registered: {stats['total_symbols']}")
    print(f"Next available ID: {stats['next_id']}")
    
    if stats['symbols']:
        print("\nRegistered symbols:")
        all_symbols = symbol_manager.get_all_symbols()
        for symbol, symbol_id in sorted(all_symbols.items(), key=lambda x: x[1]):
            normalized_id = symbol_manager.normalize_symbol_id(symbol_id)
            print(f"  {symbol:12s} -> ID: {symbol_id:3d} (normalized: {normalized_id:.6f})")
    
    print("="*50 + "\n")

def validate_data(market_frames, price_history):
    """Validate data before training to catch NaN/inf issues early."""
    print("Validating data...")
    validation_passed = True
    
    # Check market frames
    if np.isnan(market_frames).any():
        print("ERROR: NaN values found in market_frames")
        nan_count = np.isnan(market_frames).sum()
        print(f"Total NaN count: {nan_count}")
        validation_passed = False
    
    if np.isinf(market_frames).any():
        print("ERROR: Infinite values found in market_frames")
        inf_count = np.isinf(market_frames).sum()
        print(f"Total infinite count: {inf_count}")
        validation_passed = False
    
    # Check price history
    if price_history.isnull().any().any():
        print("ERROR: NaN values found in price_history")
        nan_counts = price_history.isnull().sum()
        print("NaN counts by symbol:")
        for symbol, count in nan_counts.items():
            if count > 0:
                print(f"  {symbol}: {count}")
        validation_passed = False
    
    if np.isinf(price_history.values).any():
        print("ERROR: Infinite values found in price_history")
        validation_passed = False
    
    if validation_passed:
        print(f"Market frames - Min: {market_frames.min():.6f}, Max: {market_frames.max():.6f}")
        print(f"Price history - Min: {price_history.min().min():.6f}, Max: {price_history.max().max():.6f}")
        print("Data validation passed!")
    else:
        print("Data validation FAILED!")
    
    return validation_passed

# --- Internal Model Creation Helper ---
def _create_model_from_params(env, agent_type, policy_type, params, model_name=None):
    """
    Internal helper to create a model from a dictionary of parameters.
    This is the single source of truth for model instantiation.
    """
    policy_to_use = POLICY_MAP.get(policy_type)
    if not policy_to_use:
        raise ValueError(f"Unknown policy type '{policy_type}'")

    recurrent_policies = ['MlpLstmPolicy', 'RecurrentKANPolicy']
    if policy_type in recurrent_policies:
        AgentClass = AGENT_MAP.get('RecurrentPPO', RecurrentPPO)
        agent_type = 'RecurrentPPO'
    else:
        AgentClass = AGENT_MAP.get(agent_type)

    if not AgentClass:
        raise ValueError(f"Unknown agent type '{agent_type}'")

    # Final model parameters, including tensorboard path if a model_name is provided
    model_params = {
        'policy': policy_to_use,
        'env': env,
        'verbose': 0 if 'trial' in params else 1, # Be verbose for final model, not trials
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        **params  # Unpack learning_rate, policy_kwargs, n_steps, etc.
    }
    
    if model_name:
        model_params['tensorboard_log'] = os.path.join(config.MODELS_DIR, model_name, "tensorboard_logs")

    # Remove the 'trial' key if it exists, as it's not a model parameter
    model_params.pop('trial', None)

    print(f"Creating {agent_type} model with policy {policy_type}.")
    model = AgentClass(**model_params)
    print("Model created successfully!")
    return model

# --- Original Model Creation ---
def create_model_original(env, agent_type='PPO', policy_type='MlpPolicy', model_name=config.MODELS_DIR):
    """Create the RL model using default parameters from config.py."""
    print(f"\n--- Creating {agent_type} model with {policy_type} using default parameters ---")

    # --- Validate agent and policy compatibility ---
    off_policy_agents = ['DDPG', 'SAC', 'TD3']
    recurrent_policies = ['MlpLstmPolicy', 'RecurrentKANPolicy']
    lstm_compatible_agents = ['PPO', 'RecurrentPPO']

    if agent_type in off_policy_agents and policy_type in recurrent_policies:
        raise ValueError(f"ERROR: Off-policy agent '{agent_type}' is not compatible with recurrent policy '{policy_type}'.")
    if policy_type == 'MlpLstmPolicy' and agent_type not in lstm_compatible_agents:
        raise ValueError(f"ERROR: Agent '{agent_type}' does not support MlpLstmPolicy.")

    # --- Build the default params dictionary based on config ---
    params = {}
    policy_to_use_class = POLICY_MAP[policy_type]
    
    # Define policy_kwargs based on the chosen policy
    if policy_to_use_class == CustomTransformerPolicy:
        params['policy_kwargs'] = {
            "d_model": config.TrainingConfig.TransformerConfig.D_MODEL,
            "n_head": config.TrainingConfig.TransformerConfig.N_HEAD,
            "n_layers": config.TrainingConfig.TransformerConfig.NUM_ENCODER_LAYERS,
            "dropout": config.TrainingConfig.TransformerConfig.DROPOUT,
            "net_arch": dict(pi=[256, 128], vf=[256, 128])
        }
    elif policy_to_use_class in [CustomKANPolicy, RecurrentKANPolicy]:
        params['policy_kwargs'] = {"kan_arch": config.TrainingConfig.KAN_ARCHITECTURE}
    else: # Standard MlpPolicy or MlpLstmPolicy
        policy_kwargs = dict(features_extractor_class=CombinedExtractor)
        if policy_type == 'MlpLstmPolicy':
            policy_kwargs['net_arch'] = dict(pi=[256, 256 * 2, 256 * 2, 256, 128], vf=[256, 256, 256 * 2, 256, 256, 128])
            policy_kwargs['lstm_hidden_size'] = 256
        else:
            policy_kwargs['net_arch'] = dict(pi=[256, 128], vf=[256, 128])
        params['policy_kwargs'] = policy_kwargs

    # Define agent-specific parameters
    if agent_type in off_policy_agents:
        params.update({
            'buffer_size': config.OffPolicyConfig.BUFFER_SIZE,
            'learning_starts': config.OffPolicyConfig.LEARNING_STARTS,
            'batch_size': config.OffPolicyConfig.BATCH_SIZE,
            'tau': config.OffPolicyConfig.TAU
        })
    else: # On-policy agents
        if policy_type in ['CustomKANPolicy', 'RecurrentKANPolicy']:
            params['n_steps'] = getattr(config.TrainingConfig, 'KAN_N_STEPS', 1024)
            params['batch_size'] = getattr(config.TrainingConfig, 'KAN_BATCH_SIZE', 32)
        else:
            params['n_steps'] = 2048
            
    # Use the unified creator function
    return _create_model_from_params(env, agent_type, policy_type, params, model_name)

# --- Optimization Helpers ---
def suggest_hyperparameters(trial, agent_type, policy_type):
    """Suggests a structured dictionary of hyperparameters for all agent and policy types."""
    params = {'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)}
    policy_kwargs = {}

    # 1. Policy-Specific Architecture
    if policy_type == 'TransformerPolicy':
        n_head = trial.suggest_categorical('n_head', [4, 8, 14])
        d_model_k = trial.suggest_categorical('d_model_k', [20, 40, 60])
        policy_kwargs = {
            "d_model": n_head * d_model_k, "n_head": n_head,
            "n_layers": trial.suggest_int('n_layers_transformer', 1, 6),
            "dropout": trial.suggest_float('dropout', 0.05, 0.2),
            "net_arch": dict(pi=[256, 128], vf=[256, 128])

        }
    elif policy_type in ['CustomKANPolicy', 'RecurrentKANPolicy']:
        n_kan_layers = trial.suggest_int('n_kan_layers', 1, 3)
        kan_arch = [trial.suggest_categorical(f'kan_layer_{i}', [8, 16, 32, 64]) for i in range(n_kan_layers)]
        policy_kwargs = {"kan_arch": kan_arch}
    else: # MlpPolicy / MlpLstmPolicy
        policy_kwargs['features_extractor_class'] = CombinedExtractor
        n_layers = trial.suggest_int('n_layers_mlp', 1, 6)
        layer_size = trial.suggest_categorical('layer_size', [64, 128, 256, 512])
        layers = [layer_size] * n_layers
        activation_fn = trial.suggest_categorical('activation_fn', ['tanh', 'relu', 'elu'])
        policy_kwargs['net_arch'] = dict(pi=layers, vf=layers)
        policy_kwargs['activation_fn'] = {'tanh': torch.nn.Tanh, 'relu': torch.nn.ReLU, 'elu': torch.nn.ELU}[activation_fn]
        if policy_type == 'MlpLstmPolicy':
            policy_kwargs['lstm_hidden_size'] = trial.suggest_categorical('lstm_hidden_size', [128, 256])

    params['policy_kwargs'] = policy_kwargs

    # 2. Agent-Specific Parameters
    if agent_type in ['PPO', 'RecurrentPPO']:
        params.update({
            'n_steps': trial.suggest_categorical('n_steps', [512, 1024, 2048, 4096]),
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128, 256]),
            'n_epochs': trial.suggest_int('n_epochs', 5, 20),
            'gamma': trial.suggest_float('gamma', 0.9, 0.9999),
            'gae_lambda': trial.suggest_float('gae_lambda', 0.8, 0.99),
            'clip_range': trial.suggest_float('clip_range', 0.1, 0.4),
            'ent_coef': trial.suggest_float('ent_coef', 1e-8, 1e-1, log=True),
            'vf_coef': trial.suggest_float('vf_coef', 0.2, 0.8)
        })
    elif agent_type == 'A2C':
        params.update({
            'n_steps': trial.suggest_categorical('n_steps', [8, 16, 32, 64]),
            'gamma': trial.suggest_float('gamma', 0.9, 0.999),
            'gae_lambda': trial.suggest_float('gae_lambda', 0.8, 0.99),
            'ent_coef': trial.suggest_float('ent_coef', 1e-8, 1e-1, log=True),
            'vf_coef': trial.suggest_float('vf_coef', 0.2, 0.8)
        })
    elif agent_type in ['SAC', 'TD3', 'DDPG']:
        params.update({
            'buffer_size': trial.suggest_categorical('buffer_size', [int(1e5), int(5e5), int(1e6)]),
            'batch_size': trial.suggest_categorical('batch_size', [128, 256, 512, 1024]),
            'gamma': trial.suggest_float('gamma', 0.95, 0.9999),
            'tau': trial.suggest_float('tau', 0.005, 0.02),
            'train_freq': trial.suggest_categorical('train_freq', [1, 4, 8, 16]),
            'gradient_steps': trial.suggest_categorical('gradient_steps', [1, 4, 8, 16]),
            'learning_starts': trial.suggest_categorical('learning_starts', [1000, 5000, 10000])
        })
        if agent_type == 'SAC':
            params['ent_coef'] = trial.suggest_categorical('ent_coef_sac', ['auto', 0.001, 0.01, 0.1])
        if agent_type == 'TD3':
            params['policy_delay'] = trial.suggest_categorical('policy_delay', [1, 2, 4])
            
    return params

def generate_config_identifier(env, agent_type, policy_type):
    """Generate unique identifier for this optimization configuration"""
    
    # Extract key environment characteristics
    try:
        # Try to get sequence length and symbol count from environment
        sequence_length = config.TrainingConfig.SEQUENCE_LENGTH
        symbol_count = config.DataConfig.SYMBOL_COUNT
        
        # Get observation and action space info
        obs_shape = env.observation_space.shape if hasattr(env.observation_space, 'shape') else 'dict'
        if hasattr(env.action_space, 'n'):
            action_dim = env.action_space.n
        elif hasattr(env.action_space, 'shape'):
            action_dim = env.action_space.shape[0]
        else:
            action_dim = 'unknown'
            
    except Exception:
        sequence_length = 'unknown'
        symbol_count = 'unknown'
        obs_shape = 'unknown'
        action_dim = 'unknown'
    
    config_id = f"{agent_type}_{policy_type}_seq{sequence_length}_syms{symbol_count}_obs{obs_shape}_act{action_dim}"
    return config_id

def load_previous_study(config_id):
    """Load previous study with all trials if it exists"""
    
    save_path = os.path.join(config.MODELS_DIR, f"study_{config_id}.pkl")
    
    if os.path.exists(save_path):
        try:
            with open(save_path, 'rb') as f:
                study_data = pickle.load(f)
            
            # Return the complete study object for incremental optimization
            if 'study' in study_data:
                return study_data['study']
            else:
                print(f"⚠️  Old format study found for {config_id}. Will start fresh.")
                return None
                
        except Exception as e:
            print(f"⚠️  Error loading study for {config_id}: {e}")
            print("Will start fresh optimization...")
            return None
    
    return None


def quick_evaluate_model(model, env, n_episodes=3):
    """Quick evaluation of model performance"""
    
    rewards = []
    
    for _ in range(n_episodes):
        obs, _ = env.reset()
        total_reward = 0
        done = False
        steps = 0
        max_steps = 1000  # Prevent infinite episodes
        
        while not done and steps < max_steps:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            steps += 1
        
        rewards.append(total_reward)
    
    return np.mean(rewards)


def continue_model_training(agent, data_df, model_name, symbols, optimized_params=None):
    """
    Continues training an existing agent on a new DataFrame of data.
    """
    print("\n" + "="*60)
    print("STARTING CONTINUOUS TRAINING (RETRAINING) PIPELINE")
    print("="*60)

    print("--- Retraining Step 1: Processing all available data ---")
    if data_df.empty:
        print("ERROR: Data for retraining is empty. Aborting.")
        return agent

    processed_df = add_technical_indicators(data_df)
    rl_processor = RLDataProcessor(
        features_to_use=config.DataConfig.FEATURES,
        sequence_length=config.TrainingConfig.SEQUENCE_LENGTH
    )
    market_frames, price_history, processed_symbols = rl_processor.process(processed_df)

    if market_frames.size == 0:
        print("ERROR: Data processing for retraining resulted in empty frames. Aborting.")
        return agent
    
    print("\n--- Retraining Step 2: Creating new environment from updated data ---")
    retrain_env =  RealisticTradingEnv(
            market_frames=market_frames,
            price_history=price_history,
            symbols=symbols,
            initial_balance=config.TrainingConfig.INITIAL_BALANCE, #100000,
            broker_type='alpaca_paper',
            use_margin=False,
            allow_shorting=False,
            mode='training'
        )
    retrain_env = Monitor(retrain_env)
    
    # Extract training-specific parameters if available
    train_kwargs = {}
    if optimized_params:
        # Add any training-specific parameters that should be passed to learn()
        if 'callback_kwargs' in optimized_params:
            train_kwargs.update(optimized_params['callback_kwargs'])
    
    print(f"\n--- Retraining Step 3: Continuing training for {config.RetrainingConfig.RETRAIN_TIMESTEPS} timesteps ---")
    agent.set_env(retrain_env)
    agent.learn(
        total_timesteps=config.RetrainingConfig.RETRAIN_TIMESTEPS,
        reset_num_timesteps=False,
        progress_bar=True,
        **train_kwargs  # Add any additional optimized training parameters
    )
    
    print(f"\n--- Retraining Step 4: Saving updated model ---")
    model_path = os.path.join(config.MODELS_DIR, f"{model_name}", f"{model_name}.zip")
    agent.save(model_path)
    print(f"Retrained model saved to: {model_path}")
    
    print("\n" + "="*60)
    print("RETRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)

    return agent

def train_model(model, eval_env=None, total_timesteps=None, optimized_params=None):
    """Train the RL model with proper callbacks."""
    if total_timesteps is None:
        total_timesteps = config.TrainingConfig.TOTAL_TIMESTEPS
    
    print(f"\n--- Step 4: Training model for {total_timesteps} timesteps ---")
    
    
    callbacks = []
    
    # Add evaluation callback if eval_env is provided
    if eval_env is not None:
        eval_freq=config.EvaluationConfig.EVAL_FREQ
        if optimized_params and 'eval_freq' in optimized_params:
            eval_freq = optimized_params['eval_freq']
            
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path= config.MODELS_DIR, #os.path.join(config.MODELS_DIR),
            log_path=config.MODELS_DIR,
            eval_freq=eval_freq,
            deterministic=True,
            render=False,
            n_eval_episodes=config.EvaluationConfig.EVAL_EPISODES,
            callback_on_new_best=StopTrainingOnNoModelImprovement(
                max_no_improvement_evals=config.TrainingConfig.EARLY_STOPPING_PATIENCE,
                min_evals=5,
                verbose=1
            )
        )
        callbacks.append(eval_callback)
    
    # Extract training-specific parameters if available
    train_kwargs = {}
    if optimized_params:
        # Add any training-specific parameters that should be passed to learn()
        if 'callback_kwargs' in optimized_params:
            train_kwargs.update(optimized_params['callback_kwargs'])
    
    # Train the model
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks if callbacks else None,
        progress_bar=True,
        **train_kwargs  # Add any additional optimized training parameters
    )
    
    print("Training completed!")
    return model

def evaluate_model(model, eval_env, n_episodes=10):
    """Evaluate the trained model."""
    print(f"\n--- Step 5: Evaluating model over {n_episodes} episodes ---")
    
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(n_episodes):
        obs, info = eval_env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            episode_reward += reward
            episode_length += 1
            done = terminated or truncated
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, Length = {episode_length}")
    
    avg_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    avg_length = np.mean(episode_lengths)
    
    print(f"\nEvaluation Results:")
    print(f"Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
    print(f"Average Episode Length: {avg_length:.1f}")
    
    return {
        'avg_reward': avg_reward,
        'std_reward': std_reward,
        'avg_length': avg_length,
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths
    }

def save_model_and_results(model, eval_results, symbols, model_name=None):
    """Save the trained model and evaluation results."""
    if model_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"rl_model_{timestamp}"
    
    print(f"\n--- Step 6: Saving model and results as '{model_name}' ---")
    
    # Save the model
    model_path = os.path.join(config.MODELS_DIR, f"{model_name}", f"{model_name}.zip")
    model.save(model_path)
    print(f"Model saved to: {model_path}")
    
    # Save evaluation results and metadata
    results_data = {
        'eval_results': eval_results,
        'symbols': list(symbols),
        'model_name': model_name,
        'config': {
            'shuffle_assets': config.TrainingConfig.SHUFFLE_ASSETS,
            'initial_balance': config.TrainingConfig.INITIAL_BALANCE,
            'transaction_fee': config.TrainingConfig.TRANSACTION_FEE_PERCENT,
            'features': config.DataConfig.FEATURES,
            'sequence_length': config.TrainingConfig.SEQUENCE_LENGTH,
        },
        'timestamp': datetime.now().isoformat()
    }
    
    results_path = os.path.join(config.MODELS_DIR, f"{model_name}", "results.pkl")
    with open(results_path, 'wb') as f:
        pickle.dump(results_data, f)
    print(f"Results saved to: {results_path}")
    
    return model_path, results_path

def run_complete_training_pipeline(agent_type='PPO', policy_type='MlpPolicy',
                                   use_best: bool = False, optimize: bool = True, n_trails = 50):
    """Run the complete training pipeline from data to trained model."""
    print("="*60)
    print("STARTING COMPLETE RL TRAINING PIPELINE")
    print("="*60)
    
    # Step 1: Data Preparation
    print("--- Step 1: Data Fetching and Processing ---")
    data_manager = DataManager()
    symbol_manager = get_symbol_manager()
    
    if config.DataConfig.SYMBOL_MODE == 'dynamic':
        symbols = list(symbol_manager.get_all_symbols())[config.DataConfig.SYMBOL_OFFSET : config.DataConfig.SYMBOL_OFFSET + config.DataConfig.SYMBOL_COUNT]
        if len(symbols) <= 0 or len(symbols) < config.DataConfig.SYMBOL_COUNT:
            symbols.append(data_manager.discover_symbols(top_n=config.DataConfig.SYMBOL_COUNT - len(symbols), source='alpaca'))
    else:
        symbols = config.DataConfig.SYMBOLS_TO_TRADE
   
    # Fetch and process training data
    raw_df = data_manager.get_market_data(
        symbols,
        config.DataConfig.TIMEFRAME,
        config.DataConfig.START_DATE_TRAIN,
        config.DataConfig.END_DATE_TRAIN
    )
    if raw_df.empty:
        raise ValueError("Failed to fetch market data.")
        
    processed_df = add_technical_indicators(raw_df)
    
    # Create the RL data processor
    rl_processor = RLDataProcessor(
        features_to_use=config.DataConfig.FEATURES,
        sequence_length=config.TrainingConfig.SEQUENCE_LENGTH
    )
    
    market_frames, price_history, processed_symbols = rl_processor.process(processed_df)
    
    if market_frames.size == 0:
        raise ValueError("Data processing resulted in empty frames.")
    
    # *** FIX: Update SYMBOL_COUNT to match actual processed symbols ***
    actual_symbol_count = len(processed_symbols)
    if actual_symbol_count < config.DataConfig.SYMBOL_COUNT:
        print(f"\n⚠️  IMPORTANT: Requested {config.DataConfig.SYMBOL_COUNT} symbols, "
            f"but {actual_symbol_count} symbols have sufficient data.")
        print(f"   Updating environment to use {actual_symbol_count} symbols: {processed_symbols}")
    
    # Validate data
    if not validate_data(market_frames, price_history):
        raise ValueError("Data validation failed.")
    
    # Step 2: Environment Creation with ACTUAL symbol count
    print(f"\n--- Step 2: Setting up Training Environment ({actual_symbol_count} symbols) ---")
    
    # Training environment with actual symbols
    train_env = RealisticTradingEnv(
        market_frames=market_frames,
        price_history=price_history,
        symbols=processed_symbols,  # Use actual processed symbols
        initial_balance=config.TrainingConfig.INITIAL_BALANCE, #100000,
        broker_type='alpaca_paper',
        use_margin=False,
        allow_shorting=False,
        mode='training'
    )
    train_env = Monitor(train_env)
    
    # Evaluation environment
    eval_env = None
    if hasattr(config, 'EvaluationConfig') and config.EvaluationConfig.FAST_EVAL:
        eval_env = create_optimized_eval_env(processed_symbols, config.EvaluationConfig.EVAL_DAYS, rl_processor=rl_processor)
    
    if eval_env is None:
        print("Creating full evaluation environment...")
        eval_df = data_manager.get_market_data(
            processed_symbols, config.DataConfig.TIMEFRAME, 
            config.DataConfig.EVAL_START_DATE, config.DataConfig.EVAL_END_DATE
        )
        eval_processed = add_technical_indicators(eval_df)
        eval_frames, eval_price_hist, _ = rl_processor.process(eval_processed)
        
        eval_env = RealisticTradingEnv(
            market_frames=eval_frames,
            price_history=eval_price_hist,
            symbols=processed_symbols,  # Use same symbols
            initial_balance=config.TrainingConfig.INITIAL_BALANCE, #100000,
            broker_type='alpaca_paper',
            use_margin=False,
            allow_shorting=False,
            mode='training'
        )
        eval_env = Monitor(eval_env)
    
    # Steps 3-6: Model Creation, Training, Evaluation, and Saving
    model_name = f'{agent_type}_{policy_type}_{actual_symbol_count}syms_{config.TrainingConfig.SEQUENCE_LENGTH}seq'
    
    model, optimized_params = create_model_with_auto_optimization(
        env=train_env,
        agent_type=agent_type,
        symbols=processed_symbols,  # Pass actual symbols
        policy_type=policy_type,
        model_name=model_name,
        optimize=optimize,
        n_trials=n_trails,
        use_best_cached=use_best,
    )
    
    # Handle case where optimization failed completely
    if model is None:
        print("\n⚠️  WARNING: Optimization failed. Creating model with default parameters...")
        model = create_model_original(
            env=train_env,
            agent_type=agent_type,
            policy_type=policy_type,
            model_name=model_name
        )
    
    model = train_model(model, eval_env, optimized_params=optimized_params)
    eval_results = evaluate_model(model, eval_env)
    model_path, results_path = save_model_and_results(
        model, eval_results, processed_symbols, model_name
    )
    
    print("\n" + "="*60)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"Model saved at: {model_path}")
    print(f"Results saved at: {results_path}")
    print(f"Final evaluation score: {eval_results['avg_reward']:.2f} ± {eval_results['std_reward']:.2f}")
    
    if optimized_params:
        params_path = os.path.join(config.MODELS_DIR, f"{model_name}", "optimized_params.pkl")
        with open(params_path, 'wb') as f:
            pickle.dump(optimized_params, f)
        print(f"Optimized parameters saved at: {params_path}")
    
    return model, eval_results, model_path


# ============================================================================
# FIX 2: Handle failed optimization studies gracefully
# ============================================================================

def save_complete_study(study, config_id):
    """
    Save complete study with all trials for future incremental optimization.
    
    FIX: Handle case where no trials completed successfully
    """
    
    save_path = os.path.join(config.MODELS_DIR, f"study_{config_id}.pkl")
    
    # Check if any trials completed
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    
    if not completed_trials:
        print(f"\n⚠️  WARNING: No trials completed successfully for {config_id}")
        print(f"   Study has {len(study.trials)} trials, but all failed or were pruned")
        
        study_data = {
            'study': study,
            'config_id': config_id,
            'best_params': None,  # No best params available
            'best_score': None,
            'total_trials': len(study.trials),
            'completed_trials': 0,
            'timestamp': datetime.now().isoformat(),
            'all_trials': [(trial.params, trial.value, trial.state) for trial in study.trials],
            'status': 'ALL_FAILED'
        }
        
        print(f"   Saving failed study for debugging: {save_path}")
    else:
        # Normal case - some trials completed
        study_data = {
            'study': study,
            'config_id': config_id,
            'best_params': study.best_params,
            'best_score': study.best_value,
            'total_trials': len(study.trials),
            'completed_trials': len(completed_trials),
            'timestamp': datetime.now().isoformat(),
            'all_trials': [(trial.params, trial.value, trial.state) for trial in study.trials],
            'status': 'SUCCESS'
        }
        
        print(f"✅ Saved {len(completed_trials)} completed trials")
    
    with open(save_path, 'wb') as f:
        pickle.dump(study_data, f)
    
    print(f"Complete study saved to: {save_path}")


def create_model_with_auto_optimization(
    env, agent_type, policy_type, symbols,
    model_name=None, optimize=True, n_trials=50, use_best_cached=False
):
    """
    Main function to create a model, with an option to run/resume hyperparameter optimization.
    
    FIX: Return None if all trials fail, allowing fallback to default params
    """

    config_id = generate_config_identifier(env, agent_type, policy_type)
    study = load_previous_study(config_id)

    # Mode 1: Use best cached results if requested
    if use_best_cached:
        print(f"--- Mode: Load Best Cached Model for {agent_type}/{policy_type} ---")
        
        if study and hasattr(study, 'best_trial') and study.best_trial:
            print(f"🎯 Found cached study. Best score: {study.best_value:.4f}")
            best_structured_params = study.best_trial.user_attrs["structured_params"]
            return _create_model_from_params(env, agent_type, policy_type, best_structured_params, model_name), best_structured_params
        else:
            print(f"⚠️ No cached results found for '{config_id}'. Cannot create model.")
            print("   Please run optimization for this configuration first by setting 'use_best_cached=False'.")
            return None, None

    if not optimize:
        print("Optimization disabled. Creating model with default parameters.")
        return create_model_original(
            env=env,
            agent_type=agent_type,
            policy_type=policy_type,
            model_name=model_name
        ), None

    if study is None:
        print(f"🚀 Starting fresh hyperparameter optimization for {agent_type} ({policy_type})...")
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
        study = optuna.create_study(direction='maximize', pruner=pruner)
    else:
        print(f"🔄 Continuing hyperparameter optimization for {agent_type} ({policy_type})...")

    # Create a dedicated, smaller environment for fast evaluation during trials
    eval_env_for_trials = create_optimized_eval_env(symbols, eval_days=15)

    def objective(trial):
        # 1. Suggest a full set of structured hyperparameters
        structured_params = suggest_hyperparameters(trial, agent_type, policy_type)
        trial.set_user_attr("structured_params", structured_params)

        try:
            # 2. Create the model for this trial
            model = _create_model_from_params(env, agent_type, policy_type, structured_params)
            
            # 3. Setup pruning callback
            eval_callback = EvalCallback(
                eval_env_for_trials,
                n_eval_episodes=2,
                eval_freq=5000,
                log_path=None,
                best_model_save_path=None,
                deterministic=True,
                render=False
            )
            
            # 4. Train and evaluate
            model.learn(total_timesteps=20000, callback=eval_callback, progress_bar=False)
            mean_reward = quick_evaluate_model(model, eval_env_for_trials, n_episodes=3)
            
            # Report final score to Optuna
            trial.report(mean_reward, step=1)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        except optuna.exceptions.TrialPruned:
            raise  # Re-raise pruned exception
        except Exception as e:
            print(f"❌ Trial failed with error: {type(e).__name__}: {e}")
            raise optuna.exceptions.TrialPruned()
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return mean_reward

    try:
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    except KeyboardInterrupt:
        print("\n⚠️  Optimization interrupted by user")
    except Exception as e:
        print(f"⚠️  Optimization stopped unexpectedly: {e}")
    finally:
        # Always save study, even if all trials failed
        save_complete_study(study, config_id)

    # Check if any trials completed successfully
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    
    if not completed_trials:
        print("\n❌ ALL TRIALS FAILED - No successful optimization")
        print("   Possible causes:")
        print("   1. Observation shape mismatch (check environment setup)")
        print("   2. Invalid hyperparameter combinations")
        print("   3. Memory/GPU issues")
        print("\n   Returning None - caller should use default parameters")
        return None, None

    # At least some trials succeeded
    print(f"\n✅ Optimization completed! Best score: {study.best_value:.4f}")
    print(f"   {len(completed_trials)}/{len(study.trials)} trials completed successfully")
    
    best_structured_params = study.best_trial.user_attrs["structured_params"]
    print("Creating final model with optimized parameters...")
    return _create_model_from_params(env, agent_type, policy_type, best_structured_params, model_name), best_structured_params


# ============================================================================
# FIX 3: Better error handling in objective function
# ============================================================================

def create_objective_with_better_error_handling(env, agent_type, policy_type, eval_env_for_trials):
    """
    Returns an objective function with comprehensive error handling
    """
    
    def objective(trial):
        structured_params = suggest_hyperparameters(trial, agent_type, policy_type)
        trial.set_user_attr("structured_params", structured_params)
        
        model = None
        try:
            # Create model
            model = _create_model_from_params(env, agent_type, policy_type, structured_params)
            
            # Setup callback
            eval_callback = EvalCallback(
                eval_env_for_trials,
                n_eval_episodes=2,
                eval_freq=5000,
                log_path=None,
                best_model_save_path=None,
                deterministic=True,
                render=False
            )
            
            # Train
            model.learn(total_timesteps=20000, callback=eval_callback, progress_bar=False)
            
            # Evaluate
            mean_reward = quick_evaluate_model(model, eval_env_for_trials, n_episodes=3)
            
            # Report and check pruning
            trial.report(mean_reward, step=1)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
            
            return mean_reward
            
        except optuna.exceptions.TrialPruned:
            # This is expected, re-raise
            raise
            
        except AssertionError as e:
            # Common Stable-Baselines3 errors
            error_msg = str(e)
            if "observation shape" in error_msg.lower():
                print(f"\n❌ Observation shape mismatch: {error_msg}")
                print(f"   Environment observation space: {env.observation_space}")
                print(f"   This suggests the model and environment are incompatible")
            else:
                print(f"\n❌ Assertion error: {error_msg}")
            raise optuna.exceptions.TrialPruned()
            
        except ValueError as e:
            # Invalid parameter combinations
            print(f"\n❌ Invalid parameters: {e}")
            raise optuna.exceptions.TrialPruned()
            
        except RuntimeError as e:
            # GPU/memory errors
            error_msg = str(e)
            if "out of memory" in error_msg.lower():
                print(f"\n❌ GPU out of memory - try reducing batch_size or n_steps")
            else:
                print(f"\n❌ Runtime error: {error_msg}")
            raise optuna.exceptions.TrialPruned()
            
        except Exception as e:
            # Catch-all for unexpected errors
            print(f"\n❌ Unexpected error in trial: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            raise optuna.exceptions.TrialPruned()
            
        finally:
            # Always cleanup
            if model is not None:
                del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    return objective


# ============================================================================
# FIX 4: Add diagnostic function to debug environment issues
# ============================================================================

def diagnose_environment_issues(env, policy_type):
    """
    Diagnose common environment/model compatibility issues
    """
    print("\n" + "="*60)
    print("ENVIRONMENT DIAGNOSTICS")
    print("="*60)
    
    # Check observation space
    obs_space = env.observation_space
    print(f"\nObservation Space: {obs_space}")
    
    # if isinstance(obs_space, spaces.Dict):
    #     print("  Type: Dict")
    #     for key, space in obs_space.spaces.items():
    #         print(f"    {key}: {space.shape if hasattr(space, 'shape') else space}")
    # elif hasattr(obs_space, 'shape'):
    #     print(f"  Shape: {obs_space.shape}")
    
    # Check action space
    action_space = env.action_space
    print(f"\nAction Space: {action_space}")
    if hasattr(action_space, 'shape'):
        print(f"  Shape: {action_space.shape}")
    elif hasattr(action_space, 'n'):
        print(f"  Discrete actions: {action_space.n}")
    
    # Test observation
    print("\nTesting environment reset...")
    try:
        obs, info = env.reset()
        print("  ✅ Reset successful")
        
        if isinstance(obs, dict):
            print("  Observation structure:")
            for key, value in obs.items():
                if isinstance(value, np.ndarray):
                    print(f"    {key}: shape {value.shape}, dtype {value.dtype}")
        elif isinstance(obs, np.ndarray):
            print(f"  Observation: shape {obs.shape}, dtype {obs.dtype}")
        
        # Test step
        print("\nTesting environment step...")
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print("  ✅ Step successful")
        print(f"  Reward: {reward}")
        
    except Exception as e:
        print(f"  ❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    # Check policy compatibility
    print(f"\nPolicy Type: {policy_type}")
    print(f"  Recommended for Dict obs space: MultiInputPolicy")
    print(f"  Recommended for Box obs space: MlpPolicy or CustomKANPolicy")
    
    print("="*60 + "\n")


if __name__ == '__main__':
    # Setup directories
    config.setup_directories()

    # Run the complete pipeline
    try:
        model, results, model_path = run_complete_training_pipeline(
            agent_type=getattr(config.TrainingConfig, 'AGENT_TYPE', 'PPO'),
            policy_type=getattr(config.TrainingConfig, 'POLICY_TYPE', 'MlpPolicy'),
            n_trails=3,
            use_best=False,
            
        )
        print("Training completed successfully!")
    except Exception as e:
        print(f"Training failed with error: {e}")
        import traceback
        traceback.print_exc()

