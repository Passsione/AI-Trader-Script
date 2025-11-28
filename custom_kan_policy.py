# custom_kan_policy.py
"""
Defines a custom policy and feature extractor for Stable Baselines 3
to integrate Kolmogorov-Arnold Networks (KANs).
FIXED VERSION - Addresses memory issues and training stalling problems.
"""
from typing import Dict, List, Tuple, Type, Union

import gymnasium as gym
import torch
from torch import nn
import numpy as np

from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy

# Ensure you have installed pykan: pip install pykan
try:
    from kan import KAN
    KAN_AVAILABLE = True
except ImportError:
    print("Warning: pykan not installed. KAN functionality will be disabled.")
    KAN_AVAILABLE = False

class KANFeatureExtractor(BaseFeaturesExtractor):
    """
    A memory-efficient custom feature extractor that uses a smaller KAN for the 'market' observation
    and a simple flattening for the 'portfolio' observation.
    
    :param observation_space: The observation space of the environment.
    :param kan_hidden_layers: The architecture of the KAN network.
    """
    def __init__(self, observation_space: gym.spaces.Dict, kan_hidden_layers: List[int]):
        if not KAN_AVAILABLE:
            raise ImportError("pykan is required for KANFeatureExtractor. Please install with: pip install pykan")
        
        # Calculate the size of the output features
        kan_output_dim = kan_hidden_layers[-1]
        portfolio_dim = gym.spaces.utils.flatdim(observation_space["portfolio"])
        features_dim = kan_output_dim + portfolio_dim
        
        super().__init__(observation_space, features_dim)

        # Get the shape of market observation to calculate input dimension
        market_shape = observation_space["market"].shape
        market_input_dim = np.prod(market_shape)  # Flatten all dimensions
        
        # MEMORY OPTIMIZATION: Reduce input dimension using a compression layer
        # This dramatically reduces KAN memory requirements
        self.compression_dim = min(64, market_input_dim // 4)  # Compress to 1/4 or max 64
        self.market_compressor = nn.Sequential(
            nn.Linear(market_input_dim, self.compression_dim),
            nn.ReLU(),
            nn.Dropout(0.1)  # Add dropout for regularization
        )
        
        print(f"Market observation shape: {market_shape}")
        print(f"Market input dimension: {market_input_dim}")
        print(f"Compressed dimension for KAN: {self.compression_dim}")
        print(f"Portfolio dimension: {portfolio_dim}")
        print(f"Total output features: {features_dim}")

        # Define the KAN for the compressed market data with smaller, more efficient architecture
        kan_arch = [self.compression_dim] + kan_hidden_layers
        print(f"KAN architecture: {kan_arch}")
        
        try:
            # Initialize KAN with memory-efficient parameters
            self.kan_network = KAN(
                width=kan_arch,
                grid=2,  # Smaller grid for less memory usage (was 3)
                k=2,     # Lower spline order for efficiency (was 3)
                seed=42,
                device='cuda' if torch.cuda.is_available() else 'cpu',
                grid_eps=0.02,  # Slightly larger epsilon for numerical stability
                grid_range=[-1, 1],  # Constrain range
            )
            
            # Perform a smaller dummy forward pass
            dummy_input = torch.randn(2, self.compression_dim)  # Smaller batch size
            if torch.cuda.is_available():
                dummy_input = dummy_input.cuda()
            
            with torch.no_grad():
                _ = self.kan_network(dummy_input)
            
            print("KAN network initialized successfully")
            
        except Exception as e:
            print(f"Error initializing KAN: {e}")
            print("Falling back to efficient MLP for market processing")
            # More efficient fallback MLP
            self.kan_network = nn.Sequential(
                nn.Linear(self.compression_dim, kan_hidden_layers[0]),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(kan_hidden_layers[0], kan_hidden_layers[-1])
            )
            self.use_kan = False
        else:
            self.use_kan = True

        # Flatten layer for portfolio data
        self.flatten = nn.Flatten()
        
        # Store dimensions for debugging
        self.market_input_dim = market_input_dim
        self.portfolio_dim = portfolio_dim
        self._debug_counter = 0

    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Memory-efficient forward pass of the feature extractor.
        
        :param observations: The dictionary observation from the environment.
        :return: The extracted and combined features.
        """
        batch_size = observations["market"].shape[0]
        
        # Process 'market' data with memory optimization
        market_data_flat = self.flatten(observations["market"])
        
        # Handle dimension mismatch more efficiently
        if market_data_flat.shape[1] != self.market_input_dim:
            if self._debug_counter <= 5:
                print(f"Warning: Market data dimension mismatch. Expected {self.market_input_dim}, got {market_data_flat.shape[1]}")
            
            # Truncate or pad efficiently
            if market_data_flat.shape[1] > self.market_input_dim:
                market_data_flat = market_data_flat[:, :self.market_input_dim]
            else:
                # Use zeros for padding (more memory efficient than concatenation)
                padded_data = torch.zeros(batch_size, self.market_input_dim, 
                                        device=market_data_flat.device, dtype=market_data_flat.dtype)
                padded_data[:, :market_data_flat.shape[1]] = market_data_flat
                market_data_flat = padded_data
        
        try:
            # Compress market data first to reduce KAN memory requirements
            compressed_market = self.market_compressor(market_data_flat)
            
            # Process through KAN with compressed input
            if self.use_kan:
                # --- ADD THIS BLOCK FOR ROBUSTNESS ---
                # Explicitly set KAN to eval mode if the policy is not training
                if not self.training:
                    self.kan_network.eval()
                # --- END OF ADDED BLOCK ---
                
                # Clear cache periodically to prevent memory buildup
                if self._debug_counter % 100 == 0:
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                
                kan_features = self.kan_network(compressed_market)
            else:
                kan_features = self.kan_network(compressed_market)
                
        except Exception as e:
            if self._debug_counter <= 5:
                print(f"Error in KAN forward pass: {e}")
                print(f"Input shape: {market_data_flat.shape}")
                print(f"Compressed shape: {compressed_market.shape}")
            
            # Efficient fallback
            if not hasattr(self, '_fallback_linear'):
                output_dim = kan_features.shape[1] if 'kan_features' in locals() else self.kan_network.width[-1]
                self._fallback_linear = nn.Linear(self.compression_dim, output_dim).to(market_data_flat.device)
            
            compressed_market = self.market_compressor(market_data_flat)
            kan_features = self._fallback_linear(compressed_market)

        # Process 'portfolio' data efficiently
        portfolio_features = self.flatten(observations["portfolio"])
        
        # Handle portfolio dimension mismatch
        if portfolio_features.shape[1] != self.portfolio_dim:
            if self._debug_counter <= 5:
                print(f"Warning: Portfolio dimension mismatch. Expected {self.portfolio_dim}, got {portfolio_features.shape[1]}")
            
            if portfolio_features.shape[1] > self.portfolio_dim:
                portfolio_features = portfolio_features[:, :self.portfolio_dim]
            else:
                padded_portfolio = torch.zeros(batch_size, self.portfolio_dim, 
                                             device=portfolio_features.device, dtype=portfolio_features.dtype)
                padded_portfolio[:, :portfolio_features.shape[1]] = portfolio_features
                portfolio_features = padded_portfolio

        # Concatenate features efficiently
        combined_features = torch.cat([kan_features, portfolio_features], dim=1)
        
        return combined_features


class CustomKANPolicy(ActorCriticPolicy):
    """
    A memory-efficient actor-critic policy that uses our custom KANFeatureExtractor.
    """
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        lr_schedule,
        net_arch: List[Union[int, Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.Tanh,
        kan_arch: List[int] = [32, 16], # Smaller default KAN architecture for memory efficiency
        *args,
        **kwargs,
    ):
        if not KAN_AVAILABLE:
            raise ImportError("pykan is required for CustomKANPolicy. Please install with: pip install pykan")
        
        # Validate observation space
        if not isinstance(observation_space, gym.spaces.Dict):
            raise ValueError("CustomKANPolicy requires a Dict observation space with 'market' and 'portfolio' keys")
        
        required_keys = ['market', 'portfolio']
        for key in required_keys:
            if key not in observation_space.spaces:
                raise ValueError(f"Observation space must contain '{key}' key")
        
        print(f"Initializing CustomKANPolicy with KAN architecture: {kan_arch}")
        print(f"Observation space: {observation_space}")
        print(f"Action space: {action_space}")
        
        # Set smaller, more efficient network architecture if not provided
        if net_arch is None:
            net_arch = dict(pi=[64, 32], vf=[64, 32])  # Smaller networks for memory efficiency
        
        # Force CPU usage for KAN if GPU memory is limited
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if torch.cuda.is_available():
            # Check available GPU memory
            gpu_memory = torch.cuda.get_device_properties(0).total_memory
            available_memory = gpu_memory - torch.cuda.memory_reserved(0)
            if available_memory < 2e9:  # Less than 2GB available
                print("Warning: Limited GPU memory detected. Consider using CPU for KAN.")
        
        # Initialize the parent class with our custom feature extractor
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch=net_arch,
            activation_fn=activation_fn,
            features_extractor_class=KANFeatureExtractor,
            features_extractor_kwargs={"kan_hidden_layers": kan_arch},
            *args,
            **kwargs,
        )
        
        print("CustomKANPolicy initialized successfully")

    def extract_features(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Override to add error handling and memory management.
        """
        try:
            # Clear cache periodically to prevent memory buildup
            if hasattr(self, '_extract_counter'):
                self._extract_counter += 1
                if self._extract_counter % 50 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                self._extract_counter = 1
            
            return super().extract_features(obs)
        except Exception as e:
            print(f"Error in feature extraction: {e}")
            print(f"Observation keys: {obs.keys()}")
            for key, value in obs.items():
                print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
            
            # Clear cache and retry once
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            try:
                return super().extract_features(obs)
            except Exception as e2:
                print(f"Second attempt failed: {e2}")
                raise

class RecurrentKANPolicy(RecurrentActorCriticPolicy):
    """
    A recurrent policy that uses our custom KANFeatureExtractor.
    This architecture is powerful: KAN for feature extraction, then LSTM for time-series analysis.
    """
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        lr_schedule,
        net_arch: List[Union[int, Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.Tanh,
        kan_arch: List[int] = [32, 16], # Default KAN architecture
        *args,
        **kwargs,
    ):
        if not KAN_AVAILABLE:
            raise ImportError("pykan is required for RecurrentKANPolicy. Please install with: pip install pykan")

        # Set smaller, more efficient network architecture if not provided
        if net_arch is None:
            # These are the dense layers that come *after* the LSTM
            net_arch = dict(pi=[64], vf=[64])

        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch=net_arch,
            activation_fn=activation_fn,
            features_extractor_class=KANFeatureExtractor,
            features_extractor_kwargs={"kan_hidden_layers": kan_arch},
            *args,
            **kwargs,
        )

# Memory-efficient fallback policy class
class EfficientFallbackPolicy(ActorCriticPolicy):
    """
    A memory-efficient fallback policy that uses standard MLP layers instead of KAN.
    """
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        lr_schedule,
        net_arch: List[Union[int, Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.Tanh,
        kan_arch: List[int] = [32, 16], # For compatibility, but ignored
        *args,
        **kwargs,
    ):
        print("Using EfficientFallbackPolicy instead of KAN")
        
        # Set efficient network architecture
        if net_arch is None:
            net_arch = dict(pi=[128, 64], vf=[128, 64])
        
        # Use the base class for dict observations with efficient feature extraction
        from stable_baselines3.common.torch_layers import CombinedExtractor
        
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch=net_arch,
            activation_fn=activation_fn,
            features_extractor_class=CombinedExtractor,
            *args,
            **kwargs,
        )

# Export the appropriate policy based on KAN availability
if KAN_AVAILABLE:
    __all__ = ['CustomKANPolicy', 'RecurrentKANPolicy', 'KANFeatureExtractor']
else:
    print("Warning: KAN not available, using efficient fallback policy")
    CustomKANPolicy = EfficientFallbackPolicy
    RecurrentKANPolicy = EfficientFallbackPolicy # Fallback for recurrent as well
    __all__ = ['CustomKANPolicy', 'RecurrentKANPolicy', 'EfficientFallbackPolicy']