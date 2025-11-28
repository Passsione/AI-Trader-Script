# custom_transformer_policy.py
"""
Defines a custom policy and feature extractor for Stable Baselines 3
that uses a Transformer Encoder to process market data.
"""
import math
from typing import Dict, List, Tuple, Type, Union

import gymnasium as gym
import torch
from torch import nn

from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class PositionalEncoding(nn.Module):
    """Adds positional information to the input sequence."""
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 50):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [seq_len, batch_size, embedding_dim]
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)

class TransformerFeatureExtractor(BaseFeaturesExtractor):
    """
    A custom feature extractor that uses a Transformer Encoder to learn
    relationships between different assets in the market data.
    """
    def __init__(self, observation_space: gym.spaces.Dict, d_model: int = 64, n_head: int = 4, n_layers: int = 2, dropout: float = 0.1):
        
        # The output dimension of this extractor will be the flattened Transformer output
        # plus the flattened portfolio state.
        num_assets = observation_space["market"].shape[0]
        transformer_output_dim = num_assets * d_model
        portfolio_dim = gym.spaces.utils.flatdim(observation_space["portfolio"])
        features_dim = transformer_output_dim + portfolio_dim
        
        super().__init__(observation_space, features_dim)

        # The input dimension for each asset is its sequence of features, flattened.
        market_asset_dim = observation_space["market"].shape[1] * observation_space["market"].shape[2]
        
        # --- Layers ---
        self.flatten = nn.Flatten()
        
        # A linear layer to project the flattened asset data into the Transformer's expected dimension (d_model).
        self.input_projection = nn.Linear(market_asset_dim, d_model)
        
        # Positional encoding to give the Transformer a sense of asset order.
        self.positional_encoding = PositionalEncoding(d_model, dropout=dropout, max_len=num_assets)
        
        # Standard PyTorch Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_head, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        self.d_model = d_model

    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        market_obs = observations["market"]
        portfolio_obs = observations["portfolio"]
        
        batch_size, num_assets, seq_len, num_features = market_obs.shape

        # 1. Flatten the time-series data for each asset individually.
        # Shape becomes: [batch_size, num_assets, seq_len * num_features]
        market_obs_flat = market_obs.reshape(batch_size, num_assets, -1)

        # 2. Project each asset's feature vector into the Transformer's dimension (d_model).
        # Shape becomes: [batch_size, num_assets, d_model]
        projected_market = self.input_projection(market_obs_flat)

        # 3. Add positional encoding. The Transformer needs to know the order of assets.
        # Permute to [num_assets, batch_size, d_model] for positional encoding, then permute back.
        projected_market = projected_market.permute(1, 0, 2)
        projected_market = self.positional_encoding(projected_market)
        projected_market = projected_market.permute(1, 0, 2)
        
        # 4. Pass the sequence of assets through the Transformer Encoder.
        # The self-attention mechanism will find relationships between assets.
        # Shape remains: [batch_size, num_assets, d_model]
        transformer_output = self.transformer_encoder(projected_market)

        # 5. Flatten the transformer output and the portfolio state.
        flat_transformer_output = self.flatten(transformer_output)
        flat_portfolio = self.flatten(portfolio_obs)

        # 6. Concatenate to create the final feature vector.
        return torch.cat([flat_transformer_output, flat_portfolio], dim=1)


class CustomTransformerPolicy(ActorCriticPolicy):
    """
    An actor-critic policy that uses our custom TransformerFeatureExtractor.
    """
    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        lr_schedule,
        net_arch: List[Union[int, Dict[str, List[int]]]] = None,
        activation_fn: Type[nn.Module] = nn.Tanh,
        # Default Transformer hyperparameters
        d_model: int = 64,
        n_head: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        *args,
        **kwargs,
    ):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch=net_arch,
            activation_fn=activation_fn,
            features_extractor_class=TransformerFeatureExtractor,
            features_extractor_kwargs={
                "d_model": d_model,
                "n_head": n_head,
                "n_layers": n_layers,
                "dropout": dropout
            },
            *args,
            **kwargs,
        )

