import torch.nn as nn
import torch
import yaml 
import math


class FlexibleModel(nn.Module):
    """
    A flexible model builder that can create neural networks with various layer types
    based on a configuration dictionary.
    """
    def __init__(self, config, name: str ="Flexible"):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList()
        input_dim = config['input_size']
        self.is_rnn_or_transformer = False
        self.name:str = name

        # If a transformer is used anywhere, we need positional encoding.
        if any(layer.get('type', '').upper() == 'TRANSFORMER' for layer in config['hidden_layers']):
            self.pos_encoder = PositionalEncoding(d_model=input_dim)
            self.is_rnn_or_transformer = True

        for i, layer_conf in enumerate(config['hidden_layers']):
            layer_type = layer_conf.get('type', '').upper()

            if layer_type in ["LSTM", "GRU", "RNN"]:
                self.is_rnn_or_transformer = True
                rnn_class = getattr(nn, layer_type)
                self.layers.add_module(f"{layer_type.lower()}_{i}", rnn_class(
                    input_size=input_dim,
                    hidden_size=layer_conf['units'],
                    num_layers=layer_conf.get('num_layers', 1),
                    batch_first=True,
                    dropout=layer_conf.get('dropout', 0) if layer_conf.get('num_layers', 1) > 1 else 0
                ))
                input_dim = layer_conf['units']

            elif layer_type == "TRANSFORMER":
                self.is_rnn_or_transformer = True
                self.layers.add_module(f"transformer_{i}", nn.TransformerEncoderLayer(
                    d_model=input_dim,
                    nhead=layer_conf['nhead'], # Num of attention heads
                    dim_feedforward=layer_conf.get('dim_feedforward', 2048),
                    dropout=layer_conf.get('dropout', 0.1),
                    batch_first=True
                ))
                # Note: TransformerEncoderLayer preserves the input dimension (d_model)

            elif layer_type == "LINEAR":
                self.layers.add_module(f"linear_{i}", nn.Linear(input_dim, layer_conf['units']))
                input_dim = layer_conf['units']

            elif layer_type == "DROPOUT":
                self.layers.add_module(f"dropout_{i}", nn.Dropout(layer_conf.get('rate', 0.5)))

            elif layer_type == "RELU":
                self.layers.add_module(f"relu_{i}", nn.ReLU())
            
            # Add other activation functions like LeakyReLU, Sigmoid, etc. as needed
            elif layer_type == "LEAKYRELU":
                self.layers.add_module(f"leakyrelu_{i}", nn.LeakyReLU(layer_conf.get('negative_slope', 0.01)))


        self.fc = nn.Linear(input_dim, config['output_size'])

    def forward(self, x):
        # Apply positional encoding if it exists
        if hasattr(self, 'pos_encoder'):
            x = self.pos_encoder(x)

        # Pass data through the sequence of layers
        for layer in self.layers:
            # For recurrent or transformer layers, the output is a sequence
            if isinstance(layer, (nn.LSTM, nn.GRU, nn.RNN)):
                x, _ = layer(x)
            elif isinstance(layer, nn.TransformerEncoderLayer):
                x = layer(x)
            # For dense layers (Linear, ReLU, etc.)
            else:
                # If the previous layer was a sequence model, we must flatten the output
                # to feed it to a dense layer. We take the output of the last time step.
                if self.is_rnn_or_transformer and x.dim() == 3:
                    x = x[:, -1, :]
                x = layer(x)

        # Final check: if the very last layer in our ModuleList was an RNN/Transformer,
        # we still need to take its last time step output before the final fully connected layer.
        if x.dim() == 3:
            x = x[:, -1, :]
        
        # Final prediction layer
        x = self.fc(x)
        return x

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        # d_model: the number of features in the input
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        # register_buffer makes it part of the model's state_dict, but not a parameter
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, features) due to batch_first=True
        # Our pe shape is (seq_len, 1, features). We need to match x.
        x = x + self.pe[:x.size(1), :].squeeze(1)
        return x



if __name__ == "__main__":
    with open('transformerExample.yaml', 'r') as file:
        model_config = yaml.safe_load(file)
    
    # You can now pass this dictionary to your model
    model = FlexibleModel(model_config)
    print(model)