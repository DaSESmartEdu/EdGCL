import math
import torch
import torch.nn as nn
from .transformer_layer import TransformerEncoder
from .tokenizer_hetero import HeteroTokenizer
from .utils import laplacial_pe

def init_params(module, n_layers):
    if isinstance(module, nn.Linear):
        module.weight.data.normal_(mean=0.0, std=0.02 / math.sqrt(n_layers))
        if module.bias is not None:
            module.bias.data.zero_()
    if isinstance(module, nn.Embedding):
        module.weight.data.normal_(mean=0.0, std=0.02)

class GT_Hetero(nn.Module):
    def __init__(self, node_dict, adj_dict, config):
        super().__init__()
        self.config = config

        # graph tokenizer
        self.hetero_tokenizer = HeteroTokenizer(node_dict, adj_dict, config.hops, config.feature_dim)

        # transformer encoder
        self.encoder = TransformerEncoder(hops=config.hops, 
                                        n_layers=config.n_layers,
                                        num_heads=config.n_heads,
                                        input_dim=config.feature_dim,
                                        hidden_dim=config.hidden_dim,
                                        ffn_dim=config.ffn_dim,
                                        dropout_rate=config.dropout,
                                        att_dropout_rate=config.attention_dropout)
        
        self.apply(lambda module: init_params(module, n_layers=config.n_layers))

    def forward(self, node_dict):
        processed_node = self.hetero_tokenizer(node_dict) # dict, {ntype: (N, K+1, D)}
        processed_x = torch.cat([processed_node['user'], processed_node['item']], dim=0) # shape=(N+M, K+1, D)

        # transformer encoder
        ind_tensor, com_tensor = self.encoder(processed_x) # (B, 1, H), (B, K, H)
        return ind_tensor, com_tensor


