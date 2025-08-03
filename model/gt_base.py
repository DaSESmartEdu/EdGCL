import math
import torch
import torch.nn as nn
from .transformer_layer import TransformerEncoder
from .tokenizer_base import BaseTokenizer
from .utils import laplacial_pe

def init_params(module, n_layers):
    if isinstance(module, nn.Linear):
        module.weight.data.normal_(mean=0.0, std=0.02 / math.sqrt(n_layers))
        if module.bias is not None:
            module.bias.data.zero_()
    if isinstance(module, nn.Embedding):
        module.weight.data.normal_(mean=0.0, std=0.02)

class GT_Base(nn.Module):
    def __init__(self, adj, config):
        super().__init__()
        self.adj = adj
        self.config = config

        # graph tokenizer
        self.tokenizer = BaseTokenizer(adj, config.hops)
        self.lap_pe = laplacial_pe(adj, pe_dim=config.pe_dim, device=config.device)

        # transformer encoder
        self.encoder = TransformerEncoder(hops=config.hops, 
                                        n_layers=config.n_layers,
                                        num_heads=config.n_heads,
                                        input_dim=config.feature_dim+config.pe_dim,
                                        hidden_dim=config.hidden_dim,
                                        ffn_dim=config.ffn_dim,
                                        dropout_rate=config.dropout,
                                        att_dropout_rate=config.attention_dropout)
        
        self.apply(lambda module: init_params(module, n_layers=config.n_layers))

    def forward(self, x):
        x = torch.cat((x, self.lap_pe), dim=1) # shape=(N, D+P)
        processed_x = self.tokenizer(x) # [N, K+1, D+P]
        
        # transformer encoder
        ind_tensor, com_tensor = self.encoder(processed_x) # (N, 1, H), (N, K, H)
        return ind_tensor, com_tensor
