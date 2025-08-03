import torch
import torch.nn as nn

class BaseTokenizer(nn.Module):
    def __init__(self, adj, hops):
        super().__init__()
        self.adj = adj
        self.hops = hops

    def forward(self, x):
        processed_x = torch.empty(size=(x.shape[0], self.hops+1, x.shape[1]), device=x.device) # [N, K+1, D]
        processed_x[:, 0, :] = x
        
        for i in range(self.hops):
            x = torch.matmul(self.adj, x)
            processed_x[:, i+1, :] = x
        return processed_x