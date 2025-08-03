
import torch
import torch.nn as nn
import torch.nn.functional as F

class TransformerEncoder(nn.Module):
    def __init__(self,
                hops,
                n_layers=6,
                num_heads=8,
                input_dim=64,
                hidden_dim=64,
                ffn_dim=64,
                dropout_rate=0.0,
                att_dropout_rate=0.1
    ):
        super().__init__()        
        self.seq_len = hops+1
    
        self.Linear = nn.Linear(input_dim, hidden_dim)
        self.encoders = nn.ModuleList([
            EncoderLayer(hidden_dim, 
                         ffn_dim, 
                         dropout_rate, 
                         att_dropout_rate, 
                         num_heads) 
            for _ in range(n_layers)])
        self.final_LN = nn.LayerNorm(hidden_dim)
        self.attn_layer = nn.Linear(2*hidden_dim, 1)

    def forward(self, batched_data):  
        # transformer encoder
        tensor = self.Linear(batched_data) # shape=(B, K+1, H)
        for enc_layer in self.encoders:
            tensor = enc_layer(tensor)
        output = self.final_LN(tensor) # shape=(B, K+1, H)

        target = output[:,0,:].unsqueeze(1).repeat(1, self.seq_len-1, 1) # shape=(B, K, H)
        split_tensor = torch.split(output, [1, self.seq_len-1], dim=1)
        ind_tensor = split_tensor[0].squeeze(1) # shape=(B, H)
        nei_tensor = split_tensor[1]
        com_attn = F.softmax(self.attn_layer(torch.cat((target, nei_tensor), dim=2)), dim=1)
        com_tensor = (nei_tensor * com_attn).sum(dim=1)
        return ind_tensor, com_tensor

class EncoderLayer(nn.Module):
    def __init__(self, hidden_size, ffn_size, dropout_rate, att_dropout_rate, num_heads):
        super(EncoderLayer, self).__init__()

        self.self_attention_norm = nn.LayerNorm(hidden_size)
        self.self_attention = MultiHeadAttention(hidden_size, att_dropout_rate, num_heads)
        self.self_attention_dropout = nn.Dropout(dropout_rate)

        self.ffn_norm = nn.LayerNorm(hidden_size)
        self.ffn = FeedForwardNetwork(hidden_size, ffn_size)
        self.ffn_dropout = nn.Dropout(dropout_rate)

    def forward(self, x, attn_bias=None):
        y = self.self_attention_norm(x)
        y = self.self_attention(y, y, y, attn_bias)
        y = self.self_attention_dropout(y)
        x = x + y

        y = self.ffn_norm(x)
        y = self.ffn(y)
        y = self.ffn_dropout(y)
        x = x + y
        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, att_dropout_rate, num_heads):
        super(MultiHeadAttention, self).__init__()

        self.num_heads = num_heads
        self.att_size = hidden_size // num_heads
        self.scale = self.att_size ** -0.5

        self.linear_q = nn.Linear(hidden_size, num_heads*self.att_size)
        self.linear_k = nn.Linear(hidden_size, num_heads*self.att_size)
        self.linear_v = nn.Linear(hidden_size, num_heads*self.att_size)
        self.att_dropout = nn.Dropout(att_dropout_rate)

        self.output_layer = nn.Linear(num_heads * self.att_size, hidden_size)

    def forward(self, q, k, v, attn_bias=None):
        orig_q_size = q.size()
        batch_size = q.size(0)

        q = self.linear_q(q).view(batch_size, -1, self.num_heads, self.att_size)
        k = self.linear_k(k).view(batch_size, -1, self.num_heads, self.att_size)
        v = self.linear_v(v).view(batch_size, -1, self.num_heads, self.att_size)

        q = q.transpose(1, 2)
        v = v.transpose(1, 2)
        k = k.transpose(1, 2).transpose(2, 3)

        q = q * self.scale
        x = torch.matmul(q, k)
        if attn_bias is not None:
            x = x + attn_bias

        x = F.softmax(x, dim=3)
        x = self.att_dropout(x)
        x = x.matmul(v)

        x = x.transpose(1, 2).contiguous()
        x = x.view(batch_size, -1, self.num_heads * self.att_size)

        x = self.output_layer(x)

        assert x.size() == orig_q_size
        return x

class FeedForwardNetwork(nn.Module):
    def __init__(self, hidden_size, ffn_size):
        super(FeedForwardNetwork, self).__init__()
        self.layer1 = nn.Linear(hidden_size, ffn_size)
        self.gelu = nn.GELU()
        self.layer2 = nn.Linear(ffn_size, hidden_size)

    def forward(self, x):
        x = self.layer1(x)
        x = self.gelu(x)
        x = self.layer2(x)
        return x


