import torch
import torch.nn as nn

class HeteroTokenizer(nn.Module):
    def __init__(self, node_dict:dict, adj_dict:dict, hops, input_dim):
        super().__init__()
        self.adj_dict = adj_dict
        self.hops = hops
        self.relation_attn = nn.ModuleDict({
            ntype: nn.Linear(2*input_dim, 1)
            for ntype in node_dict.keys()
        })

    def forward(self, node_dict:dict):
        processed_x_dict = {}
        for ntype, x in node_dict.items():
            processed_x = torch.empty(size=(x.shape[0], self.hops+1, x.shape[1]), device=x.device)
            processed_x[:, 0, :] = x
            processed_x_dict[ntype] = processed_x

        for hop in range(self.hops):
            temp_x_dict = {}
            for key, adj in self.adj_dict.items():
                src_type, dst_type = key
                if src_type not in temp_x_dict: temp_x_dict[src_type] = []
                if dst_type not in temp_x_dict: temp_x_dict[dst_type] = []
                temp_x_dict[src_type].append(torch.matmul(adj, processed_x_dict[dst_type][:, hop, :]))
                temp_x_dict[dst_type].append(torch.matmul(adj.T, processed_x_dict[src_type][:, hop, :]))
            for pri_type, nei_list in temp_x_dict.items():
                nei_feats = torch.stack(nei_list, dim=1)
                pri_feat = processed_x_dict[pri_type][:,hop,:].unsqueeze(1).repeat(1,nei_feats.shape[1],1)
                nei_scores = self.relation_attn[pri_type](torch.cat((pri_feat, nei_feats),dim=-1))
                nei_weights = torch.softmax(nei_scores, dim=-1)
                weighted_feat = (nei_weights*nei_feats).sum(dim=1)
                processed_x_dict[pri_type][:, hop+1, :] = weighted_feat
        return processed_x_dict