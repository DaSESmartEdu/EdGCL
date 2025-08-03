import torch
import torch.nn as nn
import torch.nn.functional as F
from .gt_base import GT_Base
from .gt_hetero import GT_Hetero
from metric import env, all_ranking

class EdGCL(nn.Module):
    def __init__(self, node_dict, social_adj, inter_adj_dict, config):
        super().__init__()
        self.config = config
        self.node_dict = node_dict

        self.node_embed_dict = nn.ModuleDict({
            ntype: nn.Embedding(node_dict[ntype], config.feature_dim)
            for ntype in node_dict.keys() 
        })

        # Representation learning
        self.social_encoder = GT_Base(social_adj, config)
        self.collab_encoder = GT_Hetero(node_dict, inter_adj_dict, config)
        
        # Representation fusion
        self.social_intra_gating = nn.Sequential(nn.Linear(config.hidden_dim*2, 1), nn.Sigmoid())
        self.collab_intra_gating = nn.Sequential(nn.Linear(config.hidden_dim*2, 1), nn.Sigmoid())
        self.query = nn.Linear(config.hidden_dim, config.hidden_dim) 
        self.key = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.value = nn.Linear(config.hidden_dim, config.hidden_dim)
        self.softmax = nn.Softmax(dim=1)
        self.item_trans = nn.Sequential(nn.Linear(config.hidden_dim, config.hidden_dim), nn.ReLU())

        # Auxiliary tasks
        self.cog_layer = nn.Linear(config.hidden_dim, 1)
        self.lp_layer = nn.Sequential(nn.Linear(config.hidden_dim*2, config.hidden_dim), nn.ReLU(), nn.Linear(config.hidden_dim, 1))

    def forward(self):
        # Representation learning
        social_ind_tensor, social_com_tensor = self.social_encoder(self.node_embed_dict['user'].weight) # shape=(N,H)
        collab_ind_tensor, collab_com_tensor = self.collab_encoder({ntype: self.node_embed_dict[ntype].weight for ntype in self.node_dict.keys()}) # shape=(N+M,H)

        # Intra-representation fusion
        alpha = self.social_intra_gating(torch.cat((social_ind_tensor, social_com_tensor), dim=1)) # (N,2H)→(N,1)
        social_tensor = alpha * social_ind_tensor + (1-alpha) * social_com_tensor # (N,H)
        
        alpha = self.collab_intra_gating(torch.cat((collab_ind_tensor, collab_com_tensor), dim=1)) # (N+M,2H)→(N+M,1)
        collab_tensor = alpha * collab_ind_tensor + (1-alpha) * collab_com_tensor # (N+M,H)
        
        # Inter-representation fusion
        user_social = social_tensor
        user_collab = collab_tensor[:self.node_dict['user']]
        item_collab = collab_tensor[self.node_dict['user']:]
        q = self.query(user_collab)
        k = self.key(user_social)
        v = self.value(user_social)
        user = self.softmax(q@k.T/(self.config.hidden_dim**0.5))@v
        user = user + user_collab
        item = self.item_trans(item_collab) # (M,H)→(M,H)
        
        return user, item, social_tensor, collab_tensor, social_ind_tensor, social_com_tensor, collab_ind_tensor, collab_com_tensor
    
    def BPR_loss(self, pos_score, neg_score):
        loss = -torch.log(torch.sigmoid(pos_score - neg_score)).mean()
        return loss
    
    def SSL_loss(self, social_ind_tensor, social_com_tensor, collab_ind_tensor, collab_com_tensor):
        user_num = social_ind_tensor.shape[0]
        social_ind_tensor = F.normalize(social_ind_tensor, dim=1)
        social_com_tensor = F.normalize(social_com_tensor, dim=1)
        collab_ind_tensor = F.normalize(collab_ind_tensor[:user_num], dim=1)
        collab_com_tensor = F.normalize(collab_com_tensor[:user_num], dim=1)
        
        shuf_index = torch.randperm(social_ind_tensor.shape[0], device=social_ind_tensor.device)
        social_ind_tensor_shuf = social_ind_tensor[shuf_index]
        social_com_tensor_shuf = social_com_tensor[shuf_index]
        collab_ind_tensor_shuf = collab_ind_tensor[shuf_index]
        collab_com_tensor_shuf = collab_com_tensor[shuf_index]

        score1 = torch.exp(F.cosine_similarity(social_ind_tensor, collab_ind_tensor, dim=1)/self.config.temperature)
        score2 = torch.exp(F.cosine_similarity(social_ind_tensor, collab_ind_tensor_shuf, dim=1)/self.config.temperature) +\
                torch.exp(F.cosine_similarity(social_ind_tensor_shuf, collab_ind_tensor, dim=1)/self.config.temperature)
        score3 = torch.exp(F.cosine_similarity(social_ind_tensor, social_com_tensor, dim=1)/self.config.temperature) +\
                torch.exp(F.cosine_similarity(collab_ind_tensor, collab_com_tensor, dim=1)/self.config.temperature)
        score4 = torch.exp(F.cosine_similarity(social_com_tensor, collab_com_tensor, dim=1)/self.config.temperature)
        score5 = torch.exp(F.cosine_similarity(social_com_tensor, collab_com_tensor_shuf, dim=1)/self.config.temperature) +\
                torch.exp(F.cosine_similarity(social_com_tensor_shuf, collab_com_tensor, dim=1)/self.config.temperature)

        loss = -torch.log((score3) / (score1 + score2 + score3 + score4 + score5)).sum()
        return loss
    
    def compute_loss(self, user, item, target,
                     collab=None, cog_target=None,
                     social=None, lp_target=None,
                     social_ind=None, social_com=None, 
                     collab_ind=None, collab_com=None):
        # Recommendation task
        score = user@item.T
        pos_score = score[target[:,0], target[:,1]]
        neg_score = score[target[:,0], target[:,2]]
        loss = self.BPR_loss(pos_score, neg_score)
        if loss.isnan(): raise ValueError('recommendation loss is nan')

        # Cognitive diagnosis task
        if collab is not None and cog_target is not None:
            user_collab = collab[:user.shape[0]]
            item_collab = collab[user.shape[0]:]
            y = torch.sigmoid(self.cog_layer(user_collab[cog_target[:,0]] - item_collab[cog_target[:,1]]))
            loss += self.config.cog_coef * F.binary_cross_entropy(y.flatten(), cog_target[:,2].float())
            if loss.isnan(): raise ValueError('CD loss is nan')

        # Social link prediction task
        if social is not None and lp_target is not None:
            user1 = social[lp_target[:,0]]
            user2 = social[lp_target[:,1]]
            pred_score = torch.sigmoid(self.lp_layer(torch.cat((user1, user2), dim=1)))
            loss += self.config.lp_coef * F.binary_cross_entropy(pred_score.flatten(), lp_target[:,2].float())
            if loss.isnan(): raise ValueError('SLP loss is nan')

        # Contrastive learning
        if social_ind is not None and social_com is not None and collab_ind is not None and collab_com is not None:
            loss += self.config.ssl_coef * self.SSL_loss(social_ind, social_com, collab_ind, collab_com)
            if loss.isnan(): raise ValueError('SSL loss is nan')
        return loss

    def compute_sample_metric(self, user, item, target):
        score = user@item.T # shape=(N,M)
        target_score = score[target[:,0,:], target[:,1,:]]
        length = target.shape[0]
        hr, ndcg, mrr = env(target_score, length)
        return hr, ndcg, mrr
    
    def compute_all_ranking(self, user, item, target, negatives):
        score = user@item.T # shape=(N,M)
        hr, ndcg, mrr = all_ranking(target, negatives, score.detach().cpu().numpy(), topk_list=[5, 10])
        return hr, ndcg, mrr