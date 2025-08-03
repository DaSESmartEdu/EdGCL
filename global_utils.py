import torch
import numpy as np
import random
import os

def setup_seed(seed=123):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.enabled = False

def negSampling(target, negatives):
    target = torch.tensor(np.array(target), dtype=torch.int64)
    neg_sampled = torch.tensor([random.choice(neg) for neg in negatives], dtype=torch.int64).unsqueeze(1)
    target = torch.cat((target, neg_sampled), dim=1)
    assert not torch.isnan(target).any(), 'NaN in target'
    assert not torch.isinf(target).any(), 'Inf in target'
    return target

def preprocess_adj(adj):
    degree = torch.sum(adj, dim=1)
    d_inv_sqrt = torch.pow(degree, -0.5).flatten()
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = torch.diag(d_inv_sqrt)
    adj_normalized = ((adj@d_mat_inv_sqrt).t()@d_mat_inv_sqrt)
    return adj_normalized