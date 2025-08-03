import torch
import multiprocessing as mp
import numpy as np
import math
from collections import defaultdict

def HR(score, length, K=5):
    topk = torch.topk(score, K).indices
    isIn = (topk == 99).float()
    row = torch.sum(isIn, dim=1)
    all_ = torch.sum(row)
    hr = all_ / length
    return hr.item()

def NDCG(score, length, K=5):
    topk = torch.topk(score, K).indices
    n = torch.where(topk == 99)[1]
    ndcg = torch.sum(torch.log2(torch.tensor(2.0).to(n.device)) / torch.log2(torch.add(n, 2).float())) / length
    return ndcg.item()

def MRR(score, length):
    topk = torch.topk(score, 100).indices
    n = torch.where(topk == 99)[1]
    new_n = torch.add(n, 1)
    mrr_ = torch.sum(torch.reciprocal(new_n.float()))
    mrr = mrr_ / length
    return mrr.item()

def env(score, length, topk_list=[5, 10]):
    hr_out = {}
    ndcg_out = {}
    mrr_out = {}
    for topk in topk_list:
        hr_out[topk] = HR(score, length, topk)
        ndcg_out[topk] = NDCG(score, length, topk)
        mrr_out[topk] = MRR(score, length)
    return hr_out, ndcg_out, mrr_out

def largest_indices(ary, n):
    """Returns the n largest indices from a numpy array."""
    flat = ary.flatten()
    indices = np.argpartition(flat, -n)[-n:]
    indices = indices[np.argsort(-flat[indices])]
    return np.unravel_index(indices, ary.shape)

def get_idcg(length):
    idcg = 0.0
    for i in range(length):
        idcg = idcg + math.log(2) / math.log(i + 2)
    return idcg


def _init(_target, _negatives, _predictions, _topk_list):
    global target, negatives, topk_list, predictions
    target = _target
    negatives = _negatives
    topk_list = _topk_list
    predictions = _predictions


def get_one_performance(_uid):
    u = _uid
    metrics = {}
    pos_index = list(target[u])
    pos_length = len(pos_index)
    neg_index = list(negatives[u])
    pos_index.extend(neg_index)

    pre_one = predictions[u][pos_index]
    indices = largest_indices(pre_one, topk_list[-1])
    indices = list(indices[0])
    for topk in topk_list:
        hit_value, dcg_value, mrr_value = 0, 0, 0
        for idx in range(topk):
            ranking = indices[idx]
            if ranking < pos_length:
                hit_value += 1
                dcg_value += math.log(2) / math.log(idx + 2)
                mrr_value += 1 / (idx + 1)
        rec_cur = hit_value / pos_length
        ndcg_cur = dcg_value / get_idcg(pos_length)
        mrr_cur = 0 if hit_value == 0 else mrr_value / hit_value
        metrics[topk] = {'recall': rec_cur, 'ndcg': ndcg_cur, 'mrr': mrr_cur}
    return metrics

def all_ranking(target, negatives, predictions, topk_list=[5, 10]):
    rec_topk_list = defaultdict(list)
    ndcg_topk_list = defaultdict(list)
    mrr_topk_list = defaultdict(list)
    rec_out, ndcg_out, mrr_out = {}, {}, {}

    with mp.Pool(processes=10, initializer=_init, initargs=(target, negatives, predictions, topk_list)) as pool:
        all_metrics = pool.map(get_one_performance, range(len(target)))
    for one_metrics in all_metrics:
        for topk in topk_list:
            rec_topk_list[topk].append(one_metrics[topk]['recall'])
            ndcg_topk_list[topk].append(one_metrics[topk]['ndcg'])
            mrr_topk_list[topk].append(one_metrics[topk]['mrr'])
    for topk in topk_list:
        rec_out[topk] = np.mean(rec_topk_list[topk])
        ndcg_out[topk] = np.mean(ndcg_topk_list[topk])
        mrr_out[topk] = np.mean(mrr_topk_list[topk])
    return rec_out, ndcg_out, mrr_out