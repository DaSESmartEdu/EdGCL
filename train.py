
import argparse
import pickle
import os
import json
import torch
import torch.nn as nn
from tqdm import tqdm
from model.model import EdGCL
from global_utils import setup_seed, negSampling
from early_stops import EarlyStopping, Stop_args

def parse_args():
    parser = argparse.ArgumentParser()
    # Training parameters
    parser.add_argument('-seed', '--seed', type=int, default=42, help='random seed')
    parser.add_argument('-cuda', '--cuda', type=int, default=0, help='gpu id')
    parser.add_argument('-d', '--dataset', type=str, default='mooper', help='dataset name')
    parser.add_argument('-lr', '--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('-wd', '--weight_decay', type=float, default=1e-7, help='weight decay')
    parser.add_argument('-pat', '--patience', type=int, default=50, help='early stopping patience')
    parser.add_argument('-ep', '--epochs', type=int, default=1000, help='training epochs')
    parser.add_argument('-es', '--eval_strategy', type=str, default='all-ranking', choices=['random', 'all-ranking'], help='evaluation strategy')

    # Model parameters
    parser.add_argument('-hop', '--hops', type=int, default=3, help='hop length')
    parser.add_argument('-fd', '--feature_dim', type=int, default=128, help='feature dimension')
    parser.add_argument('-pe', '--pe_dim', type=int, default=15, help='position encoding dimension')
    parser.add_argument('-nl', '--n_layers', type=int, default=3, help='number of transformer layers')
    parser.add_argument('-nh', '--n_heads', type=int, default=4, help='number of heads')
    parser.add_argument('-hd', '--hidden_dim', type=int, default=256, help='hidden dimension')
    parser.add_argument('-ffd', '--ffn_dim', type=int, default=512, help='FFN dimension')
    parser.add_argument('-dp', '--dropout', type=float, default=0.3, help='dropout rate')
    parser.add_argument('-adp', '--attention_dropout', type=float, default=0.3, help='attention dropout rate')
    parser.add_argument('-cog_coef', '--cog_coef', type=float, default=0.01, help='Cog loss coefficient')
    parser.add_argument('-lp_coef', '--lp_coef', type=float, default=0.01, help='LP loss coefficient')
    parser.add_argument('-ssl_coef', '--ssl_coef', type=float, default=5e-5, help='SSL loss coefficient')
    parser.add_argument('-temp', '--temperature', type=float, default=0.05, help='temperature for contrastive learning')

    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    args.device = f'cuda:{args.cuda}' if torch.cuda.is_available() else 'cpu'
    if args.dataset == 'mooccubex':
        args.feature_dim = 64
        args.input_dim = 64
        args.hidden_dim = 128
        args.ffn_dim = 256
        args.lr = 1e-3
        args.weight_decay = 1e-7
        args.hops = 3
        args.cog_reg = 0.01
        args.lp_reg = 0.01
        args.ssl_reg = 5e-5
        args.temperature = 0.05
    else:
        args.lr = 1e-3
        args.weight_decay = 1e-5
        args.hops = 5
        args.cog_reg = 0.05
        args.lp_reg = 0.1
        args.ssl_reg = 1e-4
        args.temperature = 0.05
        
    print(args)    
    setup_seed(args.seed)

    # Load data
    input_dir = f'data/{args.dataset}'
    social_adj = torch.load(f'{input_dir}/social_adj_train_dense.pt', weights_only=True).to(args.device) # shape=(N, N)
    inter_adj_train = torch.load(f'{input_dir}/inter_adj_train_dense.pt', weights_only=True) # dict, {('user', 'item'): (N, M)}
    inter_adj_test = torch.load(f'{input_dir}/inter_adj_test_dense.pt', weights_only=True) # dict, {('user', 'item'): (N, M)}
    node_dict = {}
    for key, adj in inter_adj_train.items():
        node_dict[key[0]] = adj.shape[0]
        node_dict[key[1]] = adj.shape[1]
        inter_adj_train[key] = adj.to(args.device)
        inter_adj_test[key] = adj.to(args.device)
    print(f'\n{node_dict}')

    # Recommendation task
    with open(f'{input_dir}/train_target.pkl', 'rb') as f1, open(f'{input_dir}/train_negatives.pkl', 'rb') as f2:
        train_target = pickle.load(f1) # shape=(N*X, 2), [user_id, item_id]
        train_negatives = pickle.load(f2) # shape=(N*X, Y), neg_list
    with open(f'{input_dir}/test_target.pkl', 'rb') as f1, open(f'{input_dir}/test_negatives.pkl', 'rb') as f2:
        test_target = pickle.load(f1) # shape=(N, X)
        test_negatives = pickle.load(f2) # shape=(N, Y)
    
    # Cognitive diagnosis task
    train_cognitive = torch.load(f'{input_dir}/train_cognitive.pt', weights_only=True).to(args.device) # shape=(N*X, 3), [user_id, item_id, score]

    # Social link prediction task
    train_lp = torch.load(f'{input_dir}/social_adj_train_target.pt', weights_only=True).to(args.device) # shape=(N, 3), [user_id, user_id, 0/1]
    
    # Save path
    save_path = f'./model_result/{args.dataset}/edgcl_h{args.hops}_c{args.cog_reg}_p{args.lp_reg}_s{args.ssl_reg}_t{args.temperature}/'
    os.makedirs(save_path, exist_ok=True)
    print(f'save path: {save_path}\n')
    param_file = save_path + 'params.json'
    with open(param_file, 'w', encoding='utf-8') as f:
        json.dump(args.__dict__, f, ensure_ascii=False, indent=4)

    # Model
    model = EdGCL(node_dict, social_adj, inter_adj_train, config=args).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    stopping_args = Stop_args(patience=args.patience, max_epochs=args.epochs)
    early_stopping = EarlyStopping(model, **stopping_args)

    # Training
    model.train()
    epoch_loss = []
    min_loss = float('inf')
    bar = tqdm(range(args.epochs), desc='Training')
    for epoch in bar:
        negatives = negSampling(train_target, train_negatives).to(args.device) # construct negative samples for training
        user, item, social_tensor, collab_tensor, social_ind_tensor, social_com_tensor, collab_ind_tensor, collab_com_tensor = model()
        loss_train = model.compute_loss(user, item, negatives, # recommendation task
                                        collab=collab_tensor, cog_target=train_cognitive, # cognitive diagnosis task
                                        social=social_tensor, lp_target=train_lp, # social link prediction task
                                        social_ind=social_ind_tensor, social_com=social_com_tensor,
                                        collab_ind=collab_ind_tensor, collab_com=collab_com_tensor) # contrastive learning

        optimizer.zero_grad()
        loss_train.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epoch_loss.append(loss_train.item())
        min_loss = min(min_loss, loss_train)
        if min_loss == loss_train:
            best_model = save_path + f'model_{args.seed}.pt'
            torch.save(model.state_dict(), best_model)

        if early_stopping.simple_check(epoch_loss): break # if loss does not decrease, stop training
        bar.set_description(f'Epoch {epoch}, Training loss: {loss_train.item():.4f}')

    # Evaluation
    best_model = save_path + f'model_{args.seed}.pt'
    model.load_state_dict(torch.load(best_model, weights_only=True))
    model.eval()
    with torch.no_grad():
        user, item, _, _, _, _, _, _ = model()
        if args.eval_strategy == 'ramdom':
            hr, ndcg, mrr = model.compute_sample_metric(user, item, test_target_sample)
        else:
            hr, ndcg, mrr = model.compute_all_ranking(user, item, test_target, test_negatives)
        best_user = save_path + f'user_{args.seed}.pt'
        torch.save(user.detach().cpu(), best_user)
    print(f'\n{args.dataset} metric: HR@5: {hr[5]:.4f}, HR@10: {hr[10]:.4f}, NDCG@5: {ndcg[5]:.4f}, NDCG@10: {ndcg[10]:.4f}, MRR: {mrr[10]:.4f}')

    # Save results
    result_file = save_path + 'metric.json'
    if not os.path.exists(result_file):
        with open(result_file, 'w', encoding='utf-8') as f:
            result = {
                f"{args.seed}": [hr[5], hr[10], ndcg[5], ndcg[10], mrr[10]]
            }
            json.dump(result, f, ensure_ascii=False, indent=4)
    else:
        with open(result_file, 'r', encoding='utf-8') as f:
            try:
                result = json.load(f)
            except:
                result = {}
        result[f"{args.seed}"] = [hr[5], hr[10], ndcg[5], ndcg[10], mrr[10]]
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=4)

    print(f'param, best_model, best_user, metric are saved!\n')