import torch
import scipy.sparse as sp
import numpy as np

def preprocess_adj(A):
    if A.is_sparse:
        degree = torch.sparse.sum(A, dim=1).to_dense()
    else:
        degree = torch.sum(A, dim=1)
    D_inv_sqrt = torch.pow(degree, -0.5).flatten()
    D_inv_sqrt[torch.isinf(D_inv_sqrt)] = 0.
    D_inv_sqrt = torch.diag(D_inv_sqrt)
    normalized_A = D_inv_sqrt @ A @ D_inv_sqrt
    return normalized_A

def laplacial_pe(A_hat, pe_dim, device='cpu'):
    A_hat_csr = sp.csr_matrix(A_hat.detach().cpu().numpy())
    L = sp.eye(A_hat.shape[0]) - A_hat_csr

    EigVal, EigVec = sp.linalg.eigs(L, k=pe_dim+1, which='SR', tol=1e-2)
    EigVec = EigVec[:, EigVal.argsort()]
    lap_pe = torch.from_numpy(EigVec[:,1:pe_dim+1].real).float().to(device)
    return lap_pe

