"""
Data loading + Setup construction.

Produces a fold/run (partition, onlyA feature
imputation, raw adjacency, eval truth, masks, ids).

Two situations, one builder:
  validation fold : in-network = onlyA + both_train ; eval = both_val -> A
  report run      : in-network = onlyA + both(full) ; eval = onlyX   -> A
Node order is always [onlyA, both_net, feat_eval, feat_other].
"""

from __future__ import annotations

import pickle

import numpy as np
import torch

from .base import Setup

EMPTY = np.array([], dtype=np.int64)


# Data loading
def load_dataset(dataset, raw_dir='./data/raw', processed_dir='./processed'):
    X = np.genfromtxt(f'{raw_dir}/covariates_{dataset}.csv', dtype=np.int32, delimiter=',', skip_header=1)
    A = np.genfromtxt(f'{raw_dir}/network_{dataset}.csv',    dtype=np.int32, delimiter=',', skip_header=1)
    perms = np.genfromtxt(f'{processed_dir}/permutations_30_{dataset}.csv', dtype=np.int32, delimiter=',')
    return X, A, perms


def cvsplits_path(dataset, n_folds, prop, processed_dir='./processed'):
    return f'{processed_dir}/cvsplits_{dataset}_{n_folds}folds_prop{prop}.txt'


def load_cvsplits(dataset, n_folds, prop, processed_dir='./processed'):
    with open(cvsplits_path(dataset, n_folds, prop, processed_dir), 'rb') as f:
        return pickle.load(f)


def permute(dataRaw_X, dataRaw_A, ind_perm):
    return dataRaw_X[ind_perm, :], dataRaw_A[np.ix_(ind_perm, ind_perm)]


# Setup builder
def build_setup(data_X_perm, data_A_perm,
                num_onlyA, num_both_net, num_feat_eval, num_feat_other, device) -> Setup:
    X_dim = data_X_perm.shape[1]
    num_onlyA, num_both_net = np.asarray(num_onlyA), np.asarray(num_both_net)
    num_feat_eval, num_feat_other = np.asarray(num_feat_eval), np.asarray(num_feat_other)

    num_train = np.concatenate((num_onlyA, num_both_net, num_feat_eval, num_feat_other))
    n_oA, n_bn, n_fe = len(num_onlyA), len(num_both_net), len(num_feat_eval)
    n = len(num_train)

    id_onlyA = np.arange(n_oA)
    id_both  = np.arange(n_oA, n_oA + n_bn)
    id_eval  = np.arange(n_oA + n_bn, n_oA + n_bn + n_fe)
    id_rest  = np.arange(n_oA + n_bn + n_fe, n) 
    id_onlyX = np.concatenate((id_eval, id_rest))
    id_A = np.concatenate((id_onlyA, id_both))
    id_X = np.concatenate((id_both, id_onlyX))
    iu = np.triu_indices(len(id_A), k=1)

    data_X_all = data_X_perm[num_train, :]
    data_A_all = data_A_perm[np.ix_(num_train, num_train)]
    data_X_obs = data_X_all[id_X, :]
    data_A_obs = data_A_all[np.ix_(id_A, id_A)].astype(np.float32)

    ep = (data_A_obs.sum() / 2.0) / (data_A_obs.shape[0] * (data_A_obs.shape[0] - 1) / 2.0 + 1e-12)
    logit_edge_prob = float(np.log(ep / (1.0 - ep + 1e-12) + 1e-12))

    # onlyA feature imputation from in-network "both" neighbours
    _mean = np.mean(data_X_obs, axis=0)
    _more = np.concatenate((_mean.reshape(1, X_dim), data_X_obs[:len(id_both), :]))
    _avg = data_A_obs[np.ix_(id_onlyA, id_both)]
    _no = 1 * (np.sum(_avg, axis=1) == 0)
    _avg = np.concatenate((_no.reshape(len(id_onlyA), 1), _avg), axis=1)
    _D = 1.0 / np.sum(_avg, axis=1)
    _X_onlyA = np.matmul(np.matmul(np.diag(_D), _avg), _more)
    data_X_fill = np.concatenate((_X_onlyA, data_X_obs)).astype(np.float32)

    mc = np.tile(np.arange(len(id_A)), (len(id_A), 1))
    mask = np.transpose(mc) < mc

    return Setup(
        X_dim=X_dim, device=device,
        t_X_fill=torch.tensor(data_X_fill, dtype=torch.float32, device=device),
        t_X_obs =torch.tensor(data_X_obs,  dtype=torch.float32, device=device),
        t_A_obs =torch.tensor(data_A_obs,  dtype=torch.float32, device=device),
        t_mask  =torch.tensor(mask,        dtype=torch.bool,    device=device),
        data_A_obs=data_A_obs, data_A_all=data_A_all, logit_edge_prob=logit_edge_prob,
        id_onlyA=id_onlyA, id_both=id_both, id_A=id_A, id_X=id_X,
        id_onlyX=id_onlyX, id_eval=id_eval, iu=iu,
    )


def build_validation_fold(data_X_perm, data_A_perm, fold, device) -> Setup:
    return build_setup(data_X_perm, data_A_perm,
                       fold['num_onlyA'], fold['num_both_train'],
                       fold['num_both_val'], fold['num_onlyX'], device)


def build_report_run(data_X_perm, data_A_perm, fold, device) -> Setup:
    return build_setup(data_X_perm, data_A_perm,
                       fold['num_onlyA'], fold['num_both'],
                       fold['num_onlyX'], EMPTY, device)
