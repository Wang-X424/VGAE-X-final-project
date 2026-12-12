"""
linkpred/metrics.py  —  one definition of every metric, shared by all models.

Functions take 2-D tensors (rows = query nodes, cols = candidates) and return
python floats (nan when undefined).
  gpu_avg_row_auc / gpu_all_auc   node-level / global ROC-AUC
  gpu_avg_row_ap  / gpu_all_ap    node-level / global average precision
  gpu_hits_at_k                   hits@k for different k

Note: We should ensure that the input of 'pred' is tensor.
"""

from __future__ import annotations

import torch


def _t(x, device):
    return x if torch.is_tensor(x) else torch.as_tensor(x, device=device)


def gpu_avg_row_auc(truth, pred) -> float:
    if not isinstance(pred, torch.Tensor):
        pred = torch.as_tensor(pred, dtype=torch.float32)
    else:
        pred = pred.float()

    # Ensure truth is a tensor on the same device as pred
    if not isinstance(truth, torch.Tensor):
        truth = torch.as_tensor(truth, dtype=torch.float32, device=pred.device)
    else:
        truth = truth.to(device=pred.device, dtype=torch.float32)

    R, C = truth.shape
    order = pred.argsort(dim=1)
    ranks = torch.empty_like(order, dtype=torch.float32)
    ranks.scatter_(1, order, torch.arange(1, C + 1, device=pred.device, dtype=torch.float32).expand(R, C))
    n_pos = truth.sum(1); n_neg = C - n_pos
    s = (ranks * truth).sum(1)
    auc = (s - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    valid = (n_pos > 0) & (n_neg > 0)
    return float(auc[valid].mean()) if valid.any() else float('nan')


def gpu_avg_row_ap(truth, pred) -> float:
    if not isinstance(pred, torch.Tensor):
        pred = torch.as_tensor(pred, dtype=torch.float32)
    else:
        pred = pred.float()

    # Ensure truth is a tensor on the same device as pred
    if not isinstance(truth, torch.Tensor):
        truth = torch.as_tensor(truth, dtype=torch.float32, device=pred.device)
    else:
        truth = truth.to(device=pred.device, dtype=torch.float32)

    R, C = truth.shape
    order = pred.argsort(dim=1, descending=True)
    ts = torch.gather(truth, 1, order)
    cum = ts.cumsum(1)
    k = torch.arange(1, C + 1, device=pred.device, dtype=torch.float32)
    n_pos = ts.sum(1)
    ap = ((cum / k) * ts).sum(1) / n_pos.clamp(min=1)
    valid = (n_pos > 0) & (n_pos < C)
    return float(ap[valid].mean()) if valid.any() else float('nan')


def gpu_all_auc(truth, pred) -> float:
    pred = torch.as_tensor(pred, dtype=torch.float32)
    truth = torch.as_tensor(truth, dtype=torch.float32, device=pred.device)

    return gpu_avg_row_auc(
        truth.reshape(1, -1),
        pred.reshape(1, -1),
    )


def gpu_all_ap(truth, pred) -> float:
    pred = torch.as_tensor(pred, dtype=torch.float32)
    truth = torch.as_tensor(truth, dtype=torch.float32, device=pred.device)

    return gpu_avg_row_ap(
        truth.reshape(1, -1),
        pred.reshape(1, -1),
    )


# def _per_edge_ranks(truth, pred, filtered=False, row_chunk=None):
#     truth = _t(truth, pred.device)
#     pos = (truth == 1)
#     if int(pos.sum()) == 0:
#         return torch.empty(0, device=pred.device)
#     R, C = pred.shape
#     row_chunk = row_chunk or max(1, int(4_000_000 // max(C, 1)))
#     out = []
#     for a in range(0, R, row_chunk):
#         b = min(a + row_chunk, R)
#         s = pred[a:b]; tm = pos[a:b]
#         if not tm.any():
#             continue
#         if filtered:
#             srt, _ = torch.sort(torch.where(tm, torch.full_like(s, float('-inf')), s), dim=1)
#             n_neg = (~tm).sum(1)
#         else:
#             srt, _ = torch.sort(s, dim=1)
#         r, c = tm.nonzero(as_tuple=True)
#         vals = s[r, c]
#         le = torch.searchsorted(srt[r], vals.unsqueeze(1), right=True).squeeze(1)
#         higher = (n_neg[r] - le) if filtered else (C - le)
#         out.append(higher + 1)
#     return torch.cat(out)


# def gpu_hits_at_k(truth, pred, k, filtered=False) -> float:
#     r = _per_edge_ranks(truth, pred, filtered)
#     return float('nan') if r.numel() == 0 else float((r <= k).float().mean())


# def gpu_mrr(truth, pred, filtered=False) -> float:
#     r = _per_edge_ranks(truth, pred, filtered)
#     return float('nan') if r.numel() == 0 else float((1.0 / r.float()).mean())


def gpu_hits_at_k(A_truth, A_pred, k, filtered=False):
    """
    Per-edge (per-query) Hits@K on GPU

        rank(j* | i) = |{ c : A_pred[i, c] > A_pred[i, j*] }| + 1
        Hits@K = mean over positive edges of  1[rank <= k]

    A_truth  : numpy array OR torch tensor, 2-D (n_rows x n_cols)
    A_pred   : numpy array OR torch tensor
    filtered : if True, only NEGATIVE candidates count toward out-ranking j*
               (KG-style filtered rank); else all candidates count.
    """
    A_pred = torch.as_tensor(A_pred, dtype=torch.float32)

    A_truth = torch.as_tensor(
        A_truth,
        dtype=torch.float32,
        device=A_pred.device,
    )

    pos_mask = (A_truth == 1)
    total = int(pos_mask.sum().item())
    if total == 0:
        return float('nan')

    n_row, n_col = A_pred.shape
    hit = 0

    # chunk over rows to bound the sort buffer (each chunk is r x n_col)
    ROW_CHUNK = max(1, int(4_000_000 // max(n_col, 1)))
    for start in range(0, n_row, ROW_CHUNK):
        end   = min(start + ROW_CHUNK, n_row)
        s     = A_pred[start:end]                      # (r, n_col)
        tmask = pos_mask[start:end]                    # (r, n_col)

        if not tmask.any():
            continue

        if filtered:
            neg_scores = torch.where(tmask, torch.full_like(s, float('-inf')), s)
            sorted_row, _ = torch.sort(neg_scores, dim=1)          # ascending, (r, n_col)
            n_neg = (~tmask).sum(dim=1)                            # (r,) valid negatives per row
        else:
            sorted_row, _ = torch.sort(s, dim=1)                   # ascending, (r, n_col)

        # for each positive entry, count candidates STRICTLY greater than its score
        r_idx, c_idx = tmask.nonzero(as_tuple=True)                # local row, col of positives
        vals = s[r_idx, c_idx]                                     # (P_chunk,) positive scores

        # searchsorted on the sorted row of each positive's row
        rows_sorted = sorted_row[r_idx]                            # (P_chunk, n_col)
        # side='right' -> number of entries <= val; higher = total_candidates - that

        # pessimistic rank/optimistic rank
        # le_count = torch.searchsorted(
        #     rows_sorted, vals.unsqueeze(1), right=False # conservative 
        # ).squeeze(1)                                               # (P_chunk,)

        # if filtered:
        #     higher = n_neg[r_idx] - le_count                       # only negatives are valid
        # else:
        #     higher = n_col - le_count

        # ranks = higher # ranks = higher + 1

        # realistic rank
        le = torch.searchsorted(rows_sorted, vals.unsqueeze(1), right=True).squeeze(1)   # #(<= val)
        lt = torch.searchsorted(rows_sorted, vals.unsqueeze(1), right=False).squeeze(1)  # #(<  val)

        if filtered:
            total_valid = n_neg[r_idx]     
        else:
            total_valid = n_col

        n_gt   = total_valid - le        
        n_ge   = total_valid - lt           
        n_ties = n_ge - n_gt                 
        ranks  = n_gt + (n_ties + 1.0) / 2.0
        hit  += int((ranks <= k).sum().item())

    return hit / total