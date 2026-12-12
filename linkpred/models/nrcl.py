"""
linkpred/models/nrcl.py  —  NRCL (Noise-resilient Representation Consensus
Learning), a CLASSICAL (non-gradient-loop) cross-view link-prediction baseline.

Reference
    Wei, Xu, Cao, Yu. "Cross View Link Prediction by Learning Noise-resilient
    Representation Consensus." WWW 2017.

Why it fits this task
    NRCL is built for exactly our partition: it learns a link-based embedding U^g
    for nodes that have edges (O^g = onlyA + both) and an attribute projection
    U^a = X W for nodes that have features (O^a = both + onlyX), tied together by
    a consensus term on the shared "both" nodes (O^s). Cross-view scoring
    s_ij = <U^g_i, U^a_j> then ranks attribute-only (onlyX) nodes against
    in-network (id_A) nodes — i.e. our onlyX -> A evaluation. Being covariate
    aware, it does not degenerate on the edgeless onlyX rows.

This is a ClassicalLinkPredModel: the pipeline calls fit() once (all internal
optimization lives here), then predict_A(). Pure numpy + scipy, no torch.

To use: add to linkpred/models/__init__.py:
    from .nrcl import NRCL
    MODELS = {..., 'nrcl': NRCL}
"""

from __future__ import annotations

import itertools
from typing import Dict, List
# import warnings
# from sklearn.exceptions import ConvergenceWarning
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from sklearn.linear_model import MultiTaskLasso

from ..base import ClassicalLinkPredModel, Setup


def _to_numpy(t) -> np.ndarray:
    """Accept a torch tensor or ndarray, return a float64 ndarray."""
    arr = t.detach().cpu().numpy() if hasattr(t, 'detach') else np.asarray(t)
    return arr.astype(np.float64, copy=False)

def _nz_rows(W: np.ndarray) -> np.ndarray:
    """Indices of the rows of W that are not identically zero.

    L_{2,1} + coordinate descent gives EXACT zeros, so a strict `> 0` test is
    right here (no tolerance needed) and lets us skip most of X^s @ W."""
    return np.flatnonzero(np.einsum('ij,ij->i', W, W) > 0.0)

class NRCL(ClassicalLinkPredModel):
    # selection settings (inherits GRADIENT_BASED=False, N_ITER=1, PATIENCE=None)
    PRIMARY = 'avg_ap'

    @classmethod
    def hparam_grid(cls) -> Dict[str, List[Dict]]:
        """A compact, faithful grid. The paper searches
            alpha in {0.01,0.1,1,10}, lambda_a/alpha in {10,20,30},
            lambda_g in {5,10,15,20}. We expand it as dataset-specific.
        Note lambda_a_ratio == lambda_a/alpha is what enters the W subproblem
        (Eq 26), so we parametrize that directly (decoupled from alpha)."""

        base = dict(loss='huber', n_neg=2, m=50,
                    outer_iter=50, inner_maxiter=300, w_iter=2000, seed=0)

        grid = {
            'citeseer': {
            'alpha':          [0.01, 0.1, 1.0],
            'lambda_g':       [0.01, 0.1, 1.0], # 0.01, 0.1, 1.0
            'lambda_a_ratio': [0.1, 1.0, 10.0],
        },
            'cora': {                       
            'alpha':          [0.01, 0.1, 1.0],
            'lambda_g':       [0.01, 0.1, 1.0],
            'lambda_a_ratio': [0.1, 1.0, 10.0],
        },
            'flickr': {                 
            'alpha':          [0.01, 0.1, 1.0],
            'lambda_g':       [15,0, 20.0, 25.0],
            'lambda_a_ratio': [10.0, 15.0, 20.0],
        }, 
        }

        def expand(g):
            keys = list(g)
            return [{**base, **dict(zip(keys, v))}
                    for v in itertools.product(*g.values())]

        return {ds: expand(g) for ds, g in grid.items()}

    def fit(self) -> None:
        s: Setup = self.setup
        hp = self.hparams_
        m            = int(hp.get('m', 50))
        loss         = str(hp.get('loss', 'huber'))
        n_neg        = int(hp.get('n_neg', 2))
        alpha        = float(hp.get('alpha', 1.0))
        lambda_g     = float(hp.get('lambda_g', 1.0))
        lam_a_ratio  = float(hp.get('lambda_a_ratio', 5.0))
        outer_iter   = int(hp.get('outer_iter', 6))
        inner_maxit  = int(hp.get('inner_maxiter', 80))
        w_iter       = int(hp.get('w_iter', 2000))
        verbose      = bool(hp.get('verbose', False)) # test or not
        rng = np.random.RandomState(int(hp.get('seed', 0)))

        A = _to_numpy(s.data_A_obs)                 # (n_A, n_A) adjacency over id_A
        n_A = A.shape[0]
        n_onlyA = len(s.id_onlyA)
        n_both = len(s.id_both)
        both_idx = np.arange(n_onlyA, n_A)          # both nodes inside U^g / A

        X_all = _to_numpy(s.t_X_obs)                # (len(id_X), D), id_X = [both, onlyX]
        # F-contiguous: MultiTaskLasso's CD walks X column-by-column, and sklearn
        # would otherwise re-copy X on every fit() call.
        X_both = np.asfortranarray(X_all[:n_both])   # X^s
        self._X_onlyX = X_all[n_both:]               # features of onlyX rows (eval + rest)
        D = X_all.shape[1]

        # ranking triplets Omega: anchor i, positive j (edge), negative k
        ei, ej = np.nonzero(A)                       # directed edges (A symmetric)
        if ei.size == 0:                             # degenerate: no edges
            self._Ug = np.zeros((n_A, m))
            self._W = np.zeros((D, m))
            return
        i_arr = np.repeat(ei, n_neg)
        j_arr = np.repeat(ej, n_neg)
        k_arr = rng.randint(0, n_A, size=i_arr.size)
        bad = (A[i_arr, k_arr] > 0) | (k_arr == i_arr)
        for _ in range(3):                           # resample contaminated negatives
            if not bad.any():
                break
            k_arr[bad] = rng.randint(0, n_A, size=int(bad.sum()))
            bad = (A[i_arr, k_arr] > 0) | (k_arr == i_arr)

        # --- Precompute sparse incidence matrices for the gradient scatter ------
        # P_* has shape (n_A, |Omega|): column t is a one-hot on the target node,
        # so P_* @ V accumulates the |Omega| per-triplet rows of V onto node rows
        # (== np.add.at semantics, but vectorised and cache-friendly).
        # We fold Pj and Pk into Pjk = Pj - Pk (see PERFORMANCE NOTES 1).
        nnz  = i_arr.size
        col  = np.arange(nnz)
        ones = np.ones(nnz)
        Pi  = coo_matrix((ones, (i_arr, col)), shape=(n_A, nnz)).tocsr()
        Pj  = coo_matrix((ones, (j_arr, col)), shape=(n_A, nnz)).tocsr()
        Pk  = coo_matrix((ones, (k_arr, col)), shape=(n_A, nnz)).tocsr()
        Pjk = (Pj - Pk).tocsr()
        Pjk.eliminate_zeros()   # a triplet with j == k contributes nothing; drop it
        del Pj, Pk

        # --- Persistent scratch for obj_grad: zero allocation per call ----------
        # (see PERFORMANCE NOTES 2; must be passed as default args into the closure)
        B1 = np.empty((nnz, m))     # Ui           -> gi
        B2 = np.empty((nnz, m))     # Uj -> Uj-Uk  -> g_anchor
        B3 = np.empty((nnz, m))     # Uk (scratch)

        # alternating optimization (Algorithm 1)
        U = rng.standard_normal((n_A, m)) * 0.1      # U^g init
        W = np.zeros((D, m))                         # W init (paper: 0)
        W_est = None                                 # MultiTaskLasso, warm-started

        outer_tol = 1e-3 ##
        eps = 1e-8
        rel_U = rel_W = float('nan')

        for outer in range(outer_iter):
            U_prev, W_prev = U, W

            # attribute rep of the "both" nodes (fixed during the U-step).
            # W is row-sparse -> touch only its nonzero rows (PERFORMANCE NOTE 4).
            nzr = _nz_rows(W)
            Ua_both = (X_both[:, nzr] @ W[nzr]) if nzr.size else np.zeros((n_both, m))

            def obj_grad(uvec, Ua_both=Ua_both, B1=B1, B2=B2, B3=B3):
                Uc = uvec.reshape(n_A, m)

                np.take(Uc, i_arr, axis=0, out=B1)          # B1 = U_i
                np.take(Uc, j_arr, axis=0, out=B2)          # B2 = U_j
                np.take(Uc, k_arr, axis=0, out=B3)          # B3 = U_k
                B2 -= B3                                    # B2 = U_j - U_k
                sijk = np.einsum('ij,ij->i', B1, B2)        # s_ij - s_ik

                if loss == 'log':                           # P-NRCL: -log sigmoid(s)
                    f = float(np.logaddexp(0.0, -sijk).sum())
                    g = 1.0 / (1.0 + np.exp(-sijk)) - 1.0   # dl/ds = sigmoid(s) - 1
                else:                                       # MM-NRCL: Huber (Eq 9)
                    t = np.clip(sijk - 2.0, -2.0, 0.0)      # branch-free (NOTE 3)
                    f = 0.25 * float(t @ t) + float(np.maximum(-sijk, 0.0).sum())
                    g = 0.5 * t                             # == clip(0.5*(s-2), -1, 0)

                # gradient scatter (Eq 25) via sparse incidence matmuls.
                # d s/d U_j = +U_i ; d s/d U_k = -U_i ; d s/d U_i = U_j - U_k
                gcol = g[:, None]
                B1 *= gcol                                  # B1 = gi        (in place)
                B2 *= gcol                                  # B2 = g_anchor  (in place)
                grad = Pjk @ B1 + Pi @ B2                   # (n_A, m), dense

                f += lambda_g * float(uvec @ uvec)          # lambda_g ||U||_F^2
                grad += (2.0 * lambda_g) * Uc
                diff = Uc[both_idx] - Ua_both               # consensus on O^s (Eq 24)
                f += alpha * float(np.einsum('ij,ij->', diff, diff))
                grad[both_idx] += (2.0 * alpha) * diff
                return f, grad.ravel()

            # L-BFGS is warm-started here: it restarts from the previous U.
            res = minimize(obj_grad, U.ravel(), jac=True, method='L-BFGS-B',
               options={'maxiter': inner_maxit, 'maxfun': inner_maxit,
                        'ftol': 1e-4, 'gtol': 1e-4})
            # res = minimize(obj_grad, U.ravel(), jac=True, method='L-BFGS-B',
            #                options={'maxiter': inner_maxit})
            if verbose:
                gmax = np.abs(res.jac).max()
                print(f'  [nrcl] outer {outer}: lbfgs_nit={res.nit}/{inner_maxit} '
                  f'status={res.status} gmax={gmax:.3e} f={res.fun:.3e} '
                  f'msg="{res.message}"', flush=True)
            U = res.x.reshape(n_A, m)

            # fix U^g, update W by solving Eq 26 (warm-started across outers)
            w_tol_this = 1e-2 if outer == 0 else 1e-3
            W, W_est = self._solve_W(X_both, U[both_idx], lam_a_ratio, w_iter, w_tol_this, est=W_est)

            if verbose:
                print(f'  [nrcl] outer {outer:3d}: '
                      f'nnz-rows={_nz_rows(W).size}/{W.shape[0]} '
                      f'||W||_F={np.linalg.norm(W):.3e} '
                      f'lbfgs_nit={res.nit}/{inner_maxit} '
                      f'cd_iter={W_est.n_iter_} gap={W_est.dual_gap_:.3e}', flush=True)

            if outer > 0:
                rel_U = np.linalg.norm(U - U_prev) / (np.linalg.norm(U_prev) + eps)
                rel_W = np.linalg.norm(W - W_prev) / (np.linalg.norm(W_prev) + eps)
                if max(rel_U, rel_W) < outer_tol:
                    if verbose:
                        print(f'[nrcl] converged at outer={outer}/{outer_iter} '
                              f'(relU={rel_U:.2e}, relW={rel_W:.2e}, tol={outer_tol})',
                              flush=True)
                    break
        else:
            if verbose:
                print(f'[nrcl] hit outer_iter={outer_iter} without converging '
                      f'(relU={rel_U:.2e}, relW={rel_W:.2e}, tol={outer_tol})',
                      flush=True)

        self._Ug = U
        self._W = W


    @staticmethod
    def _solve_W(Xs, Us, lam, max_iter, tol=1e-4, est=None):
        """Solve Eq (26): min_W ||Us - Xs W||_F^2 + lam ||W||_{2,1}.

        The paper's Algorithm 2 is an eps-smoothed IRLS for this convex problem.
        It is exactly glmnet's family="mgaussian" with alpha=1 (group lasso across
        responses, per predictor), i.e. sklearn's MultiTaskLasso, which solves it by
        coordinate descent -- same objective, exact zeros, no (D x D) factorization.

        sklearn objective: (1/(2 n_s)) ||Y - X W||_F^2 + alpha ||W||_{2,1}
        => alpha = lam / (2 n_s).  coef_ is (m, D), so W = coef_.T.
        """
        n_s = Xs.shape[0]
        alpha_sk = lam / (2.0 * n_s)
        if est is None:
            est = MultiTaskLasso(alpha=alpha_sk, fit_intercept=False,
                                    tol=tol, max_iter=max_iter, warm_start=True)
        est.set_params(alpha=alpha_sk)
        est.fit(Xs, Us)
        # with warnings.catch_warnings():
        #     warnings.simplefilter('ignore', ConvergenceWarning)
        #     est.fit(Xs, Us)
        return est.coef_.T.copy(), est

    # computationally heavy
    # def _solve_W(XtX, Xs, Us, lam, max_iter, tol=1e-4, eps=1e-8):
    #     """Reweighted least squares for  min ||Us - Xs W||^2 + lam ||W||_{2,1}
    #     (Algorithm 2): W = (Xs^T Xs + lam E)^{-1} Xs^T Us, E = diag(1/(2||W_i||)).
    #     Stops on relative Frobenius change in W < tol, or after max_iter steps."""
    #     D = Xs.shape[1]
    #     XtU = Xs.T @ Us
    #     E = np.ones(D)
    #     W = np.zeros((D, Us.shape[1]))
    #     di = np.diag_indices(D)
    #     for t in range(max_iter):
    #         W_prev = W
    #         Areg = XtX.copy()
    #         Areg[di] += lam * E
    #         W = np.linalg.solve(Areg, XtU)
    #         row_norm = np.sqrt((W * W).sum(axis=1)) + eps
    #         E = 1.0 / (2.0 * row_norm)
    #         rel = np.linalg.norm(W - W_prev) / (np.linalg.norm(W_prev) + eps)
    #         if t > 0 and rel < tol:          # skip t=0: W_prev is all zeros
    #             break
    #     return W


    def predict_A(self) -> np.ndarray:
        s: Setup = self.setup
        n = s.data_A_all.shape[0]
        A_pred = np.zeros((n, n), dtype=np.float64)

        # W is row-sparse: skip the zero rows of the (n_onlyX, D) x (D, m) product.
        nzr = _nz_rows(self._W)
        if nzr.size:
            Ua_onlyX = self._X_onlyX[:, nzr] @ self._W[nzr]   # attribute emb. of onlyX
            scores = Ua_onlyX @ self._Ug.T                    # (n_onlyX, n_A) cross-view
            A_pred[np.ix_(s.id_onlyX, s.id_A)] = scores       # covers id_eval x id_A
        return A_pred