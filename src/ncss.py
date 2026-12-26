"""NCSS: noise-calibrated spectral smoothing, the graphon estimator of GDM-GCN.

  Stage 1   keep the eigencomponents of A with |eigenvalue| >= tau, where
            tau = (2 + eta) * sigma_hat * sqrt(n),  sigma_hat = sqrt(p_hat (1 - p_hat)),  p_hat = mean(A),
            reconstruct, and clip to [0, 1]  ->  P_tilde (diagonal kept).
  Stage 2   neighborhood smoothing on P_tilde: node dissimilarities are read from P_tilde P_tilde / n,
            each node averages the rows of P_tilde over the nodes below the h-quantile of its
            dissimilarities (strict rule, h = sqrt(log n / n); an empty neighborhood gives a zero row),
            and the result is symmetrized, clipped to [0, 1], and given a zero diagonal  ->  P_ncss.

eta = 0.01 throughout.  `ncss(A, backend="gpu")` is the float32 code path used for every graph in
the paper; it also runs on a CPU (device="cpu").  backend="cpu" is a float64 reference implementation.
"""

import numpy as np
import scipy.sparse as sp


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def to_dense_sym_binary(A):
    """Coerce input to a dense float64 symmetric binary hollow matrix (is.binAdj)."""
    if sp.issparse(A):
        A = A.toarray()
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square")
    A = (A > 0).astype(np.float64)
    A = np.maximum(A, A.T)          # symmetrize (union)
    np.fill_diagonal(A, 0.0)        # hollow
    return A


def _to_sparse_binary(A):
    """CSR binary symmetric hollow adjacency (for the eigsh paths)."""
    if sp.issparse(A):
        As = A.tocsr().astype(np.float64)
        As = As.maximum(As.T)
        As.setdiag(0.0)
        As.eliminate_zeros()
        As.data[:] = 1.0
    else:
        As = sp.csr_matrix(to_dense_sym_binary(A))
    return As


def _bernoulli_sigma(n, nnz):
    """sigma_hat = sqrt(d(1-d)) with d = mean(A) = nnz / n^2."""
    d = nnz / float(n * n)
    return float(np.sqrt(max(d * (1.0 - d), 1e-12)))


# --------------------------------------------------------------------------- #
# Neighbourhood-smoothing kernel (the engine shared by NS and NCSS)
# --------------------------------------------------------------------------- #
def ns_core(target, signal):
    """Neighbourhood-smoothing selection on `signal`, averaging `target` (CPU, exact).

        D[i,j]     = max_{k != i,j} |signal[i,k] - signal[j,k]|          (dissimilarity)
        h          = sqrt(log n / n)                                     (bandwidth)
        kernel[i,] = ( D[i,] < quantile(D[i,], h) ) / |N_i|             (strict-< quantile)
        P          = (kernel @ target), symmetrised, zero-diagonal, clipped to [0,1].

    `ns_core(P_tilde, P_tilde@P_tilde/n)` is NCSS Stage 2.
    """
    target = np.asarray(target, dtype=float)
    sig = np.asarray(signal, dtype=float)
    n = target.shape[0]
    D = np.zeros((n, n))
    for i in range(n):
        diff = np.abs(sig[i][None, :] - sig)
        diff[:, i] = 0.0                 # exclude k = i
        np.fill_diagonal(diff, 0.0)      # exclude k = j
        D[i] = diff.max(axis=1)
    h = np.sqrt(np.log(n) / n)
    kernel = np.zeros((n, n))
    for i in range(n):
        kernel[i] = (D[i] < np.quantile(D[i], h)).astype(float)   # R type-7 == numpy 'linear'
    kernel = kernel / (kernel.sum(axis=1, keepdims=True) + 1e-10)
    P = kernel @ target
    P = (P + P.T) / 2.0
    np.fill_diagonal(P, 0.0)
    return np.clip(P, 0.0, 1.0)


def ns_core_gpu(target, signal, device="cuda", dtype="float32", tile=None,
                tile_mem_gb=1.0, q_block=1024, verbose=False):
    """GPU-tiled, memory-bounded version of `ns_core` (numerically identical up to float32).

    Only `signal` (D pass) then `target` (kernel pass) ever live on the GPU, one at a time,
    so peak GPU memory is ~one n*n matrix plus a single (tile, tile, n) work block.
    """
    import torch

    td = torch.float32 if dtype == "float32" else torch.float64
    nb = 4 if dtype == "float32" else 8
    np_dt = np.float32 if dtype == "float32" else np.float64
    dev = torch.device(device)

    sig_np = np.ascontiguousarray(signal, dtype=np_dt)
    n = sig_np.shape[0]
    sig_t = torch.from_numpy(sig_np).to(dev, td)
    del sig_np
    if tile is None:
        tile = int(np.sqrt(tile_mem_gb * 1e9 / (n * nb)))
        tile = int(np.clip(tile, 32, 1024))

    D = np.empty((n, n), dtype=np_dt)
    ar = torch.arange(n, device=dev)
    for s in range(0, n, tile):
        e = min(s + tile, n)
        gi = ar[s:e]
        for t in range(s, n, tile):
            u = min(t + tile, n)
            gj = ar[t:u]
            diff = (sig_t[s:e].unsqueeze(1) - sig_t[t:u].unsqueeze(0)).abs_()
            diff[torch.arange(e - s, device=dev), :, gi] = 0.0   # exclude k=i
            diff[:, torch.arange(u - t, device=dev), gj] = 0.0   # exclude k=j
            block = diff.amax(dim=2)
            del diff
            blk = block.cpu().numpy()
            D[s:e, t:u] = blk
            if t != s:
                D[t:u, s:e] = blk.T
        if verbose:
            print(f"  [ns_core_gpu] D rows {e}/{n} (tile={tile})", flush=True)
    del sig_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    h = float(np.sqrt(np.log(n) / n))
    tgt_t = torch.from_numpy(np.ascontiguousarray(target, dtype=np_dt)).to(dev, td)
    P = np.empty_like(D)
    for s in range(0, n, q_block):
        e = min(s + q_block, n)
        Dblk = torch.from_numpy(D[s:e]).to(dev, td)
        q = torch.quantile(Dblk, h, dim=1, interpolation="linear")
        kern = (Dblk < q[:, None]).to(td)
        kern /= (kern.sum(dim=1, keepdim=True) + 1e-10)
        P[s:e] = (kern @ tgt_t).cpu().numpy()
        del Dblk, kern
    del D, tgt_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    P = (P + P.T) / 2.0
    np.fill_diagonal(P, 0.0)
    np.clip(P, 0.0, 1.0, out=P)
    return P


# --------------------------------------------------------------------------- #
# NCSS Stage 1: calibrated spectral thresholding -> P_tilde
# --------------------------------------------------------------------------- #
def ncss_stage1_dense(A, eta=0.01, zero_diag=True):
    """Calibrated spectral thresholding on a dense binary A (full SVD).  (P, rank, thr)."""
    A_dense = to_dense_sym_binary(A)
    n = A_dense.shape[0]
    sigma = _bernoulli_sigma(n, int((A_dense > 0).sum()))
    U, s, Vt = np.linalg.svd(A_dense, full_matrices=False)
    thr = (2.0 + eta) * sigma * np.sqrt(n)
    keep = s >= thr
    P = (U[:, keep] * s[keep]) @ Vt[keep, :]
    P = (P + P.T) / 2.0
    P = np.clip(P, 0.0, 1.0)
    if zero_diag:
        np.fill_diagonal(P, 0.0)
    return P, int(keep.sum()), float(thr)


def _ncss_stage1_factors(A, eta=0.01, k0=64, kmax=None, verbose=False):
    """Supra-threshold eigenpairs (Vk, lk) of A under the calibrated threshold (eigsh)."""
    from scipy.sparse.linalg import eigsh

    As = _to_sparse_binary(A)
    n = As.shape[0]
    sigma = _bernoulli_sigma(n, As.nnz)
    thr = (2.0 + eta) * sigma * np.sqrt(n)
    if kmax is None:
        kmax = min(n - 1, 3000)
    k = min(max(k0, 1), n - 1)
    while True:
        vals, vecs = eigsh(As, k=k, which="LM")
        order = np.argsort(-np.abs(vals))
        vals, vecs = vals[order], vecs[:, order]
        if np.abs(vals[-1]) < thr or k >= kmax:
            break
        k = min(2 * k, kmax)
        if verbose:
            print(f"  [ncss_stage1] growing k -> {k}", flush=True)
    keep = np.abs(vals) >= thr
    return vecs[:, keep], vals[keep], {"thr": float(thr), "rank": int(keep.sum()),
                                       "k_used": int(k), "sigma": sigma}


# --------------------------------------------------------------------------- #
# NCSS (full): Stage 1 + neighbourhood smoothing on the denoised matrix -> P_ncss
# --------------------------------------------------------------------------- #
def ncss(A, eta=0.01, backend="cpu", device="cuda", dtype="float32",
         tile_mem_gb=1.0, verbose=False):
    """Full NCSS estimate P_ncss.

    backend="cpu" : dense Stage-1 SVD + numpy ns_core  (exact reference; small/medium n).
    backend="gpu" : eigsh Stage-1 + GPU-tiled ns_core  (scales to ~34k nodes).

    Returns (P_ncss, info={'param': thr, 'rank': rank}).
    """
    if backend == "gpu":
        import torch

        Vk, lk, info = _ncss_stage1_factors(A, eta=eta, verbose=verbose)
        td = torch.float32 if dtype == "float32" else torch.float64
        np_dt = np.float32 if dtype == "float32" else np.float64
        dev = torch.device(device)
        Vt = torch.from_numpy(Vk.astype(np_dt)).to(dev, td)
        lkt = torch.from_numpy(lk.astype(np_dt)).to(dev, td)
        Pu = (Vt * lkt) @ Vt.T            # denoised matrix P_tilde (diagonal kept), clipped
        Pu.clamp_(0.0, 1.0)
        n = Pu.shape[0]
        sig = (Pu @ Pu) / n               # NS selection signal on the denoised matrix
        Pu_np = Pu.cpu().numpy()
        sig_np = sig.cpu().numpy()
        del Vt, lkt, Pu, sig
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        P = ns_core_gpu(target=Pu_np, signal=sig_np, device=device, dtype=dtype,
                        tile_mem_gb=tile_mem_gb, verbose=verbose)
        return P, {"param": info["thr"], "rank": info["rank"]}

    A_dense = to_dense_sym_binary(A)
    n = A_dense.shape[0]
    Pu, rank, thr = ncss_stage1_dense(A_dense, eta=eta, zero_diag=False)  # keep diagonal for NS
    P = ns_core(target=Pu, signal=(Pu @ Pu) / n)
    return P, {"param": thr, "rank": rank}
