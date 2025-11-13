import os
import sys
import argparse
import numpy as np
import cupy as cp
from scipy.linalg import expm
from mpi4py import MPI
from tqdm import tqdm
from cluster_utility import *

# ------------------------------
# Defaults
# ------------------------------
d = 4          # local Hilbert space before displacement
dd = 10        # local Hilbert space after displacement
chi = 100      # bond dimension
N = 10000      # total samples per mode
n = 1000       # batch size (reduce if OOM)

# ------------------------------
# Helpers
# ------------------------------

def destroy(inputs: int):
    data = np.sqrt(np.arange(1, inputs, dtype='complex64'))
    return np.diag(data, 1)


def batch_displaces(dim: int, alpha_batch: np.ndarray):
    """Return displacement operators for each alpha in this batch.
    alpha_batch: shape (B,)
    returns: (B, dim, dim) numpy complex64
    NOTE: This uses SciPy's expm on CPU and can be heavy for large B.
    Consider replacing with torch.linalg.matrix_exp on GPU for speed.
    """
    B = alpha_batch.shape[0]
    a = destroy(dim)
    a_h = np.conj(a).T
    a = np.repeat(a[np.newaxis], B, axis=0)
    a_h = np.repeat(a_h[np.newaxis], B, axis=0)
    alpha = alpha_batch.reshape(-1, 1, 1)
    return expm(alpha * a_h - np.conj(alpha) * a)


def batch_mu_to_alpha(mu: np.ndarray, hbar: float = 2.0):
    M = mu.shape[1] // 2
    return (mu[:, :M] + 1j * mu[:, M:]) / np.sqrt(2 * hbar)

# ------------------------------
# Per-batch kernels (single batch, pipeline-friendly)
# ------------------------------

def step_first_batch(disp_B_dd_dd_cp: cp.ndarray, Gamma_cp: cp.ndarray, Lambda_right_cp: cp.ndarray):
    """Process the global first mode for a single batch.
    Inputs (on GPU):
      disp_B_dd_dd_cp: (B, dd, dd)
      Gamma_cp: (chi, chi, dd)
      Lambda_right_cp: (chi,)
    Returns:
      send_tensor_np: (B, chi) numpy complex64 to pass to next mode
      n_ph_np: (B,) numpy int (samples)
    """
    chi_local = Gamma_cp.shape[0]
    B = disp_B_dd_dd_cp.shape[0]

    Gamma_sum = cp.sum(Gamma_cp, axis=0)  # (chi, dd)

    rand_thr = cp.asarray(np.random.rand(B, 1))
    tmp = cp.einsum('mj,Bkj->Bmk', Gamma_sum, disp_B_dd_dd_cp)  # (B, chi, dd)
    pre = cp.copy(tmp)
    abs2 = cp.abs(tmp) ** 2

    # probs: (B, dd)
    probs = [cp.dot(abs2[:, :, j], (Lambda_right_cp ** 2)) for j in range(dd)]
    probs = cp.asarray(probs).T
    probs = probs / cp.sum(probs, axis=1)[:, None]
    cum = cp.cumsum(probs, axis=1)
    n_ph = cp.sum(cp.repeat(rand_thr, dd, axis=1) > cum, axis=1)

    # selection matrix and message to next mode (GPU)
    sel = cp.zeros((B, dd), dtype=cp.float32)
    for j in range(dd):
        idx = cp.where(n_ph == j)[0]
        if idx.size > 0:
            sel[idx, j] = 1.0
    msg = cp.einsum('BmP,BP->Bm', pre, sel)  # (B, chi)

    # normalize by magnitude max to avoid overflow
    denom = cp.max(cp.abs(msg))
    denom = cp.maximum(denom, cp.asarray(1e-6))
    msg = msg / denom

    return cp.asnumpy(msg), cp.asnumpy(n_ph)


def step_middle_batch(pre_in_np: np.ndarray,
                      disp_B_dd_dd_cp: cp.ndarray,
                      Gamma_cp: cp.ndarray,
                      Lambda_right_cp: cp.ndarray,
                      Lambda_left_cp: cp.ndarray,
                      is_last: bool):
    """Process a generic middle/last mode for a single batch.
    pre_in_np: (B, chi) numpy complex64 from previous mode
    Returns: (send_tensor_np or None, n_ph_np)
    """
    B = disp_B_dd_dd_cp.shape[0]
    Gflat = Gamma_cp.reshape(chi, chi * dd)

    pre = cp.asarray(pre_in_np, dtype=cp.complex64)

    tmp = (pre * Lambda_left_cp) @ Gflat  # (B, chi*dd)
    tmp = tmp.reshape(B, chi, dd)
    tmp = cp.einsum('Bmj,Bkj->Bmk', tmp, disp_B_dd_dd_cp)
    pre_next = cp.copy(tmp)
    abs2 = cp.abs(tmp) ** 2

    probs = []
    for j in range(dd):
        if is_last:
            probs.append(abs2[:, 0, j])
        else:
            probs.append(cp.dot(abs2[:, :, j], (Lambda_right_cp ** 2)))
    probs = cp.asarray(probs).T

    rand_thr = cp.asarray(np.random.rand(B, 1))
    probs = probs / cp.sum(probs, axis=1)[:, None]
    cum = cp.cumsum(probs, axis=1)
    n_ph = cp.sum(cp.repeat(rand_thr, dd, axis=1) > cum, axis=1)

    if is_last:
        return None, cp.asnumpy(n_ph)

    sel = cp.zeros((B, dd), dtype=cp.float32)
    for j in range(dd):
        idx = cp.where(n_ph == j)[0]
        if idx.size > 0:
            sel[idx, j] = 1.0
    msg = cp.einsum('BmP,BP->Bm', pre_next, sel)  # (B, chi)

    denom = cp.max(cp.abs(msg))
    denom = cp.maximum(denom, cp.asarray(1e-6))
    msg = msg / denom

    return cp.asnumpy(msg), cp.asnumpy(n_ph)

# ------------------------------
# Main (pipeline, outer loop over batches)
# ------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpn', type=int, default=2, help='GPUs per node (e.g., 2 for two L40S)')
    parser.add_argument('--nmodes', type=int, default=30000, help='Total optical modes')
    parser.add_argument('--data_root', type=str, default=None, help='Root dir for data (Gamma/Lambda)')
    parser.add_argument('--iters', type=int, default=1, help='Repeat whole sampling pipeline')
    args = parser.parse_args()

    # MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # GPU binding
    cp.cuda.Device(rank % args.gpn).use()

    # Paths
    current_dir = os.getcwd()
    rootdir = os.path.join(current_dir, 'data') 
    path = os.path.join(rootdir, f'{args.nmodes}modes_d_{d}_chi_{chi}')
    local_scratch = path
    if rank == 0:
        print('Root Directory:', rootdir)
        print(f'Expecting Gamma_*.npy / Lambda_*.npy under: {local_scratch}')

    # Rank 0 builds correlated displacements and scatters alphas by local blocks
    if rank == 0:
        # Load or build covariance (WARNING: nmodes=30000 -> huge memory if dense)
        cov = np.load(f"cov_{args.nmodes}modes.npy")
        sq_cov, _ = Measurement_based_covariance_generation(
            nmodes=args.nmodes, r_dB=8, Loss=0.5, basis='pi4', name=f"MB{args.nmodes}", save=True, show_plot=False
        )
        thermal_cov = sq_cov - cov
        thermal_cov = thermal_cov + 1.000001 * np.eye(len(thermal_cov)) * np.abs(np.min(np.linalg.eigvalsh(thermal_cov))) + 1e-8 * np.eye(len(thermal_cov))
        sqrtW = np.linalg.cholesky(thermal_cov)
    else:
        sqrtW = None

    sqrtW = comm.bcast(sqrtW, root=0)
    M = sqrtW.shape[0] // 2

    # Chunk modes to ranks
    modes_per_rank = (M + size - 1) // size
    start_mode = rank * modes_per_rank
    end_mode = min(M, (rank + 1) * modes_per_rank)
    if start_mode >= M:
        sys.exit(0)
    local_modes = list(range(start_mode, end_mode))

    # Load local Gamma/Lambda
    Gammas = []            # cp arrays (chi, chi, dd)
    Lambda_rights = []     # cp vectors (chi,) or None
    Lambda_lefts = []      # cp vectors (chi,) or None

    for m in local_modes:
        Gs = np.load(local_scratch+ f'Gamma_{m}.npy') # (chi, chi, d)
        G = np.zeros((chi, chi, dd), dtype='complex64')
        G[:, :, :d] = Gs
        Gammas.append(cp.asarray(G))

        if m != M - 1:
            Lr = np.load(local_scratch+f'Lambda_{m}.npy').astype('float32')
            Lr = Lr / np.sum(np.abs(Lr) ** 2)
            Lambda_rights.append(cp.asarray(Lr))
        else:
            Lambda_rights.append(None)

        if m != 0:
            Ll = np.load(local_scratch+ f'Lambda_{m-1}.npy').astype('float32')
            Ll = Ll / np.sum(np.abs(Ll) ** 2)
            Lambda_lefts.append(cp.asarray(Ll))
        else:
            Lambda_lefts.append(None)

    # Generate alphas and scatter local column blocks
    if rank == 0:
        print('Generating random displacements (scatter by local mode blocks) ...')
        random_array = np.random.normal(size=(2 * M, N))
        pure_mu = (sqrtW @ random_array).T  # (N, 2M)
        pure_alphas_all = batch_mu_to_alpha(pure_mu, hbar=2).astype('complex64')  # (N, M)
        for r in range(size):
            s = r * modes_per_rank
            e = min(M, (r + 1) * modes_per_rank)
            if s >= M:
                continue
            block = pure_alphas_all[:, s:e]
            if r == 0:
                local_alphas = block
            else:
                comm.Send([np.ascontiguousarray(block), MPI.C_FLOAT_COMPLEX], dest=r, tag=777)
        del random_array, pure_mu, pure_alphas_all
    else:
        cols = end_mode - start_mode
        buf = np.zeros((N, cols), dtype='complex64')
        comm.Recv([buf, MPI.C_FLOAT_COMPLEX], source=0, tag=777)
        local_alphas = buf

    # Prepare accumulators for results per local mode
    res_accum = {m: [] for m in local_modes}

    cp.get_default_memory_pool().free_all_blocks()

    # -------- Pipeline over batches (outer loop = batch) --------
    num_batches = (N + n - 1) // n

    for i in range(args.iters):
        for b in range(num_batches):
            begin = b * n
            end = min(N, begin + n)
            B = end - begin

            if start_mode == 0:
                # Global first mode lives here
                first_m = local_modes[0]
                disp_first_np = batch_displaces(dd, local_alphas[begin:end, 0])
                disp_first_cp = cp.asarray(disp_first_np)

                msg_np, nph_np = step_first_batch(disp_first_cp, Gammas[0], Lambda_rights[0])
                res_accum[first_m].append(nph_np)

                # Process rest local modes (if any)
                pre_np = msg_np
                for k in range(1, len(local_modes)):
                    m = local_modes[k]
                    is_last = (m == M - 1)
                    disp_np = batch_displaces(dd, local_alphas[begin:end, k])
                    disp_cp = cp.asarray(disp_np,dtype=cp.complex64)

                    msg_np, nph_np = step_middle_batch(pre_np, disp_cp, Gammas[k], Lambda_rights[k], Lambda_lefts[k], is_last)
                    res_accum[m].append(nph_np)
                    if msg_np is None:  # global last mode
                        break
                    pre_np = msg_np

                # Send boundary to next rank immediately (pipeline)
                if end_mode < M:
                    comm.Send([cp.asnumpy(pre_np.astype(cp.complex64, copy=False)), MPI.C_FLOAT_COMPLEX], dest=rank+1, tag=1000 + b)

            else:
                # Receive boundary from previous rank for this batch
                buf = np.zeros((B, chi), dtype='complex64')
                comm.Recv([buf, MPI.C_FLOAT_COMPLEX], source=rank-1, tag=1000 + b)
                pre_np = buf

                for k, m in enumerate(local_modes):
                    is_last = (m == M - 1)
                    disp_np = batch_displaces(dd, local_alphas[begin:end, k])
                    disp_cp = cp.asarray(disp_np,dtype=cp.complex64)
                    msg_np, nph_np = step_middle_batch(pre_np, disp_cp, Gammas[k], Lambda_rights[k], Lambda_lefts[k], is_last)
                    res_accum[m].append(nph_np)
                    if msg_np is None:  # global last
                        break
                    pre_np = msg_np

                if end_mode < M:
                    comm.Send([cp.asnumpy(pre_np.astype(cp.complex64, copy=False)), MPI.C_FLOAT_COMPLEX], dest=rank+1, tag=1000 + b)

        # end for b (batches)

    # Save results per local mode (concatenate across batches, transpose to (B_total,))
    for m in local_modes:
        if len(res_accum[m]) > 0:
            arr = np.array(res_accum[m]).T  # shape (sum_B,)
            np.save(path+f'GPUV_samples_site_{m}_{i}.npy', arr.astype('int8'))

    cp.get_default_memory_pool().free_all_blocks()
    if rank == 0:
        print('Done (pipeline).')
