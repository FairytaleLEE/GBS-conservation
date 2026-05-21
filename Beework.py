import numpy as np
#import cupy as cp
from tqdm import tqdm
from scipy.linalg import sqrtm, svd, block_diag, schur,expm
from scipy import sparse
from math import ceil,sqrt, pi
import time
from scipy.special import hermite, factorial,eval_hermite
import argparse
import matplotlib.pyplot as plt
from matplotlib import cm
import matplotlib as mpl
import networkx as nx
import strawberryfields as sf
from strawberryfields.ops import *
from thewalrus import hafnian as Haf
from thewalrus._hafnian import hafnian_repeated
from joblib import Parallel, delayed
import cvxpy as cp
import glob
import os



def nothing_function(object):
    return object

tqdm = nothing_function

complex_type = 'complex64'
_CACHE_SIGMA_KEY = None
_REPEATED_HAF_CACHE = {}

#kernel_file = open('direct_mps_kernels.cu')
#kernel_string = kernel_file.read()
#kernel_file.close()
#sigma_select_cfloat = cp.RawKernel(kernel_string, 'sigma_select_cfloat')
#sigma_select_cdouble = cp.RawKernel(kernel_string, 'sigma_select_cdouble')

def Sigma_select(Sigma, target):
    batch_size = 65535
    n_batch, n_select = target.shape
    # n_len = Sigma.shape[0]
    Sigma2 = np.zeros([n_batch, n_select, n_select], dtype=complex_type)
    for batch_id in range(n_batch // batch_size + 1):
        begin = batch_id * batch_size
        end = min((batch_id + 1) * batch_size, n_batch)
        batch_target = target[begin : end]
        # cols = np.repeat(np.copy(batch_target) * n_len, n_select, axis=1) + np.tile(batch_target, (1, n_select))
        # cols = cols.reshape(-1)
        # rows = np.arange(batch_size * n_select**2)
        # data = np.ones(batch_size * n_select**2)
        # sparse_matrix = csr_matrix((data, (rows, cols)), shape=(batch_size*n_select**2, n_len**2))
        # Sigma2 = sparse_matrix.dot(Sigma.reshape(-1))
        rows = np.repeat(batch_target, n_select, axis=1).reshape(-1)
        cols = np.tile(batch_target, (1, n_select)).reshape(-1)
        Sigma2[begin : end] = Sigma[rows, cols].reshape(end - begin, n_select, n_select)
    return Sigma2


def _targets_to_repetitions(target, n_modes):
    n_batch, n_select = target.shape
    counts = np.zeros((n_batch, n_modes), dtype=np.int32)
    if n_select == 0:
        return counts

    row_idx = np.repeat(np.arange(n_batch, dtype=np.int32), n_select)
    np.add.at(counts, (row_idx, target.reshape(-1)), 1)
    return counts


def _get_sigma_key(Sigma):
    return (Sigma.shape, Sigma.dtype.str, Sigma.tobytes())


def _hafnian_repeated_cached(Sigma, rpt):
    global _CACHE_SIGMA_KEY
    sigma_key = _get_sigma_key(Sigma)
    if sigma_key != _CACHE_SIGMA_KEY:
        _REPEATED_HAF_CACHE.clear()
        _CACHE_SIGMA_KEY = sigma_key

    rpt_key = tuple(int(x) for x in rpt)
    if rpt_key not in _REPEATED_HAF_CACHE:
        _REPEATED_HAF_CACHE[rpt_key] = np.complex64(hafnian_repeated(Sigma, rpt))
    return _REPEATED_HAF_CACHE[rpt_key]
    
def push_to_end(array):
    n_batch, n_select = array.shape
    new_array = np.zeros_like(array)
    idx = np.zeros(n_batch, dtype='int32')
    for i in range(1, n_select + 1):
        occupied = array[:, -i] != 0
        idx += occupied
        new_array[np.arange(n_batch), -idx] = array[:, -i]
    return new_array

def sympmat(N, dtype=np.float64):
    I = np.identity(N, dtype=dtype)
    O = np.zeros_like(I, dtype=dtype)
    S = np.block([[O, I], [-I, O]])
    return S

def xpxp_to_xxpp(S):
    shape = S.shape
    n = shape[0]

    if n % 2 != 0:
        raise ValueError("The input array is not even-dimensional")

    n = n // 2
    ind = np.arange(2 * n).reshape(-1, 2).T.flatten()

    if len(shape) == 2:
        if shape[0] != shape[1]:
            raise ValueError("The input matrix is not square")
        return S[:, ind][ind]

    return S[ind]

def williamson(V, tol=1e-11):
    (n, m) = V.shape

    if n != m:
        raise ValueError("The input matrix is not square")

    diffn = np.linalg.norm(V - np.transpose(V))

    if diffn >= tol:
        raise ValueError("The input matrix is not symmetric")

    if n % 2 != 0:
        raise ValueError("The input matrix must have an even number of rows/columns")

    n = n // 2
    omega = sympmat(n)
    vals = np.linalg.eigvalsh(V)

    for val in vals:
        if val <= 0:
            raise ValueError("Input matrix is not positive definite")

    Mm12 = sqrtm(np.linalg.inv(V)).real
    r1 = Mm12 @ omega @ Mm12
    s1, K = schur(r1)
    X = np.array([[0, 1], [1, 0]])
    I = np.identity(2)
    seq = []

    for i in range(n):
        if s1[2 * i, 2 * i + 1] > 0:
            seq.append(I)
        else:
            seq.append(X)

    p = block_diag(*seq)
    Kt = K @ p
    s1t = p @ s1 @ p
    dd = xpxp_to_xxpp(s1t)
    perm_indices = xpxp_to_xxpp(np.arange(2 * n))
    Ktt = Kt[:, perm_indices]
    Db = np.diag([1 / dd[i, i + n] for i in range(n)] + [1 / dd[i, i + n] for i in range(n)])
    S = Mm12 @ Ktt @ sqrtm(Db)
    return Db, np.linalg.inv(S).T


def Haf_w(A): 

    matshape = A.shape[1:]
    n_batch = A.shape[0]

    results = np.empty(n_batch,dtype='complex64')
    for i in range(n_batch):
        results[i] = Haf(A[i])

    return results



def Haf_batch(A, n_jobs=8):
    batch = len(A)

    results_list = Parallel(n_jobs=n_jobs)(
        delayed(lambda m: np.array([Haf(x) for x in m]))(A[i::n_jobs])
        for i in range(n_jobs)
    )
    return np.concatenate(results_list)


def hafnian(A): 
    #print("A.shape", A.shape)
    matshape = A.shape[1:]
    n_batch = A.shape[0]

    if matshape == (0, 0):
        return np.ones(n_batch, dtype='complex64')
    
    if matshape[0] % 2 != 0:
        return np.zeros(n_batch, dtype='complex64')
    
    '''removed case where it is identity'''
    if matshape[0] == 2:
        return A[:, 0, 1]

    if matshape[0] == 3:
        return (
            A[:, 0, 0] * A[:, 1, 2] + A[:, 1, 1] * A[:, 0, 2] + A[:, 2, 2] * A[:, 0, 1] + A[:, 0, 0] * A[:, 1, 1] * A[:, 2, 2]
        )

    if matshape[0] == 4:
        return A[:, 0, 1] * A[:, 2, 3] + A[:, 0, 2] * A[:, 1, 3] + A[:, 0, 3] * A[:, 1, 2]
    
    if n_batch>300 and matshape[0] > 20:
        return Haf_batch(A,n_jobs=10)

    #return Haf_w(A)
    return Haf_batch(A,n_jobs=1)
    #return recursive_hafnian(A)



def recursive_hafnian(A):  # pragma: no cover

    n_batch, nb_lines, nb_columns = A.shape
    if nb_lines != nb_columns:
        raise ValueError("Matrix must be square")

    if nb_lines % 2 != 0:
        raise ValueError("Matrix size must be even")

    n = A.shape[1] // 2
    z = np.zeros((n_batch, n * (2 * n - 1), n + 1), dtype=A.dtype)
    for j in range(1, 2 * n):
        ind = j * (j - 1) // 2
        for k in range(j):
            z[:, ind + k, 0] = A[:, j, k]
    g = np.zeros([n_batch, n + 1], dtype=A.dtype)
    g[:, 0] = 1
    return solve(z, 2 * n, 1, g, n)


def solve(b, s, w, g, n):  # pragma: no cover

    n_batch = b.shape[0]
    if s == 0:
        return w * g[:, n]
    c = np.zeros((n_batch, (s - 2) * (s - 3) // 2, n + 1), dtype=g.dtype)
    i = 0
    for j in range(1, s - 2):
        for k in range(j):
            c[:, i] = b[:, (j + 1) * (j + 2) // 2 + k + 2]
            i += 1
    h = solve(c, s - 2, -w, g, n)
    e = g.copy()
    for u in range(n):
        for v in range(n - u):
            e[:, u + v + 1] += g[:, u] * b[:, 0, v]
    for j in range(1, s - 2):
        for k in range(j):
            for u in range(n):
                for v in range(n - u):
                    c[:, j * (j - 1) // 2 + k, u + v + 1] += (
                        b[:, (j + 1) * (j + 2) // 2, u] * b[:, (k + 1) * (k + 2) // 2 + 1, v]
                        + b[:, (k + 1) * (k + 2) // 2, u] * b[:, (j + 1) * (j + 2) // 2 + 1, v]
                    )
    return h + solve(c, s - 2, w, e, n)


def blochmessiah(S):
    N, _ = S.shape

    # Changing Basis
    R = (1 / np.sqrt(2)) * np.block(
        [[np.eye(N // 2), 1j * np.eye(N // 2)], [np.eye(N // 2), -1j * np.eye(N // 2)]]
    )
    Sc = R @ S @ np.conjugate(R).T
    # Polar Decomposition
    # u1, d1, v1 = np.linalg.svd(Sc)
    u1, d1, v1 = svd(Sc, lapack_driver='gesvd')
    Sig = u1 @ np.diag(d1) @ np.conjugate(u1).T
    Unitary = u1 @ v1
    # Blocks of Unitary and Hermitian symplectics
    alpha = Unitary[0 : N // 2, 0 : N // 2]
    beta = Sig[0 : N // 2, N // 2 : N]
    # Bloch-Messiah in this Basis
    u2, d2, v2 = np.linalg.svd(beta)
    sval = np.arcsinh(d2)
    takagibeta = u2 @ sqrtm(np.conjugate(u2).T @ (v2.T))
    uf = np.block([[takagibeta, 0 * takagibeta], [0 * takagibeta, np.conjugate(takagibeta)]])
    vf = np.block(
        [
            [np.conjugate(takagibeta).T @ alpha, 0 * takagibeta],
            [0 * takagibeta, np.conjugate(np.conjugate(takagibeta).T @ alpha)],
        ]
    )
    df = np.block(
        [
            [np.diag(np.cosh(sval)), np.diag(np.sinh(sval))],
            [np.diag(np.sinh(sval)), np.diag(np.cosh(sval))],
        ]
    )
    # Rotating Back to Original Basis
    uff = np.conjugate(R).T @ uf @ R
    vff = np.conjugate(R).T @ vf @ R
    dff = np.conjugate(R).T @ df @ R
    dff = np.real_if_close(dff)
    vff = np.real_if_close(vff)
    uff = np.real_if_close(uff)
    return uff, dff, vff

def thermal_photons(nth, cutoff = 20):
    return 1 / (nth + 1) * (nth / (nth + 1)) ** np.arange(cutoff)

def cartesian(array1, array2):
    # array1_orig = array1
    # array2_orig = array2
    array1 = np.array(array1)
    array2 = np.array(array2)
    if len(array1.shape) == 1:
        array1 = array1.reshape(-1, 1)
    if len(array2.shape) == 1:
        array2 = array2.reshape(-1, 1)
    len1 = array1.shape[0]
    len2 = array2.shape[0]
    array1 = np.repeat(array1, len2, 0)
    array2 = np.tile(array2, (len1, 1))
    # assert np.allclose(np.concatenate([array1, array2], axis=1), np.array([np.append(a, b) for a in array1_orig for b in array2_orig]))
    return np.concatenate([array1, array2], axis=1)

    # return np.array([np.append(a, b) for a in array1 for b in array2])

def get_Sigma(U2, sq, U1):
    M = len(sq)
    Sigma = np.zeros((2 * M, 2 * M), dtype=complex_type)
    Sigma[:M, :M] = U2 @ np.diag(np.tanh(sq)) @ U2.T
    Sigma[:M, M:] = U2 @ np.diag(1 / np.cosh(sq)) @ U1
    Sigma[M:, :M] = U1.T @ np.diag(1 / np.cosh(sq)) @ U2.T
    Sigma[M:, M:] = -U1.T @ np.diag(np.tanh(sq)) @ U1
    return Sigma.astype(complex_type)

def get_target(num):
    n_select = np.sum(num, axis=1).max()
    n_batch, n_len = num.shape
    idx_x = np.tile(np.arange(n_select, dtype='int32').reshape(1, -1), (n_batch, 1))
    target = np.zeros([n_batch, n_select], dtype='int32')
    idx_end = np.zeros(n_batch)
    idx_begin = np.zeros(n_batch)
    num = np.array(num)
    for i in range(n_len):
        vals_n = num[:, i]
        # vals_n = np.array(n_[:, i])
        idx_end += vals_n
        # print(idx_begin, idx_end)
        mask = idx_x >= idx_begin.reshape(-1, 1)
        mask *= idx_x < idx_end.reshape(-1, 1)
        # print(mask)
        target += mask * (i + 1)
        idx_begin = np.copy(idx_end)
    return np.array(target, dtype='int32')

def A_elem(Sigma, target, denominator, max_memory_in_gb):
    n_batch, n_select = target.shape
    all_haf = np.empty(n_batch, dtype='complex64')
    if n_select == 0:
        n_batch_max = 99999999999
    else:
        # Use repetition vectors directly instead of expanding repeated indices
        # into a large submatrix for ordinary hafnian evaluation.
        n_batch_max = max(1, int(max_memory_in_gb * (10 ** 9) // (n_select * Sigma.shape[0] * 8)))
    sigma_time = 0.0
    haf_time = 0.0
    for begin_batch in range(0, n_batch, n_batch_max):
        end_batch = min(n_batch, begin_batch + n_batch_max)
        start = time.time()
        batch_target = target[begin_batch : end_batch]
        repetitions = _targets_to_repetitions(batch_target, Sigma.shape[0])
        unique_rpt, inverse = np.unique(repetitions, axis=0, return_inverse=True)
        sigma_time += time.time() - start
        start = time.time()
        haf_unique = np.empty(unique_rpt.shape[0], dtype='complex64')
        for idx, rpt in enumerate(unique_rpt):
            haf_unique[idx] = _hafnian_repeated_cached(Sigma, rpt)
        haf_time += time.time() - start
        all_haf[begin_batch : end_batch] = haf_unique[inverse]
    return all_haf / denominator, haf_time, sigma_time

def get_U2_sq_U1(S_l, S_r):
    M = len(S_r) // 2
    mode = np.arange(M - 1) + 1
    modes = np.append(mode, mode + M)
    
    S_l2_inv = np.eye(2 * M, dtype = float)
    S_l2_inv[np.ix_(modes, modes)] = np.linalg.inv(S_l)
    S = S_l2_inv @ S_r
    
    S2, SQ, S1 = blochmessiah(S)
    U2 = S2[:M, :M] - 1j * S2[:M, M:]
    U1 = S1[:M, :M] - 1j * S1[:M, M:]

    sq = np.log(np.diag(SQ)[:M])
    
    return U2, sq, U1

def get_cumsum_kron(sq_cov, L, chi, max_dim, cutoff, err_tol = 10 ** (-12)):
    M = len(sq_cov) // 2
    mode = np.arange(L, M)
    modes = np.append(mode, mode + M)
    sq_cov_A = sq_cov[np.ix_(modes, modes)]

    D, S = williamson(sq_cov_A)
    d = (np.diag(D) - 1) / 2

    d[d < 0] = 0

    res = thermal_photons(d[0], cutoff)
    num = np.arange(cutoff, dtype='int8')
    
    for i in range(1, M - L):
        res = np.outer(res, np.array(thermal_photons(d[i], cutoff))).reshape(-1)
        keep_idx = np.where(res > err_tol)[0]
        res = res[keep_idx]
        idx = np.argsort(res)[-min(len(res), max_dim):]       
        res = res[idx][::-1]
        '''Instead of creating the full cartesian product, use the keep_idx variable to reduce the amount of data we need to generate and write a custom cuda kernel'''
        if len(num.shape) == 1:
            num = num.reshape(-1, 1)
        keep_idx = keep_idx[idx][::-1]
        num = np.concatenate([num[keep_idx // cutoff], np.arange(cutoff).reshape(-1, 1)[keep_idx % cutoff]], axis=1)
            
    len_ = min(chi, len(res))
    idx = np.argsort(res)[-len_:]
    idx_sorted = idx[np.argsort(res[idx])]
    res = res[idx_sorted][::-1]
    num = num[idx_sorted][::-1]

    return res.astype('float16'), num.astype('int8'), S


def sampling(chi,path, dd, Lambda, sqrtW, samples_in_parallel, compare=False):
    Gamma = np.load(path + f'Gamma_{0}.npy')
    print('ChiL: {}, d: {}.'.format(Gamma.shape[0], Gamma.shape[2]))
    d = Gamma.shape[2]
    M = len(sqrtW) // 2
    
    print('Generating random displacements')
    random_array = np.random.normal(size=(2 * M, samples_in_parallel))
    
    pure_mu = sqrtW @ random_array
    pure_mu = pure_mu.T
    pure_alpha = batch_mu_to_alpha(pure_mu, hbar=2)
    displacements = batch_displaces(dd, pure_alpha)

    np_res = []
    res = []
    #Sample
    for i in tqdm(range(M)):
        # if rank == 0:
        #     print(i)
        if i == 0:

            random_thresholds = np.random.rand(samples_in_parallel, 1) # samples_in_parallel

            probs = []
            temp_tensor = np.zeros([chi, chi, dd], dtype='complex64')
            temp_tensor[:, :, :d] = Gamma
            temp_tensor = np.sum(temp_tensor, axis=0) # chi x cutoff
            temp_tensor = np.einsum('mj,Bkj->Bmk', temp_tensor, displacements[:, i])
            pre_tensor = np.copy(temp_tensor)
            temp_tensor = np.abs(temp_tensor) ** 2
            probs = [np.dot(temp_tensor[:, :, j], Lambda[:, 0] ** 2) for j in range(dd)]
            probs = np.array(probs).T
            probs = probs / np.sum(probs, axis=1)[:, np.newaxis]
            cumulative_probs = np.cumsum(probs, axis=1)
            random_thresholds = np.repeat(random_thresholds, dd, axis=1) # samples_in_parallel x cutoff
            has_more_photons = random_thresholds > cumulative_probs # samples_in_parallel x cutoff
            n_photons = np.sum(has_more_photons, axis=1)
            res.append(n_photons)
            batch_to_n_ph = np.zeros([samples_in_parallel, dd], dtype=int)
            for n_ph in range(dd):
                batch_to_n_ph[np.where(n_photons == n_ph)[0], n_ph] = 1
            pre_tensor = np.einsum('BmP, BP -> Bm', pre_tensor, batch_to_n_ph)
        else:
            probs = []
            tensor = pre_tensor * Lambda[:, len(res) - 1] # samples_in_parallel x chi
            Gamma = np.load(path + f'Gamma_{i}.npy')
            Gamma_temp = np.zeros([chi, chi, dd], dtype='complex64')
            Gamma_temp[:, :, :d] = Gamma
            temp_tensor = np.copy(tensor) # samples_in_parallel x chi
            temp_tensor = (temp_tensor @ Gamma_temp.reshape(chi, chi * dd)).reshape(samples_in_parallel, chi, dd)
            temp_tensor = np.einsum('Bmj,Bkj->Bmk', temp_tensor, displacements[:, i])
            pre_tensor = np.copy(temp_tensor)
            temp_tensor = np.abs(temp_tensor) ** 2

            for j in range(dd):

                if len(res) == M - 1:
                    probs.append(temp_tensor[:, 0, j])
                else:
                    probs.append(np.dot(temp_tensor[:, :, j], Lambda[:, len(res)] ** 2)); # appending shape samples_in_parallel
            
            random_thresholds = np.array(np.random.rand(samples_in_parallel, 1)) # samples_in_parallel

            if compare:
                np_probs = np.array(np_probs) / np.sum(np_probs);     
                np_res.append(np.sum(np.cumsum(np_probs) < random_thresholds[0].item()))

            probs = np.array(probs).T # samples_in_parallel x cutoff
            probs = probs / np.sum(probs, axis=1)[:, np.newaxis] # samples_in_parallel x cutoff
            cumulative_probs = np.cumsum(probs, axis=1) # samples_in_parallel x cutoff
            random_thresholds = np.array(random_thresholds)
            random_thresholds = np.repeat(random_thresholds, dd, axis=1) # samples_in_parallel x cutoff
            has_more_photons = random_thresholds > cumulative_probs # samples_in_parallel x cutoff
            n_photons = np.sum(has_more_photons, axis=1) # samples_in_parallel
            res.append(n_photons)

            if i == M - 1:
                break
            
            batch_to_n_ph = np.zeros([samples_in_parallel, dd], dtype=int)
            for n_ph in range(dd):
                batch_to_n_ph[np.where(n_photons == n_ph)[0], n_ph] = 1
            pre_tensor = np.einsum('BmP, BP -> Bm', pre_tensor, batch_to_n_ph)

    results = np.array(res).T

    return results


def destroy(N):
    data = np.sqrt(np.arange(1, N, dtype='complex64'))
    return np.diag(data, 1)

def displace(N, alpha): # N is the dim
    a = destroy(N)
    return expm(alpha * np.conj(a).T - np.conj(alpha) * a)

def displaces(N, alphas): # N is the dim
    a = destroy(N)
    res = np.array([expm(alpha * np.conj(a).T - np.conj(alpha) * a) for alpha in alphas]);
    return np.array(res)

def batch_displaces(N, alphas): # N is the dim
    samples_in_parallel = alphas.shape[0]
    # alphas = alphas.reshape(-1, 1, 1)
    M = alphas.shape[1]
    a = destroy(N)
    a_h = np.conj(a).T
    a = np.repeat(a[np.newaxis], samples_in_parallel, axis=0)
    a_h = np.repeat(a_h[np.newaxis], samples_in_parallel, axis=0)
    results = []
    for i in tqdm(range(M)):
        alpha = alphas[:, i].reshape(-1, 1, 1)
        # results.append(torch.linalg.matrix_exp(torch.tensor(alpha * a_h - np.conj(alpha) * a).cuda()).cpu().numpy())
        results.append(expm(alpha * a_h - np.conj(alpha) * a))
    results = np.transpose(np.array(results), (1, 0, 2, 3))
    return results

def mu_to_alpha(mu, hbar=2):
    M = len(mu) // 2
    # mean displacement of each mode
    alpha = (mu[:M] + 1j * mu[M:]) / np.sqrt(2 * hbar)
    return alpha

def batch_mu_to_alpha(mu, hbar=2):
    M = mu.shape[1] // 2
    alpha = (mu[:, :M] + 1j * mu[:, M:]) / np.sqrt(2 * hbar)
    return alpha


def make_fock_to_x(dd, LL=50, x_min=-5, x_max=5):
    x = np.linspace(x_min, x_max, LL)
    T = np.zeros((LL, dd), dtype=np.float64)
    norm0 = 1.0 / (np.pi**0.25)  # 
    for n in range(dd):
        Hn = eval_hermite(n, x)                 # Hermite H_n(x)
        prefac = norm0 / np.sqrt(2**n * factorial(n))
        T[:, n] = prefac * Hn * np.exp(-x**2 / 2)
    return x, T


def make_boolean_matrix(samples_in_parallel, dd, PP):

    row = np.zeros(dd, dtype=bool)
    row[:PP] = True

    bool_matrix = np.tile(row, (samples_in_parallel, 1))  # generate boolean matrix for post-selection
    return bool_matrix


def make_fock_to_x_transform(d, x_min=-5, x_max=5, dx=0.1):
    x_grid = np.arange(x_min, x_max + dx, dx)  # LL 个点
    LL = len(x_grid)

    T = np.zeros((LL, d), dtype=np.float64)
    norm_const = (1.0 / (pi**0.25)) * np.exp(-x_grid**2 / 2)  # shape: (LL,)

    for n in range(d):
        Hn = hermite(n)(x_grid)              # H_n(x) shape: (LL,)
        T[:, n] = norm_const * Hn / sqrt(2**n * factorial(n))  # shape: (LL,)

    return x_grid, T  # (LL,), (LL, d)

def make_fock_to_x_transform_hbar2(d, x_min=-5, x_max=5, dx=0.1):
    # build the x grid
    x_grid = np.arange(x_min, x_max + dx, dx)
    LL = len(x_grid)

    # normalization constant for ψ_0(x) in ℏ=2
    norm0 = (1.0 / (2 * pi))**0.25
    envelope = np.exp(- x_grid**2 / 4)

    T = np.zeros((LL, d), dtype=np.float64)

    for n in range(d):
        Hn = hermite(n)(x_grid / sqrt(2))   # H_n(x/√2)
        prefac = norm0 / sqrt(2**n * factorial(n))
        T[:, n] = prefac * Hn * envelope

    return x_grid, T

def convert_gamma_fock_to_x(Gamma, T):
    # tensordot over the last axis of Gamma and 1st axis of T (d)
    Gamma_x = np.tensordot(Gamma, T.T, axes=([2], [0]))  # -> (X, X, LL)
    return Gamma_x

def convert_selected_gamma_to_x(path, d, Mx, x_min=-5, x_max=5, dx=0.1):

    x_grid, T = make_fock_to_x_transform_hbar2(d, x_min=x_min, x_max=x_max, dx=dx)

    for i in Mx:
        D = np.load(path + f"Gamma_{i}.npy")
        #print(D.shape[2])
        Gamma_x = convert_gamma_fock_to_x(D, T)
        np.save(path + f"Gamma_{i}.npy", Gamma_x)
        print(f"Converted Gamma_{i}.npy to x basis with shape {Gamma_x.shape}")

    return  

def make_fock_to_p_transform(d, p_min=-5, p_max=5, dp=0.1):
    p_grid = np.arange(p_min, p_max + dp, dp)
    LL = len(p_grid)
    
    norm_const = (1.0 / (np.pi**0.25)) * np.exp(-p_grid**2 / 2)  # shape (LL,)

    Tp = np.zeros((LL, d), dtype=np.complex64)

    for n in range(d):
        Hn = hermite(n)(p_grid)    # shape (LL,)
        phase = (-1j) ** n
        Tp[:, n] = phase * norm_const * Hn / np.sqrt(2**n * factorial(n))

    return p_grid, Tp

def make_fock_to_p_transform_hbar2(d, p_min=-5, p_max=5, dp=0.1):
    """
    Construct the Fock-to-p basis transformation matrix under ℏ=2.

    In ℏ=2 units (m=ω=1), the harmonic-oscillator eigenfunctions in p-space are:
        ψ_n(p) = 1/√(2^n n!) · (1/(2π))^(1/4)
                 · H_n(p/√2) · exp(-p^2/4) · (-i)^n

    Parameters:
    - d: int, number of Fock states
    - p_min, p_max: float, momentum range
    - dp: float, step size

    Returns:
    - p_grid: np.ndarray of shape (LL,)
    - Tp: np.ndarray of shape (LL, d), where Tp[i, n] = ⟨p_i | n⟩ under ℏ=2
    """
    p_grid = np.arange(p_min, p_max + dp, dp)
    LL = len(p_grid)

    # Normalization: exp(-p^2 / 4) / (2π)^{1/4}
    norm0 = (1.0 / (2 * pi))**0.25
    envelope = np.exp(-p_grid**2 / 4)

    Tp = np.zeros((LL, d), dtype=np.complex128)

    for n in range(d):
        Hn = hermite(n)(p_grid / sqrt(2))
        prefac = norm0 / sqrt(2**n * factorial(n))
        phase = (-1j) ** n
        Tp[:, n] = phase * prefac * Hn * envelope

    return p_grid, Tp


def convert_selected_gamma_to_p(path, d, Mx, p_min=-5, p_max=5, dp=0.1):

    x_grid, T = make_fock_to_p_transform_hbar2(d, p_min,p_max, dp)

    for i in Mx:
        D = np.load(path + f"Gamma_{i}.npy")
        #print(D.shape[2])
        Gamma_x = convert_gamma_fock_to_x(D, T)
        np.save(path + f"Gamma_{i}.npy", Gamma_x)
        print(f"Converted Gamma_{i}.npy to p basis with shape {Gamma_x.shape}")

    return

def make_fock_to_qtheta_transform(d, theta, q_min=-5, q_max=5, dq=0.1):
    
    q_grid = np.arange(q_min, q_max + dq, dq)
    L = len(q_grid)

    norm_const = (1.0 / (np.pi**0.25)) * np.exp(-q_grid**2 / 2)  # shape (L,)

    T_theta = np.zeros((L, d), dtype=np.complex64)

    for n in range(d):
        Hn_vals = hermite(n)(q_grid)   # shape = (L,)
        psi_n_q = norm_const * Hn_vals / np.sqrt(2**n * factorial(n))
        phase = np.exp(-1j * n * theta)
        T_theta[:, n] = phase * psi_n_q

    return q_grid, T_theta

def make_fock_to_qtheta_transform_hbar2(d, theta, q_min=-5, q_max=5, dq=0.1):
    """
    Construct the Fock-to-q_theta basis transformation matrix under ℏ=2.

    In ℏ=2 units (m=ω=1), the harmonic-oscillator eigenfunctions in the rotated
    quadrature q_theta are:
        ψ_n(q) = 1/√(2^n n!) · (1/(2π))^(1/4)
                 · H_n(q/√2) · exp(-q^2/4)  ,  then multiplied by e^{-i n θ}

    Parameters:
    - d: int, number of Fock states (truncation dimension)
    - theta: float, rotation angle of the quadrature
    - q_min, q_max: float, range of q values
    - dq: float, step size

    Returns:
    - q_grid: np.ndarray of shape (L,)
    - T_theta: np.ndarray of shape (L, d), where T_theta[i, n] = ⟨q_i(θ) | n⟩ under ℏ=2
    """
    # build the q grid
    q_grid = np.arange(q_min, q_max + dq, dq)
    L = len(q_grid)

    # normalization for ψ_0(q) under ℏ=2
    norm0 = (1.0 / (2 * pi))**0.25
    envelope = np.exp(- q_grid**2 / 4)

    T_theta = np.zeros((L, d), dtype=np.complex128)

    for n in range(d):
        # Hermite polynomial at q/√2
        Hn = hermite(n)(q_grid / sqrt(2))
        prefac = norm0 / sqrt(2**n * factorial(n))
        psi_n = prefac * Hn * envelope

        # add phase for θ rotation
        phase = np.exp(-1j * n * theta)
        T_theta[:, n] = phase * psi_n

    return q_grid, T_theta

def make_fock_to_qtheta_transform_hbar2_v2(d, theta, q_min=-5, q_max=5, dq=0.1):
    q_grid = np.arange(q_min, q_max + dq, dq)
    L = len(q_grid)

    weights = np.full(L, dq, dtype=np.float64)
    if L > 1:
        weights[0] *= 0.5
        weights[-1] *= 0.5
    W = np.diag(weights)

    norm0 = (1.0 / (2 * pi))**0.25
    envelope = np.exp(-q_grid**2 / 4)

    A = np.zeros((L, d), dtype=np.complex64)

    for n in range(d):
        Hn = hermite(n)(q_grid / sqrt(2))
        prefac = norm0 / np.sqrt(2**n * factorial(n))
        psi_n = prefac * Hn * envelope
        phase = np.exp(-1j * n * theta)
        A[:, n] = phase * psi_n

    return q_grid, A, weights



def build_MPS(sq_cov,chi,d,path, max_memory_in_gb=1, err_tol=1e-10,max_dim = 10 ** 5, complex_type = 'complex64'):
    """
    Build MPS on CPU by computing Gamma tensors for each mode 0..M-1.

    Parameters:
    - chi: Schmidt dimension (int)
    - path: directory containing res_i.npy, num_i.npy, S_i.npy files (string)
    - M: number of modes (int)
    - d: Fock cutoff (int)
    - sq_cov: covariance matrix used for Williamson decomposition (2D array)
    - max_memory_in_gb: maximum memory (in GB) for hafnian calls (float)
    - err_tol: eigenvalue cutoff threshold (float)

    Saves:
    - For each compute_site i in [0..M-1], saves Gamma_i.npy and Lambda_i.npy (if i < M-1)
    """
    M = len(sq_cov) // 2
    #complex_type = 'complex64'
    for compute_site in range(M):
        print('mode: ', compute_site)
    
        real_start = time.time()
    
        #max_memory_in_gb = 1
        #max_dim = 10 ** 5; 
        #err_tol = 10 ** (-10)
        tot_a_elem_time = 0
        tot_haf_time = 0
        tot_sigma_time = 0
    
        _, S_r = williamson(sq_cov)
    
        Gamma = np.zeros([chi, chi, d], dtype=complex_type)
        Lambda = np.zeros([chi], dtype='float32')
    
    
    
        if compute_site == 0:
    
            res = np.load(path + f'res_{compute_site}.npy')
            num = np.load(path + f'num_{compute_site}.npy')
            S_l = np.load(path + f'S_{compute_site}.npy')
            num = num[res > err_tol]
            res = res[res > err_tol]
            U2, sq, U1 = get_U2_sq_U1(S_l, S_r)
            Sigma = get_Sigma(U2, sq, U1)
            left_target = get_target(num)
            left_sum = np.sum(num, axis=1)
            left_denominator = np.sqrt(np.prod(np.array(factorial(num)), axis=1))
            Z = np.sqrt(np.prod(np.cosh(sq)))
            Lambda[:len(res)] = np.array(np.sqrt(res))
            for j in np.arange(d):
                print('j: ', j)
                for size in np.arange(np.max(left_sum) + 1):
                    left_idx = np.where(left_sum == size)[0]
                    if (Lambda[left_idx] <= err_tol).all():
                        continue
                    n_batch = left_idx.shape[0]
                    '''one is already added to the left charge in function get_target'''
                    target = np.append(np.zeros([n_batch, j], dtype='int32'), left_target[:, :size][left_idx], axis=1)
                    denominator = np.sqrt(factorial(j)) * left_denominator[left_idx]
                    haf, haf_time, sigma_time = A_elem(Sigma, target, denominator, max_memory_in_gb)
                    tot_haf_time += haf_time
                    Gamma[0, left_idx, j] = haf / Z / Lambda[left_idx]
    
        elif compute_site == M - 1:
    
            num_pre = np.load(path + f'num_{compute_site - 1}.npy')
            num_pre = num_pre.reshape(num_pre.shape[0], -1)
            S_r = np.load(path + f'S_{compute_site - 1}.npy')
            right_target = get_target(num_pre)
            right_sum = np.array(np.sum(num_pre, axis=1))
            right_denominator = np.sqrt(np.prod(np.array(factorial(num_pre)), axis=1))
    
            S_l = np.zeros((0, 0))
            U2, sq, U1 = get_U2_sq_U1(S_l, S_r)
            Z = np.sqrt(np.prod(np.cosh(sq)))
            Sigma = get_Sigma(U2, sq, U1)
    
            for j in np.arange(d):
                print('j: ', j)
                for size in np.arange(int(np.nanmax(right_sum)) + 1):
                    right_idx = np.where(right_sum == size)[0]
                    n_batch = right_idx.shape[0]
                    if size == 0 and j == 0:
                        Gamma[right_idx, 0, j] = np.ones(n_batch) / Z
                        continue
    
                    target = np.copy(right_target[:, :size][right_idx])
                    if size == 0:
                        target = np.zeros([n_batch, 0], dtype='int32')
                    target = np.append(np.zeros([n_batch, j], dtype=int), target, axis=1)
                    denominator = np.sqrt(factorial(j)) * right_denominator[right_idx]
                    haf, haf_time, sigma_time = A_elem(Sigma, target, denominator, max_memory_in_gb)
                    Gamma[right_idx, 0, j] = haf / Z
    
        else:
                    
            num_pre = np.load(path + f'num_{compute_site - 1}.npy')
            res_pre = np.load(path + f'res_{compute_site - 1}.npy')
            S_r = np.load(path + f'S_{compute_site - 1}.npy')
            right_target = np.array(push_to_end(get_target(num_pre)))
            right_sum = np.array(np.sum(num_pre, axis=1))
            right_denominator = np.sqrt(np.prod(np.array(factorial(num_pre)), axis=1))
    
            num = np.load(path + f'num_{compute_site}.npy')
            res = np.load(path + f'res_{compute_site}.npy')
            S_l = np.load(path + f'S_{compute_site}.npy')
            num = num[res > err_tol]
            num = num.reshape(num.shape[0], -1)
            left_target = get_target(num)
            left_n_select = left_target.shape[1]
            left_sum = np.array(np.sum(num, axis=1))
            full_sum = np.repeat(left_sum.reshape(-1, 1), right_sum.shape[0], axis=1) + np.repeat(right_sum.reshape(1, -1), left_sum.shape[0], axis=0)
            left_denominator = np.sqrt(np.prod(np.array(factorial(num)), axis=1))
            res = res[res > err_tol]
            U2, sq, U1 = get_U2_sq_U1(S_l, S_r) # S_l: left in equation, S_r : right in equation
            Sigma = get_Sigma(U2, sq, U1)
            Z = np.sqrt(np.prod(np.cosh(sq)))
            Lambda[:len(res)] = np.array(np.sqrt(res))
    
            for j in np.arange(d):
                print('j: ', j)
                gpu_Gamma = np.zeros([chi, chi], dtype='complex64')
                for size in np.arange(int(np.nanmax(full_sum)) + 1):
                    left_idx, right_idx = np.where(full_sum == size)
                    n_batch = left_idx.shape[0]
                    if (Lambda[left_idx] <= err_tol).all():
                        continue
                    if size == 0 and j == 0:
                        gpu_Gamma[right_idx, left_idx] = np.ones(n_batch) / Z / Lambda[left_idx]
                        continue
                    if size == 0:
                        n_batch_max = 99999999999
                    else:
                        n_batch_max = int(max_memory_in_gb * (10 ** 9) // (size * 8))
                    for begin_batch in range(0, n_batch, n_batch_max):
                        end_batch = min(n_batch, begin_batch + n_batch_max)
                        target = np.zeros([end_batch - begin_batch, size], dtype='int32')
                        target[:, :left_n_select] = np.copy(left_target[:, :size][left_idx[begin_batch : end_batch]])
                        right_target_chosen = np.copy(right_target[:, -size:][right_idx[begin_batch : end_batch]])
                        if size == 0:
                            right_target_chosen = np.zeros([end_batch - begin_batch, 0], dtype='int32')
                        right_n_select = right_target_chosen.shape[1]
                        non_zero_locations = np.where(right_target_chosen != 0)
                        right_target_chosen[non_zero_locations] += num.shape[1]
                        target[:, -right_n_select:] += right_target_chosen
                        target = np.append(np.zeros([end_batch - begin_batch, j], dtype=int), target, axis=1)
                        denominator = np.sqrt(factorial(j)) * left_denominator[left_idx[begin_batch : end_batch]] * right_denominator[right_idx[begin_batch : end_batch]]
                        start = time.time()
                        haf, haf_time, sigma_time = A_elem(Sigma, target, denominator, max_memory_in_gb)
                        tot_a_elem_time += time.time() - start
                        tot_haf_time += haf_time
                        tot_sigma_time += sigma_time
                        gpu_Gamma[right_idx[begin_batch : end_batch], left_idx[begin_batch : end_batch]] = haf / Z / Lambda[left_idx[begin_batch : end_batch]]
                Gamma[:, :, j] = gpu_Gamma
        print('Total {}, a_elem {}, haf {}, sigma {}.'.format(time.time() - real_start, tot_a_elem_time, tot_haf_time, tot_sigma_time))
    
        np.save(path + f"Gamma_{compute_site}.npy", Gamma)
        if compute_site < M - 1:
            np.save(path + f"Lambda_{compute_site}.npy", Lambda)

def plot_x_function_withpostsection(samples):

    position=int(samples[0].shape[0])-1
    # 
    x_grid = np.linspace(-5, 5, 101)
    
    sample_bins = np.clip(samples[:, position].astype(int), 0, len(x_grid) - 1)
    col2_real_filtered = x_grid[sample_bins]
    print(col2_real_filtered.shape)
    # 
    counts, bin_edges = np.histogram(col2_real_filtered, bins=101, range=(-5, 5))
    
    # 4. plot
    fig=plt.figure(figsize=(8, 4))
    plt.bar(x_grid, counts, width=0.1, align='center', color='skyblue', edgecolor='gray')
    plt.xlabel("x")
    plt.ylabel("Counts")
    plt.title("Sampling in x-space")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

def plot_x_function_withpostsection_r(samples,length=5):

    position=int(samples[0].shape[0])-1
    # 
    x_grid = np.linspace(-length, length, 101)
    
    sample_bins = np.clip(samples[:, position].astype(int), 0, len(x_grid) - 1)
    col2_real_filtered = x_grid[sample_bins]
    print(col2_real_filtered.shape)
    # 
    counts, bin_edges = np.histogram(col2_real_filtered, bins=101, range=(-length, length))
    
    # 4. plot
    fig=plt.figure(figsize=(8, 4))
    plt.bar(x_grid, counts, width=2*length/100, align='center', color='skyblue', edgecolor='gray')
    plt.xlabel("x")
    plt.ylabel("Counts")
    plt.title("Sampling in x-space")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()


def select_samples_by_postselection(samples, post):
    """Return rows of samples that match all postselection constraints.

    Examples
    --------
    samples_select = select_samples_by_postselection(samples, [[0, 2], [1, 2]])
    """
    samples = np.asarray(samples)
    if samples.ndim != 2:
        raise ValueError("samples must be a 2D array with shape (N, M).")

    post = np.asarray(post, dtype=int)
    if post.size == 0:
        return samples.copy()
    post = post.reshape(-1, 2)

    if np.any(post[:, 0] < 0) or np.any(post[:, 0] >= samples.shape[1]):
        raise ValueError(f"post mode index must be in [0, {samples.shape[1] - 1}].")

    mask = np.ones(samples.shape[0], dtype=bool)
    for mode, value in post:
        mask &= samples[:, int(mode)] == int(value)
    return samples[mask]


def plot_x_function_withpostsection2(samples,scale = np.sqrt(2*np.pi)/2*1):

    position=int(samples[0].shape[0])-1
    col1 = samples[:, 0]
    
    
    x_grid = np.linspace(-5, 5, 101)
    
    #mask = (col1 == photons)
    
    col2_real_filtered = x_grid[samples[:, position].astype(int) - 1]
    
    counts, bin_edges = np.histogram(col2_real_filtered, bins=101, range=(-5, 5))
    
    
    bin_weights = 2 * (((x_grid / scale - 0.5) // 1) % 2) - 1  # shape = (101,)
    
    all_ns = np.arange(-20, 21)  # 
    x_bounds = scale * (all_ns + 0.5)
    x_bounds = np.sort(x_bounds[(x_bounds >= -5) & (x_bounds <= 5)])
    
    x_edges = np.concatenate(([-5.0], x_bounds, [5.0]))
    
    
    # —— 3. plot —— 
    fig, ax = plt.subplots(figsize=(8, 4))
    
    for i in range(len(x_edges) - 1):
        left = x_edges[i]
        right = x_edges[i + 1]
        x_mid = 0.5 * (left + right)
        sign_mid = 2 * (((x_mid / scale - 0.5) // 1) % 2) - 1
    
        if sign_mid > 0:
            facecolor = "lavender"   # +1 
        else:
            facecolor = "lightcoral" # -1
    
        #
        ax.axvspan(left, right, ymin=0, ymax=1, facecolor=facecolor, alpha=0.3)
    
    # 
    ax.bar(x_grid, counts, width=0.1, align="center", color="skyblue", edgecolor="gray")
    
    ax.set_xlabel("x")
    ax.set_ylabel("Counts")
    ax.set_title("GKP with Pauli measurement")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

    ### calulate
    signs = 2 * (((col2_real_filtered / scale - 0.5) // 1) % 2) - 1
    
    num_data = col2_real_filtered.size
    num_plus = np.count_nonzero(signs == +1)
    num_minus = np.count_nonzero(signs == -1)
    sign_fraction = (num_plus - num_minus) / num_data
    print(f"+1 results = {num_plus},    -1 results = {num_minus}")
    print(f" Pauli Output = {sign_fraction:.6f}")

def plot_x_function_withpostsection3(samples,length=5,scale = np.sqrt(2*np.pi)/2*1):

    position=int(samples[0].shape[0])-1
    col1 = samples[:, 0]
    
    
    x_grid = np.linspace(-length, length, 101)
    
    #mask = (col1 == photons)
    
    col2_real_filtered = x_grid[samples[:, position].astype(int) - 1]
    
    counts, bin_edges = np.histogram(col2_real_filtered, bins=101, range=(-length, length))
    
    
    bin_weights = 2 * (((x_grid / scale - 0.5) // 1) % 2) - 1  # shape = (101,)
    
    all_ns = np.arange(-20, 21)  # 
    x_bounds = scale * (all_ns + 0.5)
    x_bounds = np.sort(x_bounds[(x_bounds >= -length) & (x_bounds <= length)])
    
    x_edges = np.concatenate(([-length], x_bounds, [length]))
    
    
    # —— 3. plot —— 
    fig, ax = plt.subplots(figsize=(8, 4))
    
    for i in range(len(x_edges) - 1):
        left = x_edges[i]
        right = x_edges[i + 1]
        x_mid = 0.5 * (left + right)
        sign_mid = 2 * (((x_mid / scale - 0.5) // 1) % 2) - 1
    
        if sign_mid > 0:
            facecolor = "lavender"   # +1 
        else:
            facecolor = "lightcoral" # -1
    
        #
        ax.axvspan(left, right, ymin=0, ymax=1, facecolor=facecolor, alpha=0.3)
    
    # 
    ax.bar(x_grid, counts, width=2*length/100, align="center", color="skyblue", edgecolor="gray")
    
    ax.set_xlabel("x")
    ax.set_ylabel("Counts")
    ax.set_title("GKP with Pauli measurement")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

    ### calulate
    signs = 2 * (((col2_real_filtered / scale - 0.5) // 1) % 2) - 1
    
    num_data = col2_real_filtered.size
    num_plus = np.count_nonzero(signs == +1)
    num_minus = np.count_nonzero(signs == -1)
    sign_fraction = (num_plus - num_minus) / num_data
    print(f"+1 results = {num_plus},    -1 results = {num_minus}")
    print(f" Pauli Output = {sign_fraction:.6f}")


def plot_x_function_withpostsection4(samples,x_grid,length=5,scale = np.sqrt(2*np.pi)/2*1):

    position=int(samples[0].shape[0])-1
    col1 = samples[:, 0]
    
    
    #x_grid = np.linspace(-length, length, 101)
    
    #mask = (col1 == photons)
    
    col2_real_filtered = x_grid[samples[:, position].astype(int) - 1]
    
    counts, bin_edges = np.histogram(col2_real_filtered, bins=101, range=(-length, length))
    
    
    bin_weights = 2 * (((x_grid / scale - 0.5) // 1) % 2) - 1  # shape = (101,)
    
    all_ns = np.arange(-20, 21)  # 
    x_bounds = scale * (all_ns + 0.5)
    x_bounds = np.sort(x_bounds[(x_bounds >= -length) & (x_bounds <= length)])
    
    x_edges = np.concatenate(([-length], x_bounds, [length]))
    
    
    # —— 3. plot —— 
    fig, ax = plt.subplots(figsize=(8, 4))
    
    for i in range(len(x_edges) - 1):
        left = x_edges[i]
        right = x_edges[i + 1]
        x_mid = 0.5 * (left + right)
        sign_mid = 2 * (((x_mid / scale - 0.5) // 1) % 2) - 1
    
        if sign_mid > 0:
            facecolor = "lavender"   # +1 
        else:
            facecolor = "lightcoral" # -1
    
        #
        ax.axvspan(left, right, ymin=0, ymax=1, facecolor=facecolor, alpha=0.3)
    
    # 
    ax.bar(x_grid, counts, width=2*length/100, align="center", color="skyblue", edgecolor="gray")
    
    ax.set_xlabel("x")
    ax.set_ylabel("Counts")
    ax.set_title("GKP with Pauli measurement")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

    ### calulate
    signs = 2 * (((col2_real_filtered / scale - 0.5) // 1) % 2) - 1
    
    num_data = col2_real_filtered.size
    num_plus = np.count_nonzero(signs == +1)
    num_minus = np.count_nonzero(signs == -1)
    sign_fraction = (num_plus - num_minus) / num_data
    print(f"+1 results = {num_plus},    -1 results = {num_minus}")
    print(f" Pauli Output = {sign_fraction:.6f}")

def gaussian_purity(covariance_matrix):
    
    # 
    det_V = np.linalg.det(covariance_matrix)
    
    # 
    purity = 1.0 / np.sqrt(det_V)
    return purity


def First_decomposition (sq_cov,chi,d,path,max_dim):

    M = len(sq_cov) // 2  
    for compute_site in range(M - 1):
        res, num, S_l = get_cumsum_kron(sq_cov, compute_site + 1, max_dim = max_dim, chi = chi, cutoff = d)
        print("Fidelity after cutoff, node",compute_site, ":",np.sum(res))
        np.save(path + f'res_{compute_site}.npy', res)
        np.save(path + f'num_{compute_site}.npy', num)
        np.save(path + f'S_{compute_site}.npy', S_l)



def make_quadrature_projectors(d, angles, x_grid):
    """
    Precompute quadrature projectors Π_{θ,x} in Fock basis under ℏ=2.
    Returns P[j,i] = |ψ_{θ,i}><ψ_{θ,i}| for each angle j and position i.
    """
    L = len(x_grid)
    J = len(angles)
    P = np.zeros((J, L, d, d), dtype=complex)

    # normalization for ψ0 under ℏ=2
    norm0 = (1.0/(2*pi))**0.25
    env = np.exp(- x_grid**2 / 4)

    for j, θ in enumerate(angles):
        for i, x in enumerate(x_grid):
            # build |ψ(x;θ)> in Fock basis
            psi = np.zeros(d, dtype=complex)
            for n in range(d):
                Hn_val = hermite(n)(x/np.sqrt(2))
                psi[n] = (norm0 / np.sqrt(2**n * factorial(n))) * Hn_val * env[i] * np.exp(-1j * n * θ)
            # projector
            P[j, i] = np.outer(psi, psi.conj())
    return P


def iterative_ml_reconstruction(samples, angles, x_grid, d, iterations=50):
    """
    Iterative maximum-likelihood state reconstruction (Lvovsky 2004).

    Parameters:
    - samples: array of shape (J, raw_len), sampled grid-bin indices for each angle
    - angles: array of J measurement angles
    - x_grid: array of L grid points
    - d: Fock truncation dimension
    - iterations: number of ML iterations

    Returns:
    - rho: reconstructed density matrix (d x d)
    """
    samples = np.asarray(samples)
    J, _ = samples.shape

    # Bee/TN homodyne sampling returns integer bins in [0, len(x_grid)-1].
    # Do not map with x_grid[index - 1]: bin 0 would wrap to the right edge.
    L = len(x_grid)
    counts = np.zeros((J, L), dtype=float)
    for j in range(J):
        idx = np.asarray(samples[j], dtype=int)
        if np.any((idx < 0) | (idx >= L)):
            raise ValueError(
                f"Tomography sample index out of range: min={idx.min()}, max={idx.max()}, L={L}"
            )
        counts[j] = np.bincount(idx, minlength=L)[:L]

    # Precompute projectors
    P = make_quadrature_projectors(d, angles, x_grid)

    # Initialize rho as maximally mixed
    rho = np.eye(d, dtype=complex) / d
    for _ in range(iterations):
        # R must be complex dtype
        R = np.zeros((d, d), dtype=complex)
        for j in range(J):
            for i in range(L):
                Π = P[j, i]
                p = np.real(np.trace(Π @ rho))
                if p > 0:
                    R += counts[j, i] * (Π / p)
        rho = R @ rho @ R
        rho /= np.trace(rho)
    return rho



def wigner_sf(rho, xvec):
    eng = sf.Engine("fock", backend_options={"cutoff_dim": rho.shape[0]})
    prog = sf.Program(1)

    with prog.context as q:
        DensityMatrix(rho) | q[0]

    state = eng.run(prog).state
    W = state.wigner(0, xvec, xvec)  # xvec is the same as your x_grid

    return W

def simulate_ml_tomography(path, path_copy, d, chi, M, N, n, post_P, q_min=-5, q_max=5, dq=0.1, N_angles=12, steps=50):
    angles = np.linspace(0, pi, N_angles, endpoint=False)
    x_grid = np.arange(q_min, q_max + dq, dq)
    
    # collect samples per angle
    samples = []
    for theta in angles:
        # reset and convert Gamma for this theta
        for mode_idx in range(M):
            gamma_orig = np.load(path + f"Gamma_{mode_idx}.npy")
            np.save(path_copy + f"Gamma_{mode_idx}.npy", gamma_orig)
        convert_selected_gamma_to_qtheta_r(path_copy, d, [(M-1,{'theta':str(theta)})], q_min, q_max, dq)
        samp = sampling_TN_post_selection(chi, path_copy, M, N, n, post_P, iterations=1)
    
        position = int(samp[0].shape[0]) - 1
        # Filter positions
        col_real = samp[:, position]
        samples.append(col_real)  # only mode 2

    
    rho_ml= iterative_ml_reconstruction(samples, angles, x_grid, d, steps)
    W=wigner_sf(rho_ml, x_grid)

    return W,x_grid


def simulate_ml_tomography_r(path, path_copy, d, chi, M, N, n, Measure,post_P,q_min=-5, q_max=5, dq=0.1, N_angles=12, steps=50):
    angles = np.linspace(0, pi, N_angles, endpoint=False)
    x_grid = np.arange(q_min, q_max + dq, dq)
    
    # collect samples per angle
    samples = []
    for theta in angles:
        # reset and convert Gamma for this theta
        for mode_idx in range(M):
            gamma_orig = np.load(path + f"Gamma_{mode_idx}.npy")
            np.save(path_copy + f"Gamma_{mode_idx}.npy", gamma_orig)
        convert_selected_gamma_to_qtheta_r(path_copy, d, Measure+[(M-1,{'theta':str(theta)})], q_min, q_max, dq)
        samp = sampling_TN_post_selection(chi, path_copy, M, N, n, post_P, iterations=1)
    
        position = int(samp[0].shape[0]) - 1
        # Filter positions
        col_real = samp[:, position]
        samples.append(col_real)  # only mode 2

    
    rho_ml= iterative_ml_reconstruction(samples, angles, x_grid, d, steps)
    W=wigner_sf(rho_ml, x_grid)

    return W,x_grid

def plot_wigner_marginals(W, x, p, title, GKP='rect'):
    hbar = 2
    ## To do: add colorbar
    # Start with a square Figure.
    fig = plt.figure(figsize=(6,6))
    # Add a gridspec with two rows and two columns and a ratio of 1 to 4 between
    # the size of the marginal Axes and the main Axes in both directions.
    # Also adjust the subplot parameters for a square plot.
    gs = fig.add_gridspec(2,2,  width_ratios=(1,4), height_ratios=(1,4),
                          left=0.1, right=0.9, bottom=0.1, top=0.9,
                          wspace=0.1, hspace=0.1)
    # Create the Axes.
    ax = fig.add_subplot(gs[1, 1])
    ax_x = fig.add_subplot(gs[0, 1], sharex = ax)
    ax_p = fig.add_subplot(gs[1, 0], sharey = ax)
    
    marginal_x = np.sum(W,axis=0)*np.diff(p)[0]
    marginal_y = np.sum(W,axis=1)*np.diff(x)[0]

    W = np.round(W.real, 4)
    scale = np.max(W.real)
    nrm = mpl.colors.Normalize(-scale, scale)

    if GKP == 'rect':
        grid = np.sqrt(hbar*np.pi)
        ax.contourf(x /grid, p/grid, W, 100, cmap=cm.RdBu, norm = nrm)
        ax.set_xlabel(r"$x(\sqrt{\hbar\pi})^{-1}$", fontsize=15)
        #ax.set_ylabel(r"$p(\sqrt{\hbar\pi})^{-1}$", fontsize=12)
        ax_p.set_ylabel(r"$p(\sqrt{\hbar\pi})^{-1}$", fontsize=15)
        ax.grid('on')
    elif GKP =='square':
        grid = np.sqrt(hbar*np.pi/2)
        ax.contourf(x/grid, p/grid, W, 100, cmap=cm.RdBu, norm = nrm)
        ax.set_xlabel(r"$x(\sqrt{\hbar\pi/2})^{-1}$", fontsize=15)
        #ax.set_ylabel(r"$p(\sqrt{\hbar\pi/2})^{-1}$", fontsize=12)
        ax_p.set_ylabel(r"$p(\sqrt{\hbar\pi/2})^{-1}$", fontsize=15)
        ax.grid('on')
    else:
        ax.contourf(x, p, W, 100, cmap=cm.RdBu, norm = nrm)
        grid = 1
        ax.set_xlabel(r"$x$", fontsize=15)
        ax_p.set_ylabel(r"$p$", fontsize=15)

    ax.set_aspect("equal")

    
    ax_x.plot(x/grid, marginal_x)
    ax_p.plot(marginal_y, x/grid)
    
    ax_x.tick_params(axis = 'x',labelbottom = False)
    ax.tick_params(axis = 'y', labelleft=False)
    ax_x.grid('on')
    ax_p.grid('on')
    ax_x.set_ylabel(r'$P(x)$')
    ax_p.set_xlabel(r'$P(p)$')
    ax_p.invert_xaxis()
    plt.suptitle(title)
    fig.tight_layout()
    
    return  marginal_x, marginal_y


def SDP_decomposition(cov_matrix, tol=1e-6):
    """
    Perform SDP-based decomposition of a covariance matrix.

    Args:
        cov_matrix (np.ndarray): Covariance matrix of size (2M, 2M)
        tol (float): Threshold for sparsifying the covariance matrix

    Returns:
        sq_cov (np.ndarray): SDP-optimized matrix
    """
    M = len(cov_matrix) // 2
    tol = 1e-6                    
    mask = np.abs(cov_matrix) >= tol
    cov = sparse.csr_matrix(cov_matrix * mask)

    omega = np.array([[0, 1], [-1, 0]])
    Omega = np.kron(omega, np.eye(M))

    n = 2 * M
    X = cp.Variable((n,n), symmetric=True)
    constraints = [cp.bmat([[X, Omega], [-Omega, X]]) >> 0]
    constraints += [cov - X >> 0]
    prob = cp.Problem(cp.Minimize(cp.trace(X)),
                        constraints)

    start=time.time()
    prob.solve(solver = cp.MOSEK)
    end=time.time()

    sq_cov = X.value
    print('Total time of SDP optimization:',end-start,'s')

    return X.value

def SDP_decomposition_v2(cov_matrix,cov_matrix2, tol=1e-6):
    """
    Perform SDP-based decomposition of a covariance matrix.

    Args:
        cov_matrix (np.ndarray): Covariance matrix of size (2M, 2M)
        tol (float): Threshold for sparsifying the covariance matrix

    Returns:
        sq_cov (np.ndarray): SDP-optimized matrix
    """
    M = len(cov_matrix) // 2
    tol = 1e-6                    
    mask = np.abs(cov_matrix) >= tol
    cov = sparse.csr_matrix(cov_matrix * mask)

    omega = np.array([[0, 1], [-1, 0]])
    Omega = np.kron(omega, np.eye(M))
    cov_matrix2 = cp.Constant(cov_matrix2)
    n = 2 * M
    X = cp.Variable((n,n), symmetric=True)
    constraints = [X - 1j * Omega >> 0]
    constraints += [cov - X >> 0]
    constraints += [cov_matrix2 >> cov]
    constraints += [cp.trace(cov_matrix2) >= cp.trace(cov)]
    prob = cp.Problem(cp.Minimize(cp.trace(X)),
                        constraints)

    start=time.time()
    prob.solve(solver = cp.MOSEK)
    end=time.time()

    sq_cov = X.value
    print('Total time of SDP optimization:',end-start,'s')

    return X.value



def plot_point_correlation(T1, MPS, squashed, title=None,Lable=None):
    """
    Plot point-by-point comparison between MPS and squashed vs ideal (identity).
    If title is None, attempt to infer the name/expression passed as the first argument
    (T1) in the caller's source line and use that string as the plot title. Falls back
    to "T1" if inference fails.

    Parameters
    ----------
    T1 : array-like
        x-values (second_order).
    MPS : array-like
        y-values of MPS results (same length as T1).
    squashed : array-like
        y-values of squashed simulation results (same length as T1).
    title : str or None
        If provided, used as the plot title. If None, attempt to infer caller arg name.
    """
    # try to infer title from caller source if title not provided
    if title is None:
        try:
            # get the calling frame (one level up)
            caller_frame = inspect.currentframe().f_back
            frame_info = inspect.getframeinfo(caller_frame)
            code_context = frame_info.code_context
            if code_context:
                # take the source line where function was called (strip leading/trailing whitespace)
                line = code_context[0].strip()
                # naive parse: find parentheses content of the call and take first argument before top-level comma
                # this handles typical one-line calls like: plot_point_correlation(second_order, a, b)
                start = line.find('(')
                end = line.rfind(')')
                if start != -1 and end != -1 and end > start:
                    args_text = line[start+1:end]
                    # split on commas but only top-level split (naive): we split and take first piece
                    first_arg = args_text.split(',', 1)[0].strip()
                    # remove potential keyword like T1=var
                    if '=' in first_arg:
                        first_arg = first_arg.split('=', 1)[1].strip()
                    title = first_arg if first_arg else "T1"
                else:
                    title = "T1"
            else:
                title = "T1"
        except Exception:
            title = "T1"

    # convert to numpy arrays and basic validation
    T1 = np.asarray(T1, dtype=float).ravel()
    MPS = np.asarray(MPS, dtype=float).ravel()
    squashed = np.asarray(squashed, dtype=float).ravel()
    if not (T1.size == MPS.size == squashed.size):
        raise ValueError("T1, MPS and squashed must have the same length.")
    if T1.size == 0:
        raise ValueError("Input arrays must be non-empty.")
    
    # fit linear regressions (degree 1)
    slope1, intercept1 = np.polyfit(T1, MPS, 1)
    slope2, intercept2 = np.polyfit(T1, squashed, 1)
    print(slope1, slope2)
    
    # determine plotting range
    t_min = float(np.min(T1))
    t_max = float(np.max(T1))
    if np.isclose(t_min, t_max):
        eps = 0.01 if t_min == 0 else abs(t_min) * 0.01
        t_min -= eps
        t_max += eps
    xlo, xhi = t_min - (t_max-t_min)*0.005, t_max +  (t_max-t_min)*0.005
    
    # line sampling
    t = np.linspace(xlo, xhi, 200)
    
    # smaller figure and reduced font sizes
    fig, ax = plt.subplots(figsize=(4.5, 3.6))  # smaller canvas
    marker_size = 6   # smaller markers on plot
    lw_fit = 1.0      # thinner fit lines
    title_fs = 12
    label_fs = 11
    tick_fs = 10

    # Legend-specific smaller settings
    legend_fs = 8            # legend font size (smaller)
    legend_markerscale = 0.7 # shrink marker in legend
    legend_handlelength = 0.9
    legend_handletextpad = 0.2
    legend_borderpad = 0.25
    legend_labelspacing = 0.25

    ax.scatter(T1, MPS, label="MPS", s=marker_size)
    ax.scatter(T1, squashed, label=Lable, s=marker_size)
    ax.plot(t, t, color='C2', linewidth=lw_fit, label="Ideal")  # identity
    ax.plot(t, slope1 * t + intercept1, color='C0', linewidth=lw_fit,
            label=f"MPS fit: y={slope1:.3f}x+{intercept1:.3f}")
    ax.plot(t, slope2 * t + intercept2, color='C1', linewidth=lw_fit,
            label=Lable+ f" fit: y={slope2:.3f}x+{intercept2:.3f}")
    
    # set title to inferred/provided title string
    ax.set_title(str(title), fontsize=title_fs)

    ax.set_xlabel("Ideal", fontsize=label_fs)
    ax.set_ylabel("Comparison", fontsize=label_fs)
    
    # ticks and limits
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(xlo, xhi)
    ticks = np.linspace(xlo, xhi, 3)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(axis='both', which='major', labelsize=tick_fs)
    
    # create a compact legend (fancybox to allow pad control); reduce frame size & text size
    legend = ax.legend(
        fontsize=legend_fs,
        markerscale=legend_markerscale,
        handlelength=legend_handlelength,
        handletextpad=legend_handletextpad,
        borderpad=legend_borderpad,
        labelspacing=legend_labelspacing,
        fancybox=True,
        framealpha=0.9,
        loc='upper left'
    )
    # further shrink legend frame appearance
    frame = legend.get_frame()
    try:
        frame.set_boxstyle("round", pad=0.2)
    except Exception:
        pass
    frame.set_linewidth(0.4)
    frame.set_alpha(0.9)

    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    return fig, ax



def Gaussian_sampling_v1 (cov_matrix,local_path, d=6, chi=100,dd=12, N=1000, n=100,iterations=1):
    """
    Function to sample from a Gaussian state with given covariance matrix.
    """
    path = local_path+'_d_{d}_chi_{chi}'
    M = len(cov_matrix) // 2
    print("Root Directory:", path)

    ###################################### Doing decomposition ###################################### 
    sq_cov=SDP_decomposition(cov_matrix, tol=1e-6)

    First_decomposition (sq_cov,chi,d,path,max_dim=10 ** 6)

    ######################################## Biulding MPS ######################################

        
    build_MPS(sq_cov,chi,d,path)

    ######################################## Sampling ######################################
    thermal_cov = cov_matrix - sq_cov
    thermal_cov = thermal_cov + 1.000001 * np.eye(len(thermal_cov)) * np.abs(np.min(np.linalg.eigvalsh(thermal_cov))) +1e-6 * np.eye(len(thermal_cov))
    sqrtW = np.linalg.cholesky(thermal_cov)
    M = sqrtW.shape[0] // 2
    Lambda = np.zeros([chi, M - 1], dtype='float32')


    for i in range(M - 1):
            Lambda[:, i] = np.load(path + f"Lambda_{i}.npy")
        
    for i in range(iterations):
        samples = np.zeros([0, M], dtype='int8')
        for begin_batch in range(0, N, n):
            end_batch = min(N, begin_batch + n)
            samples_in_parallel = end_batch - begin_batch
            subsamples = sampling(chi, path, dd, Lambda, sqrtW, samples_in_parallel, False)
            samples = np.concatenate([samples, subsamples], axis=0)
            np.save(path + f"samples_{i}.npy", samples)


    return samples


def Multi_points_correlations (cov_matrix):

    from thewalrus.quantum import photon_number_cumulant
    M = len(cov_matrix) // 2


    first_order = np.zeros(M)  # ideal first_order
    for i in range(M):
        modes = [i, i + M] 
        sub_cov = cov_matrix[np.ix_(modes, modes)] 
        first_order[i] = np.trace(sub_cov - np.eye(2)) / 4 

    second_order = []  # ideal second_order
    for i in range(M):
        for j in range(i + 1, M):
            second_order.append(photon_number_cumulant(np.zeros(len(cov_matrix)), cov_matrix, [i, j])) 


    third_order = []  # ideal second_order
    for i in range(M):
        for j in range(i + 1, M):
            for k in range(j + 1, M):
                third_order.append(photon_number_cumulant(np.zeros(len(cov_matrix)), cov_matrix, [i, j,k]))

    return first_order, second_order, third_order



def Multi_points_correlations_MPS (samples):
    M=samples.shape[1]

    first_order_MPS = np.average(samples, axis = 0)

    second_order_MPS = [] 
    for i in tqdm(range(M)):
        for j in range(i + 1, M):
            second_order_MPS.append(np.average(np.prod(samples[:, [i, j]], axis = 1)) - first_order_MPS[i] * first_order_MPS[j]) 

    samples_MPS=samples
    third_order_MPS = [] 
    for i in tqdm(range(M)):
        for j in range(i + 1, M):
            for k in range(j + 1, M):

                s_MPS1=np.average(np.prod(samples_MPS[:, [i, j]], axis = 1)) - first_order_MPS[i] * first_order_MPS[j]
                s_MPS2=np.average(np.prod(samples_MPS[:, [i, k]], axis = 1)) - first_order_MPS[i] * first_order_MPS[k]
                s_MPS3=np.average(np.prod(samples_MPS[:, [j, k]], axis = 1)) - first_order_MPS[j] * first_order_MPS[k]

                third_order_MPS.append(np.average(np.prod(samples_MPS[:, [i, j,k]], axis = 1)) - first_order_MPS[i] * first_order_MPS[j]*first_order_MPS[k]-s_MPS1*first_order_MPS[k]-s_MPS2*first_order_MPS[j]-s_MPS3*first_order_MPS[i])    
    return first_order_MPS, second_order_MPS, third_order_MPS



def compute_marginals_from_cov(cov_matrix, cutoff=8, hbar=2.0):

    from thewalrus.quantum import density_matrix_element
    M = len(cov_matrix) // 2

    P1 = np.zeros((M, cutoff+1))
    for i in range(M):
        modes = [i, i + M] 
        sub_cov = cov_matrix[np.ix_(modes, modes)] 
        for n in range(cutoff+1):
            P1[i, n] = np.real(density_matrix_element(np.zeros(2), sub_cov , [n], [n], hbar=hbar))

    # two-order greedy marginals
    P2 = np.zeros((M, M, cutoff+1, cutoff+1))
    for i in range(M):
        for j in range(i, M):
            modes = [i,j, i + M,j + M] 
            sub_cov = cov_matrix[np.ix_(modes, modes)] 
            for n_i in range(cutoff+1):
                for n_j in range(cutoff+1):
                    # joint Fock probability
                    P2[i, j, n_i, n_j] = np.real(density_matrix_element(np.zeros(2*2), sub_cov, [n_i, n_j], [n_i, n_j], hbar=hbar))
                    P2[j, i, n_j, n_i] = P2[i, j, n_i, n_j]  # 


    return P1, P2


def Sample_from_greedy(P1, P2, N_sample, cutoff=None, max_iters=10, verbose=False, rng=None):
    """
    Greedy sampler that iteratively modifies an N_sample x M integer matrix to match P1 and P2.
    Args:
        P1: ndarray shape (M, c1) or (M, cutoff+1); single-mode distributions (rows sum -> 1)
        P2: ndarray shape (M, M, c1, c1) joint distributions for pairs (i<j) ; symmetric expected
        N_sample: int, number of samples (rows)
        cutoff: int, max photon number (inferred from P1 if None)
        max_iters: int, maximum full sweeps
        verbose: bool
        rng: numpy Generator or seed (None -> default_rng)
    Returns:
        samples: ndarray (N_sample, M), integers in [0, cutoff]
        info: dict with final loss and target/empirical counts (optional)
    """
    # RNG handling
    if rng is None:
        rng = np.random.default_rng()
    elif isinstance(rng, (int, np.integer)):
        rng = np.random.default_rng(int(rng))

    P1 = np.asarray(P1, dtype=float)
    P2 = np.asarray(P2, dtype=float)

    M = P1.shape[0]

    # determine cutoff from P1 if not provided
    if cutoff is None:
        cutoff = P1.shape[1] - 1
    # ensure P1 has length cutoff+1 per row: pad or trim
    if P1.shape[1] < cutoff + 1:
        pad_width = cutoff + 1 - P1.shape[1]
        P1 = np.pad(P1, ((0, 0), (0, pad_width)), mode='constant', constant_values=0.0)
    elif P1.shape[1] > cutoff + 1:
        P1 = P1[:, :cutoff+1].copy()

    # normalize P1 rows and fix all-zero rows
    for m in range(M):
        s = P1[m].sum()
        if s <= 0:
            P1[m, :] = 0.0
            P1[m, 0] = 1.0
        else:
            P1[m] = P1[m] / s

    # ensure P2 has shape (M,M,cutoff+1,cutoff+1). If smaller, pad zeros.
    if P2.shape != (M, M, cutoff+1, cutoff+1):
        newP2 = np.zeros((M, M, cutoff + 1, cutoff + 1), dtype=float)
        min0 = min(P2.shape[2], cutoff+1)
        min1 = min(P2.shape[3], cutoff+1)
        newP2[:, :, :min0, :min1] = P2[:, :, :min0, :min1]
        P2 = newP2

    # enforce symmetry (averaging small numerical mismatches)
    for i in range(M):
        for j in range(i+1, M):
            avg = 0.5 * (P2[i, j] + P2[j, i].T)
            P2[i, j] = avg
            P2[j, i] = avg.T

    # target counts (integer)
    T1 = np.rint(N_sample * P1).astype(int)     # shape (M, c+1)
    T2 = np.rint(N_sample * P2).astype(int)     # shape (M, M, c+1, c+1)

    # initialize samples by drawing each column independently from P1
    samples = np.zeros((N_sample, M), dtype=int)
    choices = np.arange(cutoff + 1)
    for m in range(M):
        probs = P1[m]
        # guard: ensure sum==1 (floating rounding)
        probs = probs / probs.sum()
        # draw
        samples[:, m] = rng.choice(choices, size=N_sample, p=probs)

    # build counts C1 and C2 (store only i<j)
    C1 = np.zeros((M, cutoff + 1), dtype=int)
    for m in range(M):
        vals, counts = np.unique(samples[:, m], return_counts=True)
        C1[m, vals] = counts

    C2 = np.zeros((M, M, cutoff + 1, cutoff + 1), dtype=int)
    for i in range(M):
        for j in range(i+1, M):
            # accumulate joint counts for pair (i,j)
            # vectorized approach:
            a = samples[:, i]
            b = samples[:, j]
            # flatten indices: idx = a*(cutoff+1)+b
            idx = a * (cutoff + 1) + b
            # bincount
            binc = np.bincount(idx, minlength=(cutoff+1)*(cutoff+1))
            C2[i, j] = binc.reshape((cutoff+1, cutoff+1))
            C2[j, i] = C2[i, j].T

    # helper: compute total L1 loss (sum over all i of |C1-T1| plus sum_{i<j} |C2-T2|)
    def total_L1(C1, T1, C2, T2):
        d1 = np.abs(C1 - T1).sum()
        # sum only i<j
        d2 = 0
        for i in range(M):
            for j in range(i+1, M):
                d2 += np.abs(C2[i, j] - T2[i, j]).sum()
        return d1 + d2

    current_loss = total_L1(C1, T1, C2, T2)
    if verbose:
        print(f"Initial L1 loss = {current_loss}")

    # precompute mode lists to speed loops
    mode_list = list(range(M))

    # greedy iterative improvement
    for it in range(max_iters):
        improved = False
        if verbose:
            print(f"--- Sweep {it+1}/{max_iters}, current_loss={current_loss} ---")
        # randomize visiting order
        rows = np.arange(N_sample)
        rng.shuffle(rows)
        cols = np.arange(M)
        rng.shuffle(cols)

        for d in rows:
            for m in cols:
                old = int(samples[d, m])
                best = old
                best_delta = 0  # negative numbers are improvements
                # try candidates 0..cutoff
                for cand in range(cutoff + 1):
                    if cand == old:
                        continue
                    delta = 0
                    # contribution to C1 for mode m
                    before_old = C1[m, old] - T1[m, old]
                    after_old = before_old - 1
                    delta += abs(after_old) - abs(before_old)
                    before_new = C1[m, cand] - T1[m, cand]
                    after_new = before_new + 1
                    delta += abs(after_new) - abs(before_new)
                    # contribution to C2: pairs (m,k) for k != m
                    for k in mode_list:
                        if k == m:
                            continue
                        vk = int(samples[d, k])
                        if m < k:
                            before_pair = C2[m, k, old, vk] - T2[m, k, old, vk]
                            after_pair = before_pair - 1
                            delta += abs(after_pair) - abs(before_pair)
                            before_pair = C2[m, k, cand, vk] - T2[m, k, cand, vk]
                            after_pair = before_pair + 1
                            delta += abs(after_pair) - abs(before_pair)
                        else:
                            # k < m, note indices in storage are (k,m) with reversed role
                            before_pair = C2[k, m, vk, old] - T2[k, m, vk, old]
                            after_pair = before_pair - 1
                            delta += abs(after_pair) - abs(before_pair)
                            before_pair = C2[k, m, vk, cand] - T2[k, m, vk, cand]
                            after_pair = before_pair + 1
                            delta += abs(after_pair) - abs(before_pair)
                    # update best
                    if delta < best_delta:
                        best_delta = delta
                        best = cand

                if best != old:
                    # apply update to C1
                    C1[m, old] -= 1
                    C1[m, best] += 1
                    # apply update to C2 pairs
                    for k in mode_list:
                        if k == m:
                            continue
                        vk = int(samples[d, k])
                        if m < k:
                            C2[m, k, old, vk] -= 1
                            C2[m, k, best, vk] += 1
                            C2[k, m, vk, old] -= 1
                            C2[k, m, vk, best] += 1
                        else:
                            C2[k, m, vk, old] -= 1
                            C2[k, m, vk, best] += 1
                            C2[m, k, old, vk] -= 1
                            C2[m, k, best, vk] += 1
                    samples[d, m] = best
                    current_loss += best_delta
                    improved = True

        if verbose:
            print(f"End sweep {it+1}, loss={current_loss}, improved={improved}")
        if not improved:
            if verbose:
                print("No improvement -> stop early.")
            break

    final_loss = total_L1(C1, T1, C2, T2)
    if verbose:
        print("Final L1 loss =", final_loss)

    info = {"final_loss": final_loss, "T1": T1, "T2": T2, "C1": C1, "C2": C2}
    return samples, info


# =========================
# IPS core from (cov, means)
# =========================

def moments_to_alpha_m(
    cov_matrix: np.ndarray,
    means=None,
    *,
    hbar: float = 2.0,
):
    """
    Convert covariance (in x,p representation) and means into:
      alpha_j = <a_j>
      m_{jk} = <a_j a_k> - alpha_j alpha_k
    Assumes cov_matrix order is [x1..xM, p1..pM], default hbar=2.
    """
    V = np.array(cov_matrix, dtype=np.float64, copy=False)
    if V.ndim != 2 or V.shape[0] != V.shape[1] or V.shape[0] % 2 != 0:
        raise ValueError("cov_matrix must be a 2M×2M real symmetric matrix ([x..., p...] order)")

    if hbar != 2.0:
        # If your V is defined with another ħ, rescale to ħ=2 convention
        scale = 2.0 / hbar
        V = V * scale
        means = None if means is None else (np.array(means, dtype=np.float64) * np.sqrt(scale))

    M2 = V.shape[0]
    M = M2 // 2

    if means is None:
        xbar = np.zeros(M)
        pbar = np.zeros(M)
    else:
        means = np.array(means, dtype=np.float64, copy=False).reshape(-1)
        if means.shape[0] != 2 * M:
            raise ValueError("means length must be 2M, matching cov_matrix dimension.")
        xbar = means[:M]
        pbar = means[M:]

    Vxx = V[:M, :M]
    Vpp = V[M:, M:]
    Vxp = V[:M, M:]  # symmetrized cross terms

    # Non-centered second moments
    Sxx = Vxx + np.outer(xbar, xbar)
    Spp = Vpp + np.outer(pbar, pbar)
    Sxp_sym = Vxp + np.outer(xbar, pbar)

    # a = (x + i p)/2  (ħ=2 convention)
    alpha = 0.5 * (xbar + 1j * pbar)

    # <a_j a_k> = 1/4 [ <x_j x_k> - <p_j p_k> + i (<x_j p_k> + <p_k x_j>) ]
    # where (<x_j p_k> + <p_k x_j>) = 2 * Sxp_sym[j,k]
    Eaa = 0.25 * (Sxx - Spp + 2j * Sxp_sym)

    # Centered anomalous second moment m = <a a> - alpha alpha^T
    m = Eaa - np.outer(alpha, alpha)

    return alpha, m


def ips_sample_once(
    alpha: np.ndarray,
    m: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate one IPS sample from alpha and m.
    Returns: photon number vector n (length M)
    """
    M = alpha.shape[0]
    if m.shape != (M, M):
        raise ValueError("m must be shape (M, M) and match alpha")
    n = np.zeros(M, dtype=int)

    # Singles: s_j ~ Poisson(|alpha_j|^2)
    lam_s = np.abs(alpha) ** 2
    s = rng.poisson(lam_s)
    n += s

    # Pairs: diagonal (j=j) and off-diagonal (j<k)
    # Diagonal: p_jj ~ Poisson(|m_jj|^2), contributes 2 photons to mode j
    lam_diag = np.abs(np.diag(m)) ** 2
    p_diag = rng.poisson(lam_diag)
    n += 2 * p_diag

    # Off-diagonal: sample j<k once, add 1 photon to both modes
    for j in range(M):
        for k in range(j + 1, M):
            lam_jk = np.abs(m[j, k]) ** 2
            if lam_jk <= 0:
                continue
            p = rng.poisson(lam_jk)
            if p:
                n[j] += p
                n[k] += p

    return n


def ips_sample_from_cov(
    cov_matrix,
    means=None,
    *,
    hbar: float = 2.0,
    num_samples: int = 1,
    seed=None,
) -> np.ndarray:
    """
    Wrapper: generate IPS samples directly from (cov, means).
    Returns array of shape (num_samples, M).
    """
    alpha, m = moments_to_alpha_m(np.asarray(cov_matrix), None if means is None else np.asarray(means), hbar=hbar)
    rng = np.random.default_rng(seed)
    samples = np.array([ips_sample_once(alpha, m, rng) for _ in range(num_samples)], dtype=int)
    return samples

def is_psd(matrix, tol=1e-8):
    # 
    eigvals = np.linalg.eigvalsh(matrix)  # 
    return np.all(eigvals > -tol)


def First_decomposition_HPC (compute_site,sq_cov,chi,d,path,max_dim):

    res, num, S_l = get_cumsum_kron(sq_cov, compute_site + 1, max_dim = max_dim, chi = chi, cutoff = d)
    print("Fidelity after cutoff, node",compute_site, ":",np.sum(res))
    np.save(path + f'res_{compute_site}.npy', res)
    np.save(path + f'num_{compute_site}.npy', num)
    np.save(path + f'S_{compute_site}.npy', S_l)


def build_MPS_HPC(compute_site,M,sq_cov,chi,d,path, max_memory_in_gb=1, err_tol=1e-10,max_dim = 10 ** 5, complex_type = 'complex64'):
    """
    Build MPS on CPU by computing Gamma tensors for each mode 0..M-1.

    Parameters:
    - chi: Schmidt dimension (int)
    - path: directory containing res_i.npy, num_i.npy, S_i.npy files (string)
    - M: number of modes (int)
    - d: Fock cutoff (int)
    - sq_cov: covariance matrix used for Williamson decomposition (2D array)
    - max_memory_in_gb: maximum memory (in GB) for hafnian calls (float)
    - err_tol: eigenvalue cutoff threshold (float)

    Saves:
    - For each compute_site i in [0..M-1], saves Gamma_i.npy and Lambda_i.npy (if i < M-1)
    """
    print('mode: ', compute_site)

    real_start = time.time()

    #max_memory_in_gb = 1
    #max_dim = 10 ** 5; 
    #err_tol = 10 ** (-10)
    tot_a_elem_time = 0
    tot_haf_time = 0
    tot_sigma_time = 0

    _, S_r = williamson(sq_cov)

    Gamma = np.zeros([chi, chi, d], dtype=complex_type)
    Lambda = np.zeros([chi], dtype='float32')



    if compute_site == 0:

        res = np.load(path + f'res_{compute_site}.npy')
        num = np.load(path + f'num_{compute_site}.npy')
        S_l = np.load(path + f'S_{compute_site}.npy')
        num = num[res > err_tol]
        res = res[res > err_tol]
        U2, sq, U1 = get_U2_sq_U1(S_l, S_r)
        Sigma = get_Sigma(U2, sq, U1)
        left_target = get_target(num)
        left_sum = np.sum(num, axis=1)
        left_denominator = np.sqrt(np.prod(np.array(factorial(num)), axis=1))
        Z = np.sqrt(np.prod(np.cosh(sq)))
        Lambda[:len(res)] = np.array(np.sqrt(res))
        for j in np.arange(d):
            print('j: ', j)
            for size in np.arange(np.max(left_sum) + 1):
                left_idx = np.where(left_sum == size)[0]
                if (Lambda[left_idx] <= err_tol).all():
                    continue
                n_batch = left_idx.shape[0]
                '''one is already added to the left charge in function get_target'''
                target = np.append(np.zeros([n_batch, j], dtype='int32'), left_target[:, :size][left_idx], axis=1)
                denominator = np.sqrt(factorial(j)) * left_denominator[left_idx]
                haf, haf_time, sigma_time = A_elem(Sigma, target, denominator, max_memory_in_gb)
                tot_haf_time += haf_time
                Gamma[0, left_idx, j] = haf / Z / Lambda[left_idx]

    elif compute_site == M - 1:

        num_pre = np.load(path + f'num_{compute_site - 1}.npy')
        num_pre = num_pre.reshape(num_pre.shape[0], -1)
        S_r = np.load(path + f'S_{compute_site - 1}.npy')
        right_target = get_target(num_pre)
        right_sum = np.array(np.sum(num_pre, axis=1))
        right_denominator = np.sqrt(np.prod(np.array(factorial(num_pre)), axis=1))

        S_l = np.zeros((0, 0))
        U2, sq, U1 = get_U2_sq_U1(S_l, S_r)
        Z = np.sqrt(np.prod(np.cosh(sq)))
        Sigma = get_Sigma(U2, sq, U1)

        for j in np.arange(d):
            print('j: ', j)
            for size in np.arange(int(np.nanmax(right_sum)) + 1):
                right_idx = np.where(right_sum == size)[0]
                n_batch = right_idx.shape[0]
                if size == 0 and j == 0:
                    Gamma[right_idx, 0, j] = np.ones(n_batch) / Z
                    continue

                target = np.copy(right_target[:, :size][right_idx])
                if size == 0:
                    target = np.zeros([n_batch, 0], dtype='int32')
                target = np.append(np.zeros([n_batch, j], dtype=int), target, axis=1)
                denominator = np.sqrt(factorial(j)) * right_denominator[right_idx]
                haf, haf_time, sigma_time = A_elem(Sigma, target, denominator, max_memory_in_gb)
                Gamma[right_idx, 0, j] = haf / Z

    else:
                
        num_pre = np.load(path + f'num_{compute_site - 1}.npy')
        res_pre = np.load(path + f'res_{compute_site - 1}.npy')
        S_r = np.load(path + f'S_{compute_site - 1}.npy')
        right_target = np.array(push_to_end(get_target(num_pre)))
        right_sum = np.array(np.sum(num_pre, axis=1))
        right_denominator = np.sqrt(np.prod(np.array(factorial(num_pre)), axis=1))

        num = np.load(path + f'num_{compute_site}.npy')
        res = np.load(path + f'res_{compute_site}.npy')
        S_l = np.load(path + f'S_{compute_site}.npy')
        num = num[res > err_tol]
        num = num.reshape(num.shape[0], -1)
        left_target = get_target(num)
        left_n_select = left_target.shape[1]
        left_sum = np.array(np.sum(num, axis=1))
        full_sum = np.repeat(left_sum.reshape(-1, 1), right_sum.shape[0], axis=1) + np.repeat(right_sum.reshape(1, -1), left_sum.shape[0], axis=0)
        left_denominator = np.sqrt(np.prod(np.array(factorial(num)), axis=1))
        res = res[res > err_tol]
        U2, sq, U1 = get_U2_sq_U1(S_l, S_r) # S_l: left in equation, S_r : right in equation
        Sigma = get_Sigma(U2, sq, U1)
        Z = np.sqrt(np.prod(np.cosh(sq)))
        Lambda[:len(res)] = np.array(np.sqrt(res))

        for j in np.arange(d):
            print('j: ', j)
            gpu_Gamma = np.zeros([chi, chi], dtype='complex64')
            for size in np.arange(int(np.nanmax(full_sum)) + 1):
                left_idx, right_idx = np.where(full_sum == size)
                n_batch = left_idx.shape[0]
                if (Lambda[left_idx] <= err_tol).all():
                    continue
                if size == 0 and j == 0:
                    gpu_Gamma[right_idx, left_idx] = np.ones(n_batch) / Z / Lambda[left_idx]
                    continue
                if size == 0:
                    n_batch_max = 99999999999
                else:
                    n_batch_max = int(max_memory_in_gb * (10 ** 9) // (size * 8))
                for begin_batch in range(0, n_batch, n_batch_max):
                    end_batch = min(n_batch, begin_batch + n_batch_max)
                    target = np.zeros([end_batch - begin_batch, size], dtype='int32')
                    target[:, :left_n_select] = np.copy(left_target[:, :size][left_idx[begin_batch : end_batch]])
                    right_target_chosen = np.copy(right_target[:, -size:][right_idx[begin_batch : end_batch]])
                    if size == 0:
                        right_target_chosen = np.zeros([end_batch - begin_batch, 0], dtype='int32')
                    right_n_select = right_target_chosen.shape[1]
                    non_zero_locations = np.where(right_target_chosen != 0)
                    right_target_chosen[non_zero_locations] += num.shape[1]
                    target[:, -right_n_select:] += right_target_chosen
                    target = np.append(np.zeros([end_batch - begin_batch, j], dtype=int), target, axis=1)
                    denominator = np.sqrt(factorial(j)) * left_denominator[left_idx[begin_batch : end_batch]] * right_denominator[right_idx[begin_batch : end_batch]]
                    start = time.time()
                    haf, haf_time, sigma_time = A_elem(Sigma, target, denominator, max_memory_in_gb)
                    tot_a_elem_time += time.time() - start
                    tot_haf_time += haf_time
                    tot_sigma_time += sigma_time
                    gpu_Gamma[right_idx[begin_batch : end_batch], left_idx[begin_batch : end_batch]] = haf / Z / Lambda[left_idx[begin_batch : end_batch]]
            Gamma[:, :, j] = gpu_Gamma
    print('Total {}, a_elem {}, haf {}, sigma {}.'.format(time.time() - real_start, tot_a_elem_time, tot_haf_time, tot_sigma_time))

    np.save(path + f"Gamma_{compute_site}.npy", Gamma)
    if compute_site < M - 1:
        np.save(path + f"Lambda_{compute_site}.npy", Lambda)



def First_decomposition_HPC_adapt(compute_site,M,sq_cov,chi,d,path,max_dim):
    cov = np.load(path + f'cov_{compute_site}.npy')
    sq_cov = cov

    if compute_site < 50:
        res, num, S_l = get_cumsum_kron(sq_cov, compute_site + 1,
                                        max_dim=max_dim, chi=chi, cutoff=d)
        print(compute_site, np.sum(res))
        np.save(path + f'res_{compute_site}.npy', res)
        np.save(path + f'num_{compute_site}.npy', num)
        np.save(path + f'S_{compute_site}.npy', S_l)

    elif compute_site >= M - 50:
        res, num, S_l = get_cumsum_kron(sq_cov,
                                        compute_site + 1 - (M - 50) + 51,
                                        max_dim=max_dim, chi=chi, cutoff=d)
        print(compute_site, np.sum(res))
        np.save(path + f'res_{compute_site}.npy', res)
        np.save(path + f'num_{compute_site}.npy', num)
        np.save(path + f'S_{compute_site}.npy', S_l)
        print(S_l.shape)

    else:
        res, num, S_l = get_cumsum_kron(sq_cov, 51,
                                        max_dim=max_dim, chi=chi, cutoff=d)
        print(compute_site, np.sum(res))
        np.save(path + f'res_{compute_site}.npy', res)
        np.save(path + f'num_{compute_site}.npy', num)
        np.save(path + f'S_{compute_site}.npy', S_l)

        res, num, S_l = get_cumsum_kron(sq_cov, 50,
                                        max_dim=max_dim, chi=chi, cutoff=d)
        print(compute_site, np.sum(res))
        np.save(path + f'resx_{compute_site}.npy', res)
        np.save(path + f'numx_{compute_site}.npy', num)
        np.save(path + f'Sx_{compute_site}.npy', S_l)





def build_MPS_HPC_adapt(compute_site,M,sq_cov,chi,d,path, max_memory_in_gb=1, err_tol=1e-10,max_dim = 10 ** 5, complex_type = 'complex64'):
    print('mode: ', compute_site)

    real_start = time.time()

    #max_memory_in_gb = 0.5
    #max_dim = 10 ** 5; err_tol = 10 ** (-10)
    tot_a_elem_time = 0
    tot_haf_time = 0
    tot_sigma_time = 0

    cov = np.load(path + f'cov_{compute_site}.npy')
    sq_cov=cov
    _, S_r = williamson(sq_cov)

    Gamma = np.zeros([chi, chi, d], dtype='complex64')
    Lambda = np.zeros([chi], dtype='float32')



    if compute_site == 0:

        res = np.load(path + f'res_{compute_site}.npy')
        num = np.load(path + f'num_{compute_site}.npy')
        S_l = np.load(path + f'S_{compute_site}.npy')
        num = num[res > err_tol]
        res = res[res > err_tol]
        U2, sq, U1 = get_U2_sq_U1(S_l, S_r)
        Sigma = get_Sigma(U2, sq, U1)
        left_target = get_target(num)
        left_sum = np.sum(num, axis=1)
        left_denominator = np.sqrt(np.prod(np.array(factorial(num)), axis=1))
        Z = np.sqrt(np.prod(np.cosh(sq)))
        Lambda[:len(res)] = np.array(np.sqrt(res))
        for j in np.arange(d):
            print('j: ', j)
            for size in np.arange(np.max(left_sum) + 1):
                left_idx = np.where(left_sum == size)[0]
                if (Lambda[left_idx] <= err_tol).all():
                    continue
                n_batch = left_idx.shape[0]
                '''one is already added to the left charge in function get_target'''
                target = np.append(np.zeros([n_batch, j], dtype='int32'), left_target[:, :size][left_idx], axis=1)
                denominator = np.sqrt(factorial(j)) * left_denominator[left_idx]
                haf, haf_time, sigma_time = A_elem(Sigma, target, denominator, max_memory_in_gb)
                tot_haf_time += haf_time
                Gamma[0, left_idx, j] = haf / Z / Lambda[left_idx]

    elif compute_site == M - 1:

        num_pre = np.load(path + f'num_{compute_site - 1}.npy')
        num_pre = num_pre.reshape(num_pre.shape[0], -1)
        S_r = np.load(path + f'S_{compute_site - 1}.npy')
        right_target = get_target(num_pre)
        right_sum = np.array(np.sum(num_pre, axis=1))
        right_denominator = np.sqrt(np.prod(np.array(factorial(num_pre)), axis=1))

        S_l = np.zeros((0, 0))
        U2, sq, U1 = get_U2_sq_U1(S_l, S_r)
        Z = np.sqrt(np.prod(np.cosh(sq)))
        Sigma = get_Sigma(U2, sq, U1)
        for j in np.arange(d):
            print('j: ', j)
            for size in np.arange(int(np.nanmax(right_sum)) + 1):
                right_idx = np.where(right_sum == size)[0]
                n_batch = right_idx.shape[0]
                if size == 0 and j == 0:
                    Gamma[right_idx, 0, j] = np.ones(n_batch) / Z
                    continue

                target = np.copy(right_target[:, :size][right_idx])
                if size == 0:
                    target = np.zeros([n_batch, 0], dtype='int32')
                target = np.append(np.zeros([n_batch, j], dtype=int), target, axis=1)
                denominator = np.sqrt(factorial(j)) * right_denominator[right_idx]
                haf, haf_time, sigma_time = A_elem(Sigma, target, denominator, max_memory_in_gb)
                Gamma[right_idx, 0, j] = haf / Z


        
    else:
        if compute_site<50:
            num_pre = np.load(path + f'num_{compute_site - 1}.npy')
            res_pre = np.load(path + f'res_{compute_site - 1}.npy')
            S_r = np.load(path + f'S_{compute_site - 1}.npy')

        elif compute_site >= M - 50:
            num_pre = np.load(path + f'num_{compute_site - 1}.npy')
            res_pre = np.load(path + f'res_{compute_site - 1}.npy')
            S_r = np.load(path + f'S_{compute_site - 1}.npy')

        else:
            num_pre = np.load(path + f'numx_{compute_site}.npy')
            res_pre = np.load(path + f'resx_{compute_site}.npy')
            S_r = np.load(path + f'Sx_{compute_site}.npy')

        # if compute_site==M - 50:
        #     Gamma= np.load(path + f"Gamma_{M-51}.npy")
        #     np.save(path + f"Gamma_{compute_site}.npy", Gamma)
        #     continue
                
        
        right_target = np.array(push_to_end(get_target(num_pre)))
        right_sum = np.array(np.sum(num_pre, axis=1))
        right_denominator = np.sqrt(np.prod(np.array(factorial(num_pre)), axis=1))

        num = np.load(path + f'num_{compute_site}.npy')
        res = np.load(path + f'res_{compute_site}.npy')
        S_l = np.load(path + f'S_{compute_site}.npy')
        print(S_l.shape)
        print(S_r.shape)
        num = num[res > err_tol]
        num = num.reshape(num.shape[0], -1)
        left_target = get_target(num)
        left_n_select = left_target.shape[1]
        left_sum = np.array(np.sum(num, axis=1))
        full_sum = np.repeat(left_sum.reshape(-1, 1), right_sum.shape[0], axis=1) + np.repeat(right_sum.reshape(1, -1), left_sum.shape[0], axis=0)
        left_denominator = np.sqrt(np.prod(np.array(factorial(num)), axis=1))
        res = res[res > err_tol]
        U2, sq, U1 = get_U2_sq_U1(S_l, S_r) # S_l: left in equation, S_r : right in equation
        Sigma = get_Sigma(U2, sq, U1)
        Z = np.sqrt(np.prod(np.cosh(sq)))
        Lambda[:len(res)] = np.array(np.sqrt(res))

        for j in np.arange(d):
            print('j: ', j)
            gpu_Gamma = np.zeros([chi, chi], dtype='complex64')
            for size in np.arange(int(np.nanmax(full_sum)) + 1):
                left_idx, right_idx = np.where(full_sum == size)
                n_batch = left_idx.shape[0]
                if (Lambda[left_idx] <= err_tol).all():
                    continue
                if size == 0 and j == 0:
                    gpu_Gamma[right_idx, left_idx] = np.ones(n_batch) / Z / Lambda[left_idx]
                    continue
                if size == 0:
                    n_batch_max = 99999999999
                else:
                    n_batch_max = int(max_memory_in_gb * (10 ** 9) // (size * 8))
                for begin_batch in range(0, n_batch, n_batch_max):
                    end_batch = min(n_batch, begin_batch + n_batch_max)
                    target = np.zeros([end_batch - begin_batch, size], dtype='int32')
                    target[:, :left_n_select] = np.copy(left_target[:, :size][left_idx[begin_batch : end_batch]])
                    right_target_chosen = np.copy(right_target[:, -size:][right_idx[begin_batch : end_batch]])
                    if size == 0:
                        right_target_chosen = np.zeros([end_batch - begin_batch, 0], dtype='int32')
                    right_n_select = right_target_chosen.shape[1]
                    non_zero_locations = np.where(right_target_chosen != 0)
                    right_target_chosen[non_zero_locations] += num.shape[1]
                    target[:, -right_n_select:] += right_target_chosen
                    target = np.append(np.zeros([end_batch - begin_batch, j], dtype=int), target, axis=1)
                    denominator = np.sqrt(factorial(j)) * left_denominator[left_idx[begin_batch : end_batch]] * right_denominator[right_idx[begin_batch : end_batch]]
                    start = time.time()
                    haf, haf_time, sigma_time = A_elem(Sigma, target, denominator, max_memory_in_gb)
                    tot_a_elem_time += time.time() - start
                    tot_haf_time += haf_time
                    tot_sigma_time += sigma_time
                    gpu_Gamma[right_idx[begin_batch : end_batch], left_idx[begin_batch : end_batch]] = haf / Z / Lambda[left_idx[begin_batch : end_batch]]
            Gamma[:, :, j] = gpu_Gamma
    print('Total {}, a_elem {}, haf {}, sigma {}.'.format(time.time() - real_start, tot_a_elem_time, tot_haf_time, tot_sigma_time))

    np.save(path + f"Gamma_{compute_site}.npy", Gamma)
    if compute_site < M - 1:
        np.save(path + f"Lambda_{compute_site}.npy", Lambda)



def make_fock_to_binomial(d):

    # initialize as identity
    T = np.eye(d, dtype=np.complex64)

    # define the new basis transformation
    if d > 4:
        T[0, 0] = 1 / sqrt(2)
        T[0, 4] = 1 / sqrt(2)
        T[4, 0] = 1 / sqrt(2)
        T[4, 4] = -1 / sqrt(2)

    return T

def convert_selected_gamma_to_binomial(path, d, Mx):

    T = make_fock_to_binomial(d)

    for i in Mx:
        D = np.load(path + f"Gamma_{i}.npy")
        #print(D.shape[2])
        Gamma_x = convert_gamma_fock_to_x(D, T)
        np.save(path + f"Gamma_{i}.npy", Gamma_x)
        print(f"Converted Gamma_{i}.npy to p basis with shape {Gamma_x.shape}")

    return


def simulate_ml_tomography_binomial(path, path_copy, d, chi, M, N, n, Measure,post_P,q_min=-5, q_max=5, dq=0.1, N_angles=12, steps=50):
    angles = np.linspace(0, pi, N_angles, endpoint=False)
    x_grid = np.arange(q_min, q_max + dq, dq)
    
    # collect samples per angle
    samples = []
    for theta in angles:
        # reset and convert Gamma for this theta
        for mode_idx in range(M):
            gamma_orig = np.load(path + f"Gamma_{mode_idx}.npy")
            np.save(path_copy + f"Gamma_{mode_idx}.npy", gamma_orig)
        convert_selected_gamma_to_qtheta_r(path_copy, d, Measure+[(M-1,{'theta':str(theta)})], q_min, q_max, dq)
        convert_selected_gamma_to_binomial(path_copy, d, [2])
        samp = sampling_TN_post_selection(chi, path_copy, M, N, n, post_P, iterations=1)
    
        position = int(samp[0].shape[0]) - 1
        # Filter positions
        col_real = samp[:, position]
        samples.append(col_real)  # only mode 2

    
    rho_ml= iterative_ml_reconstruction(samples, angles, x_grid, d, steps)
    W=wigner_sf(rho_ml, x_grid)

    return W,x_grid



from scipy.ndimage import rotate

def plot_Wigner_rotated(W, x_grid, angle=45):

    W_real = np.real(W)

    W_rot = rotate(W_real, angle=angle, reshape=False, order=3)

    # --- Compare ---
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))

    im0 = axs[0].imshow(W_real, extent=[x_grid[0], x_grid[-1], x_grid[0], x_grid[-1]],
                        origin='lower', cmap='RdBu_r', aspect='equal')
    axs[0].set_title("Original Wigner W(x, y)")
    axs[0].set_xlabel("x")
    axs[0].set_ylabel("y")
    plt.colorbar(im0, ax=axs[0], fraction=0.046, pad=0.04)

    im1 = axs[1].imshow(W_rot, extent=[x_grid[0], x_grid[-1], x_grid[0], x_grid[-1]],
                        origin='lower', cmap='RdBu_r', aspect='equal')
    axs[1].set_title(f"Rotated Wigner (Left {angle}°)")
    axs[1].set_xlabel("x'")
    axs[1].set_ylabel("y'")
    plt.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()

    return W_rot

def gkp_pauli_samples(W, x, y,angle=45):

    dx = np.abs(x[1] - x[0])
    dy = np.abs(y[1] - y[0])
    
    #
    Z_samples = np.sum(W, axis=0) * dy
    # 
    X_samples = np.sum(W, axis=1) * dx
    W_rot = W_rot = rotate(W.real, angle=angle, reshape=False, order=3)

    Y_samples= np.sum(W_rot, axis=0) * dx
    
    return Z_samples, X_samples, Y_samples

def plot_gkp_pauli_measurements(X_samples, Z_samples, Y_samples, x_grid, length=8, scale=np.sqrt(2*np.pi), hbar=2.0):
    """
    Plot GKP Pauli measurement results (X, Y, Z).
    Each subplot has a 1:1 aspect ratio, but the figure height is increased 
    to avoid vertical compression.
    """
    # Make the figure taller (9x12 or similar)
    fig, axs = plt.subplots(3, 1, figsize=(9, 6), sharex=True)

    # === Helper: define lattice region boundaries ===
    def make_edges(scale_used):
        all_ns = np.arange(-20, 21)
        x_bounds = scale_used * (all_ns + 0.5)
        x_bounds = np.sort(x_bounds[(x_bounds >= -length) & (x_bounds <= length)])
        x_edges = np.concatenate(([-length], x_bounds, [length]))
        return x_edges

    # === Helper: draw alternating background cells ===
    def plot_gkp_background(ax, x_edges):
        """Draw alternating light blue / white background."""
        for i in range(len(x_edges) - 1):
            left, right = x_edges[i], x_edges[i + 1]
            facecolor = "white" if i % 2 == 0 else "lightblue"
            ax.axvspan(left, right, ymin=0, ymax=1, facecolor=facecolor, alpha=0.4)

    # === Helper: compute Pauli output value ===
    def compute_pauli_output(samples, scale_used):
        signs = 2 * (((x_grid / scale_used - 0.5) // 1) % 2) - 1
        weights = samples * signs
        pauli_output = np.sum(weights) / np.sum(np.abs(samples))
        return pauli_output

    # --- Z measurement ---
    x_edges_Z = make_edges(scale)
    ax = axs[0]
    plot_gkp_background(ax, x_edges_Z)
    ax.plot(x_grid, Z_samples, color="royalblue", lw=2)
    ax.set_ylabel(r"$P(z)$")
    ax.set_title("GKP Pauli Z measurement")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_aspect("auto")  # let it expand vertically

    Z_output = compute_pauli_output(Z_samples, scale)
    ax.text(0.05 * length, 0.9 * np.max(Z_samples),
            f"Pauli Output = {Z_output:.4f}",
            fontsize=11, color="navy",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))

    # --- X measurement ---
    x_edges_X = make_edges(scale)
    ax = axs[1]
    plot_gkp_background(ax, x_edges_X)
    ax.plot(x_grid, X_samples, color="seagreen", lw=2)
    ax.set_ylabel(r"$P(x)$")
    ax.set_title("GKP Pauli X measurement")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_aspect("auto")

    X_output = compute_pauli_output(X_samples, scale)
    ax.text(0.05 * length, 0.9 * np.max(X_samples),
            f"Pauli Output = {X_output:.4f}",
            fontsize=11, color="darkgreen",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))

    # --- Y measurement ---
    scale_Y = scale / np.sqrt(2)
    x_edges_Y = make_edges(scale_Y)
    ax = axs[2]
    plot_gkp_background(ax, x_edges_Y)
    ax.plot(x_grid, Y_samples, color="darkorange", lw=2)
    ax.set_ylabel(r"$P(y)$")
    ax.set_title("GKP Pauli Y measurement")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_aspect("auto")

    Y_output = compute_pauli_output(Y_samples, scale_Y)
    ax.text(0.05 * length, 0.9 * np.max(Y_samples),
            f"Pauli Output = {Y_output:.4f}",
            fontsize=11, color="darkorange",
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))

    # === X-axis ticks ===
    unit = np.sqrt(hbar * np.pi)
    n_ticks = int(np.floor(length / unit))
    x_ticks = np.arange(-n_ticks, n_ticks + 1) * unit
    x_labels = [f"{n:d}" for n in range(-n_ticks, n_ticks + 1)]

    axs[-1].set_xticks(x_ticks)
    axs[-1].set_xticklabels(x_labels)
    axs[-1].set_xlabel(r"$x(\sqrt{\hbar\pi})^{-1}$")

    plt.tight_layout()
    plt.show()

    # === Print numeric results ===
    print(f"Z measurement Pauli Output = {Z_output:.6f}")
    print(f"X measurement Pauli Output = {X_output:.6f}")
    print(f"Y measurement Pauli Output = {Y_output:.6f}")

    return Z_output, X_output, Y_output


def plot_bloch_vector(X_output, Y_output, Z_output):
    """
    Plot a clean Bloch sphere with:
      - Equator (solid black circle)
      - Two closed meridians (xz, yz planes)
      - Three coordinate axes (x, y, z)
      - Bloch vector (X, Y, Z)
    """

    # === Create 3D figure ===
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='3d')

    # === Bloch sphere surface ===
    u, v = np.mgrid[0:2*np.pi:100j, 0:np.pi:50j]
    x = np.cos(u) * np.sin(v)
    y = np.sin(u) * np.sin(v)
    z = np.cos(v)
    ax.plot_surface(x, y, z, color="lightblue", alpha=0.25, linewidth=0)

    # === Equator (z = 0 plane) ===
    theta = np.linspace(0, 2*np.pi, 300)
    ax.plot(np.cos(theta), np.sin(theta), np.zeros_like(theta), 'k-', lw=1.2)

    # === Closed meridians ===
    # phi = np.linspace(0, 2*np.pi, 300)
    # # Meridian in xz-plane (y = 0)
    # ax.plot(np.sin(phi), np.zeros_like(phi), np.cos(phi), 'k--', lw=1.0)
    # # Meridian in yz-plane (x = 0)
    # ax.plot(np.zeros_like(phi), np.sin(phi), np.cos(phi), 'k--', lw=1.0)

    # === Coordinate axes ===
    axis_lim = 1.2
    ax.plot([-axis_lim, axis_lim], [0, 0], [0, 0], 'r--', lw=1)
    ax.plot([0, 0], [-axis_lim, axis_lim], [0, 0], 'g--', lw=1)
    ax.plot([0, 0], [0, 0], [-axis_lim, axis_lim], 'b--', lw=1)

    # === Bloch vector ===
    ax.quiver(0, 0, 0, X_output, Y_output, Z_output,
              color='darkorange', linewidth=4, arrow_length_ratio=0.1)

    # === Axis labels ===
    ax.text(1.25, 0, 0, r'$\sigma_x$', color='r', fontsize=12)
    ax.text(0, 1.25, 0, r'$\sigma_y$', color='g', fontsize=12)
    ax.text(0, 0, 1.25, r'$\sigma_z$', color='b', fontsize=12)
    ax.text(0, 0, -1.35,
            f"({X_output:.2f}, {Y_output:.2f}, {Z_output:.2f})",
            color='black', fontsize=11, ha='center', va='top')

    # === Visual setup ===
    ax.set_xlim([-axis_lim, axis_lim])
    ax.set_ylim([-axis_lim, axis_lim])
    ax.set_zlim([-axis_lim, axis_lim])
    ax.set_box_aspect([1, 1, 1])  # Equal aspect ratio

    # Hide background, grid, and ticks
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_axis_off()

    # === Title ===
    ax.set_title("Bloch Sphere Representation", pad=18)

    plt.tight_layout()
    plt.show()


def compute_masks_and_probabilities(samples, N=[2,5],Zone=np.sqrt(2*np.pi)/2/0.16):
    """
    samples: shape (10000, 6)
    N: list of columns to apply mask, e.g., [2,5]
    Zone: zone width, default=5
    """

    # === Step 1: Define masks for ONE column ===
    def build_masks_for_column(col,Zone=Zone):
        x = samples[:, col]

        # 四种区域（根据你的定义扩展）
        # Zone ranges centered at 50

        mask0 = (
            ((x >= 50 - Zone) & (x <= 50 + Zone)) |
            ((x > 50 - Zone*5) & (x < 50 - Zone*3)) |
            ((x > 50 + Zone*3) & (x < 50 + Zone*5))
        )

        mask1 = (
            ((x > 50 - Zone*3) & (x < 50 - Zone)) |
            ((x > 50 + Zone) & (x < 50 + Zone*3))
        )

        return [mask0, mask1]

    # === Step 2: Build masks for each column N1, N2 ===
    masks_N1 = build_masks_for_column(N[0],Zone)
    masks_N2 = build_masks_for_column(N[1],Zone)

    # === Step 3: Combine masks by Cartesian product ===
    results = {}
    total = samples.shape[0]

    for i, m1 in enumerate(masks_N1):
        for j, m2 in enumerate(masks_N2):
            joint_mask = m1 & m2
            prob = np.sum(joint_mask) / total
            results[(i, j)] = prob

    return results

def build_masks_for_column(samples,col,Zone):
    x = samples[:, col]

    mask0 = (
        ((x >= 50 - Zone) & (x <= 50 + Zone)) |
        ((x > 50 - Zone*5) & (x < 50 - Zone*3)) |
        ((x > 50 + Zone*3) & (x < 50 + Zone*5))
    )

    mask1 = (
        ((x > 50 - Zone*3) & (x < 50 - Zone)) |
        ((x > 50 + Zone) & (x < 50 + Zone*3))
    )

    return [mask0, mask1]


############################################two qubit tomography###########################################
import numpy as np
from scipy.optimize import minimize

# =======================
# 1. read Pauli.npy 
# =======================

def load_pauli_results(path):
    """
    Load Pauli.npy and expand into a (36, 4) array:
    columns: [theta1, theta2, outcome_index (0..3), probability]
    """
    data = np.load(path, allow_pickle=True)
    rows = []
    # fixed order of outcome keys
    mask_order = [(0,0), (0,1), (1,0), (1,1)]

    for item in data:
        theta1 = float(item["theta1"])
        theta2 = float(item["theta2"])
        results = item["results"]

        for idx, key in enumerate(mask_order):
            p = float(results[key])
            rows.append([theta1, theta2, idx, p])

    return np.array(rows)   # (36,4)


# =======================
# 2. single qubit & theta -> projector mapping
# =======================

# single-qubit computational basis


def single_qubit_eigenstate(theta, outcome, atol=1e-6):
    """
    Map (theta, outcome) to a one-qubit state vector |ψ> (2x1).
    outcome = 0 -> +1 eigenstate,  outcome = 1 -> -1 eigenstate
    theta = 0      -> Z basis: H/V
    theta = π/2    -> X basis: D/C
    theta = -π/4   -> Y basis: R/L
    
    """

    H = np.array([[1.0], [0.0]], dtype=complex)  # |0>
    V = np.array([[0.0], [1.0]], dtype=complex)  # |1>

    # X-basis
    D = (H + V) / np.sqrt(2)    # |+> = (|0> + |1>)/√2
    C = (H - V) / np.sqrt(2)    # |-> = (|0> - |1>)/√2

    # Y-basis
    R = (H + 1j*V) / np.sqrt(2)   # (|0> + i|1>)/√2
    L = (H - 1j*V) / np.sqrt(2)   # (|0> - i|1>)/√2

    
    if abs(theta - 0.0) < atol:
        # Z basis
        return H if outcome == 0 else V
    elif abs(theta - np.pi/2) < atol:
        # X basis
        return D if outcome == 0 else C
    elif abs(theta + np.pi/4) < atol:
        # Y basis
        return R if outcome == 0 else L
    else:
        raise ValueError(f"Unknown theta value: {theta}")


def decode_outcomes(out_idx):
    """
    Map outcome_index 0..3 -> (out1, out2):
        0 -> (0,0) = (+1, +1)
        1 -> (0,1) = (+1, -1)
        2 -> (1,0) = (-1, +1)
        3 -> (1,1) = (-1, -1)
    """
    if out_idx == 0:
        return 0, 0
    elif out_idx == 1:
        return 0, 1
    elif out_idx == 2:
        return 1, 0
    elif out_idx == 3:
        return 1, 1
    else:
        raise ValueError("out_idx must be 0..3")


# =======================
# 3. 
# =======================

def build_projectors_and_freqs(matrix36):
    """
    matrix36: shape (36, 4) with columns
      [theta1, theta2, outcome_index, probability]

    Returns:
      projectors: list of 4x4 complex arrays Π_k = |ψ_k><ψ_k|
      freqs:      np.array of length 36 containing measured probabilities f_k
    """
    projectors = []
    freqs = []

    for row in matrix36:
        theta1, theta2, out_idx, prob = row
        out_idx = int(out_idx)
        prob = float(prob)

        o1, o2 = decode_outcomes(out_idx)

        # single-qubit eigenstates for each qubit
        psi1 = single_qubit_eigenstate(theta1, o1)   # 2x1
        psi2 = single_qubit_eigenstate(theta2, o2)   # 2x1

        # two-qubit pure state |ψ_k> = |ψ1> ⊗ |ψ2>
        psi = np.kron(psi1, psi2)  # 4x1

        # projector Π_k
        P = psi @ psi.conj().T  # 4x4
        projectors.append(P)
        freqs.append(prob)

    return projectors, np.array(freqs, dtype=float)


# =======================
# 4. Cholesky parameter：t -> rho
# =======================

def t_to_rho(t):
    """
    Map a 16-real-parameter vector t to a 4x4 density matrix
    via Cholesky-like parameterization:
      T is lower-triangular complex, rho = T T^\dagger / Tr(T T^\dagger).
    t: array of length 16: [t1..t16]
    Structure:
      T = [[t1,                      0,            0,          0],
           [t5 + i t6,               t2,           0,          0],
           [t11 + i t12, t7 + i t8,  t3,           0],
           [t15 + i t16, t13 + i t14, t9 + i t10, t4]]
    """
    t = np.array(t, dtype=float)
    t1, t2, t3, t4 = t[0], t[1], t[2], t[3]
    t5, t6, t7, t8  = t[4], t[5], t[6], t[7]
    t9, t10, t11, t12 = t[8], t[9], t[10], t[11]
    t13, t14, t15, t16 = t[12], t[13], t[14], t[15]

    T = np.array([
        [t1,                         0.0,                 0.0,               0.0],
        [t5 + 1j*t6,                 t2,                  0.0,               0.0],
        [t11 + 1j*t12,  t7 + 1j*t8,  t3,                  0.0],
        [t15 + 1j*t16, t13 + 1j*t14, t9 + 1j*t10,        t4]
    ], dtype=complex)

    rho_unnorm = T @ T.conj().T
    tr = np.trace(rho_unnorm)
    if tr == 0:
        # Avoid division by zero; return maximally mixed
        return np.eye(4, dtype=complex) / 4.0
    rho = rho_unnorm / tr
    return rho


# =======================
# 5.  cost function:  -Σ f_k log Tr(ρ Π_k)
# =======================

def neg_log_likelihood(t, projectors, freqs, eps=1e-12):
    """
    Negative log-likelihood cost function for tomography.
    freqs: measured probabilities f_k (sum over all k = 9, 因为每组 sum=1，总共 9 组；
           这里整体缩放只差常数，因此不影响 MLE 的极值位置)
    """
    rho = t_to_rho(t)
    # predicted probabilities p_k = Tr(rho Π_k)
    pk = np.array([np.real(np.trace(rho @ P)) for P in projectors])

    # clamp to avoid log(0)
    pk = np.clip(pk, eps, 1.0)

    # negative log-likelihood (weights = freqs)
    return -np.sum(freqs * np.log(pk))


# =======================
# 6. MLE tomography
# =======================

def two_qubit_mle_tomography(pauli_path):
    """
    Main function:
      1) load Pauli.npy,
      2) build 36 projectors and freqs,
      3) minimize NLL to get rho,
      4) print real/imag parts.
    """
    # 1) load 36 measurement results
    matrix36 = load_pauli_results(pauli_path)

    # 2) build projectors and probabilities
    projectors, freqs = build_projectors_and_freqs(matrix36)

    # Normalize freqs per measurement setting if needed:

    # 3) initial guess: T ~ identity => rho ~ maximally mixed
    t0 = np.zeros(16)
    t0[0] = t0[1] = t0[2] = t0[3] = 1.0  # diagonal of T

    # 4) minimize negative log-likelihood
    result = minimize(
        neg_log_likelihood,
        t0,
        args=(projectors, freqs),
        method='L-BFGS-B'
    )

    print("Optimization success:", result.success)
    print("Final NLL value:", result.fun)

    rho_mle = t_to_rho(result.x)

    # Optional: project to nearest physical (just in case of numerical issues)
    vals, vecs = np.linalg.eigh(rho_mle)
    vals_clipped = np.clip(vals, 0, None)
    if vals_clipped.sum() == 0:
        vals_clipped[0] = 1.0
    rho_phys = vecs @ np.diag(vals_clipped) @ vecs.conj().T
    rho_phys /= np.trace(rho_phys)

    print("\nReconstructed ρ (physical):")
    print(rho_phys)
    print("\nReal part of ρ:")
    print(np.real(rho_phys))
    print("\nImag part of ρ:")
    print(np.imag(rho_phys))

    return rho_phys

from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def rounded_cube(x, y, z, dx, dy, dz, radius=0.15):
    """
    Creates vertices for a rounded-edge cube patch.
    """
    # Adjust coordinates for rounded look
    x0, x1 = x, x + dx
    y0, y1 = y, y + dy
    z0, z1 = z, z + dz

    verts = [
        # bottom
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        # top
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        # front
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        # back
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        # left
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        # right
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]
    return verts


def plot_density_matrix_3d_smooth(rho, zlim=0.55, cmap="viridis", title_prefix=""):
    rho_real = np.real(rho)
    rho_imag = np.imag(rho)

    labels = ["HH", "HV", "VH", "VV"]

    def draw_plot(matrix, title):
        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111, projection='3d')

        X, Y = np.meshgrid(np.arange(4), np.arange(4))
        xpos = X.flatten()
        ypos = Y.flatten()
        zpos = np.zeros_like(xpos)

        dx = dy = 0.8
        dz = matrix.flatten()

        norm = plt.Normalize(-zlim, zlim)
        colors = plt.cm.get_cmap(cmap)(norm(dz))

        for x, y, h, c in zip(xpos, ypos, dz, colors):
            verts = rounded_cube(x, y, 0, dx, dy, h)
            poly = Poly3DCollection(verts, facecolors=c, edgecolor='k', linewidth=0.3, alpha=0.95)
            ax.add_collection3d(poly)

        ax.set_xlim(0, 4)
        ax.set_ylim(0, 4)
        ax.set_zlim(-zlim, zlim)

        ax.set_xticks([0.5, 1.5, 2.5, 3.5])
        ax.set_xticklabels(labels, fontsize=12)
        ax.set_yticks([0.5, 1.5, 2.5, 3.5])
        ax.set_yticklabels(labels, fontsize=12)
        ax.set_zticks(np.linspace(-zlim, zlim, 7))

        ax.set_xlabel("Row", fontsize=14)
        ax.set_ylabel("Column", fontsize=14)
        ax.set_title(title, fontsize=16)

        # Beautiful viewpoint
        ax.view_init(elev=25, azim=-60)

        plt.tight_layout()
        plt.show()

    draw_plot(rho_real, title_prefix + " Real(ρ)")
    draw_plot(rho_imag, title_prefix + " Imag(ρ)")

from scipy.linalg import sqrtm
from numpy.linalg import eigvals




def concurrence(rho):
    """Calculate concurrence for a 2-qubit density matrix."""

    # Pauli matrices
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    # Spin flip matrix s = (σ_y ⊗ σ_y)
    sy_sy = np.kron(sy, sy)

    # ρ̃ = (σ_y ⊗ σ_y) ρ* (σ_y ⊗ σ_y)
    rho_tilde = sy_sy @ rho.conj() @ sy_sy

    # t = sqrt( sqrt(ρ) ρ̃ sqrt(ρ) )
    rhos = sqrtm(rho)
    t = sqrtm(rhos @ rho_tilde @ rhos)

    # Eigenvalues of t
    lambdas = np.sort(np.real(eigvals(t)))[::-1]  # descending

    # Wootters formula
    C = max(0, lambdas[0] - lambdas[1] - lambdas[2] - lambdas[3])
    return C


def von_neumann_entropy(rho):
    """Von Neumann entropy S = -Tr(ρ log2 ρ)."""
    vals = np.real(eigvals(rho))
    vals = vals[vals > 1e-12]
    return -np.sum(vals * np.log2(vals))


def fidelity(rho, rho_the):
    """Uhlmann fidelity."""
    sq = sqrtm(rho_the)
    return np.real(np.trace(sqrtm(sq @ rho @ sq)))


# -------------------------------
# Bell inequality (CHSH) violation
# -------------------------------
def bell_violation_CHSH(rho):
    """
    Compute maximal CHSH violation:
    S_max = 2 * sqrt(m1 + m2)
    where m1, m2 are top eigenvalues of T^T T.
    """
    # Correlation matrix T_ij = Tr[ρ (σ_i ⊗ σ_j)]
    # Pauli matrices
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    paulis = [sx, sy, sz]
    T = np.zeros((3, 3))

    for i in range(3):
        for j in range(3):
            T[i, j] = np.real(np.trace(rho @ np.kron(paulis[i], paulis[j])))

    # Eigenvalues of T^T T
    M = T.T @ T
    evals = np.sort(np.linalg.eigvals(M))[-2:]  # top 2

    S_max = 2 * np.sqrt(np.sum(evals))
    return S_max


############################################end two qubit tomography###########################################



def batch_disp_to_alpha(disp, samples_in_parallel, hbar=2):
    disp = np.asarray(disp)
    M = disp.shape[0] // 2

    # Repeat disp into shape (samples_in_parallel, 2*M)
    disp_batch = np.repeat(disp[np.newaxis, :], samples_in_parallel, axis=0)

    xs = disp_batch[:, :M]  # x
    ps = disp_batch[:, M:]  # p

    # alpha = (x + i p) / sqrt(2*hbar)
    alpha_batch = (xs + 1j * ps) / np.sqrt(2 * hbar)

    return alpha_batch


def convert_to_newspace(temp_tensor, i, Measure, T):

    measure_indices = [m[0] for m in Measure]

    if i not in measure_indices:
        # no change
        return temp_tensor
    
    temp_tensor_new = np.tensordot(temp_tensor, T.T, axes=([2], [0]))

    return temp_tensor_new


def _normalize_probability_vector(prob):
    prob = np.asarray(prob, dtype=np.float64)
    total = np.sum(prob)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Cannot sample from a zero or non-finite probability vector.")
    return prob / total


def _sample_probability_vector(prob, samples_in_parallel):
    prob = _normalize_probability_vector(prob)
    cumulative = np.cumsum(prob)
    cumulative[-1] = 1.0
    return np.searchsorted(cumulative, np.random.rand(samples_in_parallel), side="right")


def _infer_mps_fock_cutoff(path):
    return int(np.load(path + f"Gamma_{0}.npy").shape[2])


def _parse_single_theta_measurement(Measure):
    if len(Measure) == 0:
        return None, None
    if len(Measure) != 1:
        return None, None
    mode, params = Measure[0]
    theta_str = params.get("theta", "0")
    theta = eval(theta_str, {"pi": pi, "np": np})
    return int(mode), float(theta)


def _can_use_exact_postselection_sampler(M, Measure, Post_P, Loss, Displacement):
    if M != 3:
        return False
    if Loss is not False or Displacement is not False:
        return False
    post = np.asarray(Post_P, dtype=int)
    if post.size == 0:
        return False
    post = post.reshape(-1, 2)
    if post.shape[0] != 2:
        return False
    post_modes = set(int(x) for x in post[:, 0])
    if len(post_modes) != 2:
        return False
    measure_mode, _ = _parse_single_theta_measurement(Measure)
    target_modes = set(range(M)) - post_modes
    if len(target_modes) != 1:
        return False
    target_mode = next(iter(target_modes))
    return measure_mode is None or measure_mode == target_mode


def _postselection_dict(Post_P):
    post = np.asarray(Post_P, dtype=int)
    if post.size == 0:
        return {}
    post = post.reshape(-1, 2)
    return {int(mode): int(value) for mode, value in post}


def _measurement_theta_dict(Measure):
    theta_by_mode = {}
    for mode, params in Measure:
        theta_str = params.get("theta", "0")
        theta_by_mode[int(mode)] = float(eval(theta_str, {"pi": pi, "np": np}))
    return theta_by_mode


def _projection_vector_for_postselection(mode, value, d, theta_by_mode, q_min, q_max, dq):
    if mode in theta_by_mode:
        q_grid, T, weights = make_fock_to_qtheta_transform_hbar2_v2(
            d, theta_by_mode[mode], q_min, q_max, dq
        )
        if value < 0 or value >= len(q_grid):
            raise ValueError(f"Homodyne post-selection bin {value} is outside [0, {len(q_grid) - 1}].")
        return np.sqrt(weights[value]) * T[value, :].conj()

    if value < 0 or value >= d:
        raise ValueError(f"Fock post-selection value {value} is outside [0, {d - 1}].")
    vec = np.zeros(d, dtype=np.complex128)
    vec[value] = 1.0
    return vec


def _single_disp_to_alpha(disp, mode, hbar=2):
    disp = np.asarray(disp, dtype=np.float64).reshape(-1)
    M = disp.shape[0] // 2
    return (disp[mode] + 1j * disp[M + mode]) / np.sqrt(2 * hbar)


def _apply_local_displacement_to_site(site_tensor, mode, disp, physical_axis, hbar=2):
    if disp is False or disp is None:
        return site_tensor
    alpha = _single_disp_to_alpha(disp, mode, hbar=hbar)
    if np.isclose(alpha, 0.0):
        return site_tensor
    d_local = site_tensor.shape[physical_axis]
    D_local = displace(d_local, alpha).astype(np.complex128)
    displaced = np.tensordot(site_tensor, D_local.T, axes=([physical_axis], [0]))
    if physical_axis != -1 and physical_axis != displaced.ndim - 1:
        displaced = np.moveaxis(displaced, -1, physical_axis)
    return displaced


def exact_postselected_state_mps(path, chi, d=6, Post_P=np.zeros((0, 2), dtype=int),
                                 Measure=None, q_min=-5, q_max=5, dq=0.1,
                                 max_dense_size=5_000_000, disp=None, Displacement=False):
    """Project arbitrary modes and return the leftover dense conditional tensor.

    Modes that appear in both Measure and Post_P are interpreted as q_theta-bin
    post-selections. Modes that appear only in Measure are kept in the returned
    tensor and may later be sampled in the corresponding q_theta basis.
    """
    if Measure is None:
        Measure = []
    if d == 6:
        d = _infer_mps_fock_cutoff(path)

    M = 1
    while os.path.exists(path + f"Gamma_{M}.npy"):
        M += 1

    post_dict = _postselection_dict(Post_P)
    theta_by_mode = _measurement_theta_dict(Measure)

    remaining_modes = [mode for mode in range(M) if mode not in post_dict]
    dense_size = int(d ** len(remaining_modes)) if remaining_modes else 1
    if dense_size > max_dense_size:
        raise MemoryError(
            f"Conditional tensor would have {dense_size} amplitudes. "
            "Increase max_dense_size deliberately or use fewer remaining modes."
        )

    state = None
    kept_modes = []

    for mode in range(M):
        Gamma = np.load(path + f"Gamma_{mode}.npy")[:chi, :chi, :d].astype(np.complex128)

        if mode == 0:
            site = np.sum(Gamma, axis=0)  # (right_bond, physical)
            if Displacement is not False:
                site = _apply_local_displacement_to_site(site, mode, disp, physical_axis=-1)
            if mode in post_dict:
                projector = _projection_vector_for_postselection(
                    mode, post_dict[mode], d, theta_by_mode, q_min, q_max, dq
                )
                state = site @ projector
            else:
                state = np.moveaxis(site, -1, 0)  # (physical, right_bond)
                kept_modes.append(mode)
            continue

        Lambda = np.load(path + f"Lambda_{mode - 1}.npy")[:chi].astype(np.complex128)
        state = state * Lambda.reshape((1,) * (state.ndim - 1) + (-1,))
        new_state = np.tensordot(state, Gamma, axes=([-1], [0]))  # (..., right_bond, physical)
        new_state = np.moveaxis(new_state, -1, -2)  # (..., physical, right_bond)
        if Displacement is not False:
            new_state = _apply_local_displacement_to_site(new_state, mode, disp, physical_axis=-2)

        if mode in post_dict:
            projector = _projection_vector_for_postselection(
                mode, post_dict[mode], d, theta_by_mode, q_min, q_max, dq
            )
            state = np.tensordot(new_state, projector, axes=([-2], [0]))
        else:
            state = new_state
            kept_modes.append(mode)

    conditional_tensor = np.take(state, 0, axis=-1)
    success_probability = float(np.vdot(conditional_tensor, conditional_tensor).real)
    return kept_modes, conditional_tensor, success_probability


def _conditional_tensor_to_sampling_tensor(conditional_tensor, remaining_modes, Measure=None,
                                           q_min=-5, q_max=5, dq=0.1):
    """Map remaining measured modes from Fock amplitudes to discretized q_theta amplitudes."""
    tensor = np.asarray(conditional_tensor, dtype=np.complex128)
    if Measure is None:
        Measure = []
    theta_by_mode = _measurement_theta_dict(Measure)
    if not theta_by_mode or tensor.ndim == 0:
        return tensor

    transformed = tensor
    for axis, mode in enumerate(remaining_modes):
        if mode not in theta_by_mode:
            continue
        local_d = transformed.shape[axis]
        _, T, weights = make_fock_to_qtheta_transform_hbar2_v2(
            local_d, theta_by_mode[mode], q_min, q_max, dq
        )
        weighted_T = (np.sqrt(weights)[:, None] * T).astype(np.complex128)
        transformed = np.tensordot(weighted_T, transformed, axes=([1], [axis]))
        transformed = np.moveaxis(transformed, 0, axis)
    return transformed


def reduced_dm_from_conditional_tensor(conditional_tensor, remaining_modes, target_mode):
    if target_mode not in remaining_modes:
        raise ValueError(f"target_mode={target_mode} is not in remaining_modes={remaining_modes}.")
    tensor = np.asarray(conditional_tensor, dtype=np.complex128)
    if tensor.ndim == 0:
        raise ValueError("No remaining mode is available for a Wigner function.")
    target_axis = remaining_modes.index(target_mode)
    tensor = np.moveaxis(tensor, target_axis, 0)
    d_target = tensor.shape[0]
    matrix = tensor.reshape(d_target, -1)
    rho = matrix @ matrix.conj().T
    trace = np.trace(rho)
    if abs(trace) <= 0:
        raise ValueError("Reduced density matrix has zero trace.")
    return rho / trace


def unnormalized_reduced_dm_from_conditional_tensor(conditional_tensor, remaining_modes, target_mode):
    """Return Tr_other |psi_cond><psi_cond| without normalizing the postselected branch."""
    if target_mode not in remaining_modes:
        raise ValueError(f"target_mode={target_mode} is not in remaining_modes={remaining_modes}.")
    tensor = np.asarray(conditional_tensor, dtype=np.complex128)
    if tensor.ndim == 0:
        raise ValueError("No remaining mode is available for a Wigner function.")
    target_axis = remaining_modes.index(target_mode)
    tensor = np.moveaxis(tensor, target_axis, 0)
    d_target = tensor.shape[0]
    matrix = tensor.reshape(d_target, -1)
    return matrix @ matrix.conj().T


def _regularized_thermal_cholesky(cov_matrix, cov_matrix_pure, tol=1e-9):
    thermal_cov = np.asarray(cov_matrix, dtype=np.float64) - np.asarray(cov_matrix_pure, dtype=np.float64)
    thermal_cov = 0.5 * (thermal_cov + thermal_cov.T)
    min_eval = float(np.min(np.linalg.eigvalsh(thermal_cov)))
    if min_eval < tol:
        thermal_cov = thermal_cov + (tol - min_eval) * np.eye(thermal_cov.shape[0])
    else:
        thermal_cov = thermal_cov + tol * np.eye(thermal_cov.shape[0])
    return np.linalg.cholesky(thermal_cov)


def exact_postselected_wigner_mps_loss_mc(
    cov_matrix,
    cov_matrix_pure,
    path,
    chi,
    d=6,
    Post_P=np.zeros((0, 2), dtype=int),
    Measure=None,
    target_mode=None,
    q_min=-5,
    q_max=5,
    dq=0.1,
    max_dense_size=5_000_000,
    disp=None,
    Displacement=False,
    n_loss_samples=256,
    loss_seed=None,
):
    """Monte Carlo random-displacement version of exact postselection for mixed states.

    The lossy covariance is represented as V = V_p + W.  The MPS is built from
    V_p, then each branch applies a Gaussian random displacement drawn from W.
    We accumulate unnormalized target density matrices so that branches are
    weighted by their actual postselection probabilities.
    """
    if Measure is None:
        Measure = []
    if target_mode is None:
        M = len(cov_matrix) // 2
        remaining = [m for m in range(M) if m not in _postselection_dict(Post_P)]
        if len(remaining) != 1:
            raise ValueError("target_mode must be specified when more than one mode remains.")
        target_mode = remaining[0]
    if n_loss_samples <= 0:
        raise ValueError("n_loss_samples must be positive.")
    if d == 6:
        d = _infer_mps_fock_cutoff(path)

    sqrtW = _regularized_thermal_cholesky(cov_matrix, cov_matrix_pure)
    rng = np.random.default_rng(loss_seed)
    M = sqrtW.shape[0] // 2
    base_disp = np.zeros(2 * M, dtype=np.float64)
    if Displacement is not False and disp is not None:
        base_disp = np.asarray(disp, dtype=np.float64).reshape(-1)
        if base_disp.shape[0] != 2 * M:
            raise ValueError(f"disp must have length {2 * M}, got {base_disp.shape[0]}.")

    rho_sum = None
    success_sum = 0.0
    for _ in range(n_loss_samples):
        branch_mu = sqrtW @ rng.normal(size=2 * M)
        branch_disp = branch_mu + base_disp
        remaining_modes, conditional_tensor, _ = exact_postselected_state_mps(
            path=path,
            chi=chi,
            d=d,
            Post_P=Post_P,
            Measure=Measure,
            q_min=q_min,
            q_max=q_max,
            dq=dq,
            max_dense_size=max_dense_size,
            disp=branch_disp,
            Displacement=True,
        )
        rho_branch = unnormalized_reduced_dm_from_conditional_tensor(
            conditional_tensor, remaining_modes, target_mode
        )
        branch_success = float(np.trace(rho_branch).real)
        success_sum += branch_success
        rho_sum = rho_branch if rho_sum is None else rho_sum + rho_branch

    if rho_sum is None or success_sum <= 0:
        raise ValueError("Loss Monte Carlo postselection produced zero total weight.")

    rho = rho_sum / np.trace(rho_sum)
    x_grid = np.arange(q_min, q_max + dq, dq)
    prog = sf.Program(1)
    with prog.context as q:
        DensityMatrix(rho) | q[0]
    state = sf.Engine("fock", backend_options={"cutoff_dim": rho.shape[0]}).run(prog).state
    W = state.wigner(0, x_grid, x_grid).real
    return W, x_grid, success_sum / float(n_loss_samples), rho


def sample_from_conditional_tensor(conditional_tensor, remaining_modes, M, N, Post_P,
                                   Measure=None, q_min=-5, q_max=5, dq=0.1):
    tensor = _conditional_tensor_to_sampling_tensor(
        conditional_tensor=conditional_tensor,
        remaining_modes=remaining_modes,
        Measure=Measure,
        q_min=q_min,
        q_max=q_max,
        dq=dq,
    )
    samples = np.zeros((N, M), dtype=np.int64)
    for mode, value in _postselection_dict(Post_P).items():
        samples[:, mode] = value

    if len(remaining_modes) == 0:
        return samples

    prob = _normalize_probability_vector(np.abs(tensor.reshape(-1)) ** 2)
    chosen = _sample_probability_vector(prob, N)
    indices = np.array(np.unravel_index(chosen, tensor.shape)).T
    for col, mode in enumerate(remaining_modes):
        samples[:, mode] = indices[:, col]
    return samples


def sample_from_probability_tensor(prob_tensor, remaining_modes, M, N, Post_P):
    prob_tensor = np.asarray(prob_tensor, dtype=np.float64)
    samples = np.zeros((N, M), dtype=np.int64)
    for mode, value in _postselection_dict(Post_P).items():
        samples[:, mode] = value

    if len(remaining_modes) == 0:
        return samples

    prob = _normalize_probability_vector(prob_tensor.reshape(-1))
    chosen = _sample_probability_vector(prob, N)
    indices = np.array(np.unravel_index(chosen, prob_tensor.shape)).T
    for col, mode in enumerate(remaining_modes):
        samples[:, mode] = indices[:, col]
    return samples


def exact_postselected_probability_tensor_mps_loss_mc(
    cov_matrix,
    cov_matrix_pure,
    path,
    chi,
    d=6,
    Post_P=np.zeros((0, 2), dtype=int),
    Measure=None,
    q_min=-5,
    q_max=5,
    dq=0.1,
    max_dense_size=5_000_000,
    disp=None,
    Displacement=False,
    n_loss_samples=256,
    loss_seed=None,
):
    """Accumulate the Fock probability tensor of remaining modes for lossy postselection."""
    if Measure is None:
        Measure = []
    if n_loss_samples <= 0:
        raise ValueError("n_loss_samples must be positive.")
    if d == 6:
        d = _infer_mps_fock_cutoff(path)

    sqrtW = _regularized_thermal_cholesky(cov_matrix, cov_matrix_pure)
    rng = np.random.default_rng(loss_seed)
    M = sqrtW.shape[0] // 2
    base_disp = np.zeros(2 * M, dtype=np.float64)
    if Displacement is not False and disp is not None:
        base_disp = np.asarray(disp, dtype=np.float64).reshape(-1)
        if base_disp.shape[0] != 2 * M:
            raise ValueError(f"disp must have length {2 * M}, got {base_disp.shape[0]}.")

    prob_sum = None
    remaining_modes_ref = None
    success_sum = 0.0
    for _ in range(n_loss_samples):
        branch_mu = sqrtW @ rng.normal(size=2 * M)
        branch_disp = branch_mu + base_disp
        remaining_modes, conditional_tensor, _ = exact_postselected_state_mps(
            path=path,
            chi=chi,
            d=d,
            Post_P=Post_P,
            Measure=Measure,
            q_min=q_min,
            q_max=q_max,
            dq=dq,
            max_dense_size=max_dense_size,
            disp=branch_disp,
            Displacement=True,
        )
        sampling_tensor = _conditional_tensor_to_sampling_tensor(
            conditional_tensor=conditional_tensor,
            remaining_modes=remaining_modes,
            Measure=Measure,
            q_min=q_min,
            q_max=q_max,
            dq=dq,
        )
        branch_prob = np.abs(sampling_tensor) ** 2
        branch_success = float(np.sum(branch_prob))
        success_sum += branch_success
        if remaining_modes_ref is None:
            remaining_modes_ref = remaining_modes
            prob_sum = branch_prob.astype(np.float64)
        else:
            if remaining_modes != remaining_modes_ref:
                raise ValueError("Remaining modes changed across loss Monte Carlo branches.")
            prob_sum += branch_prob

    if prob_sum is None or success_sum <= 0:
        raise ValueError("Loss Monte Carlo postselection produced zero total weight.")
    return remaining_modes_ref, prob_sum, success_sum / float(n_loss_samples)


def _postselection_projector_for_local_dim(mode, value, local_dim, theta_by_mode, q_min, q_max, dq):
    if mode in theta_by_mode:
        q_grid, T, weights = make_fock_to_qtheta_transform_hbar2_v2(
            local_dim, theta_by_mode[mode], q_min, q_max, dq
        )
        if value < 0 or value >= len(q_grid):
            raise ValueError(f"Homodyne post-selection bin {value} is outside [0, {len(q_grid) - 1}].")
        return np.sqrt(weights[value]) * T[value, :].conj()

    if value < 0 or value >= local_dim:
        raise ValueError(f"Fock post-selection value {value} is outside [0, {local_dim - 1}].")
    vec = np.zeros(local_dim, dtype=np.complex128)
    vec[value] = 1.0
    return vec


def _batch_site_tensor_from_mps(path, mode, chi, d, dd, Lambda, displacements=None):
    Gamma = np.load(path + f"Gamma_{mode}.npy")[:chi, :chi, :d].astype(np.complex128)
    physical_dim = max(dd, d)

    if mode == 0:
        site = np.zeros((Gamma.shape[1], physical_dim), dtype=np.complex128)
        site[:, :d] = np.sum(Gamma, axis=0)
        if displacements is None:
            return site[np.newaxis, np.newaxis, :, :]
        displaced = np.einsum("rp,Bkp->Bkr", site, displacements[:, mode], optimize=True)
        return np.moveaxis(displaced, 1, 2)[:, np.newaxis, :, :]

    site = np.zeros((Gamma.shape[0], Gamma.shape[1], physical_dim), dtype=np.complex128)
    site[:, :, :d] = Gamma
    site = site * Lambda[:, mode - 1].reshape(-1, 1, 1)
    if displacements is None:
        return site[np.newaxis, :, :, :]
    return np.einsum("lrp,Bkp->Blrk", site, displacements[:, mode], optimize=True)


def _site_to_sampling_basis(site_tensor, mode, Measure, q_min, q_max, dq):
    theta_by_mode = _measurement_theta_dict(Measure)
    if mode not in theta_by_mode:
        return site_tensor
    local_dim = site_tensor.shape[-1]
    _, T, weights = make_fock_to_qtheta_transform_hbar2_v2(
        local_dim, theta_by_mode[mode], q_min, q_max, dq
    )
    weighted_T = (np.sqrt(weights)[:, None] * T).astype(np.complex128)
    return np.einsum("Blrp,kp->Blrk", site_tensor, weighted_T.conj(), optimize=True)


def _right_env_marginal(site_tensor, right_env):
    return np.einsum(
        "Blrp,Brs,Bmsp->Blm",
        site_tensor,
        right_env,
        site_tensor.conj(),
        optimize=True,
    )


def _measurement_basis_matrix(mode, local_dim, Measure, q_min, q_max, dq):
    theta_by_mode = _measurement_theta_dict(Measure)
    if mode not in theta_by_mode:
        return None
    _, T, weights = make_fock_to_qtheta_transform_hbar2_v2(
        local_dim, theta_by_mode[mode], q_min, q_max, dq
    )
    return (np.sqrt(weights)[:, None] * T).astype(np.complex128).conj()


def _right_env_marginal_in_sampling_basis(site_tensor, right_env, mode, Measure, q_min, q_max, dq):
    basis = _measurement_basis_matrix(mode, site_tensor.shape[-1], Measure, q_min, q_max, dq)
    if basis is None:
        return _right_env_marginal(site_tensor, right_env)

    env = np.zeros((site_tensor.shape[0], site_tensor.shape[1], site_tensor.shape[1]), dtype=np.complex128)
    for vec in basis:
        projected = np.einsum("Blrp,p->Blr", site_tensor, vec, optimize=True)
        env += np.einsum(
            "Blr,Brs,Bms->Blm",
            projected,
            right_env,
            projected.conj(),
            optimize=True,
        )
    return env


def _right_env_projected(site_tensor, right_env, projector):
    projected = np.einsum("Blrp,p->Blr", site_tensor, projector, optimize=True)
    return np.einsum(
        "Blr,Brs,Bms->Blm",
        projected,
        right_env,
        projected.conj(),
        optimize=True,
    )


def _left_env_projected(left_env, site_tensor, projector):
    projected = np.einsum("Blrp,p->Blr", site_tensor, projector, optimize=True)
    return np.einsum(
        "Blm,Blr,Bms->Brs",
        left_env,
        projected,
        projected.conj(),
        optimize=True,
    )


def _sample_site_with_environments_in_sampling_basis(left_env, site_tensor, right_env,
                                                     mode, Measure, q_min, q_max, dq, rng):
    basis = _measurement_basis_matrix(mode, site_tensor.shape[-1], Measure, q_min, q_max, dq)
    if basis is None:
        return _sample_site_with_environments(left_env, site_tensor, right_env, rng)

    probs = np.zeros((site_tensor.shape[0], basis.shape[0]), dtype=np.float64)
    for idx, vec in enumerate(basis):
        projected = np.einsum("Blrp,p->Blr", site_tensor, vec, optimize=True)
        probs[:, idx] = np.einsum(
            "Blm,Blr,Brs,Bms->B",
            left_env,
            projected,
            right_env,
            projected.conj(),
            optimize=True,
        ).real

    probs = np.maximum(probs, 0.0)
    row_sums = np.sum(probs, axis=1)
    if np.any(row_sums <= 0) or not np.all(np.isfinite(row_sums)):
        raise ValueError("Encountered a zero or non-finite conditional probability row.")

    probs = probs / row_sums[:, None]
    cumulative = np.cumsum(probs, axis=1)
    cumulative[:, -1] = 1.0
    draws = rng.random(probs.shape[0])
    choices = np.sum(draws[:, None] > cumulative, axis=1).astype(np.int64)
    chosen_basis = basis[choices]
    chosen_site = np.einsum("Blrp,Bp->Blr", site_tensor, chosen_basis, optimize=True)
    next_left = np.einsum(
        "Blm,Blr,Bms->Brs",
        left_env,
        chosen_site,
        chosen_site.conj(),
        optimize=True,
    )
    return choices, next_left


def _sample_site_with_environments(left_env, site_tensor, right_env, rng):
    probs = np.einsum(
        "Blm,Blrp,Brs,Bmsp->Bp",
        left_env,
        site_tensor,
        right_env,
        site_tensor.conj(),
        optimize=True,
    ).real
    probs = np.maximum(probs, 0.0)
    row_sums = np.sum(probs, axis=1)
    if np.any(row_sums <= 0) or not np.all(np.isfinite(row_sums)):
        raise ValueError("Encountered a zero or non-finite conditional probability row.")

    probs = probs / row_sums[:, None]
    cumulative = np.cumsum(probs, axis=1)
    cumulative[:, -1] = 1.0
    draws = rng.random(probs.shape[0])
    choices = np.sum(draws[:, None] > cumulative, axis=1).astype(np.int64)

    chosen_site = np.take_along_axis(
        site_tensor,
        choices[:, None, None, None],
        axis=3,
    )[:, :, :, 0]
    next_left = np.einsum(
        "Blm,Blr,Bms->Brs",
        left_env,
        chosen_site,
        chosen_site.conj(),
        optimize=True,
    )
    return choices, next_left


def _compress_env_factors(factors, env_rank, cutoff=1e-14):
    """Compress batched right-environment factors F where R = F F^\dagger."""
    factors = np.asarray(factors, dtype=np.complex128)
    B, dim, cols = factors.shape
    keep = min(int(env_rank), dim, cols)
    if cols <= keep:
        return factors

    out = np.zeros((B, dim, keep), dtype=np.complex128)
    for b in range(B):
        rho = factors[b] @ factors[b].conj().T
        rho = 0.5 * (rho + rho.conj().T)
        vals, vecs = np.linalg.eigh(rho)
        order = np.argsort(vals)[::-1]
        vals = np.maximum(vals[order[:keep]].real, 0.0)
        vecs = vecs[:, order[:keep]]
        active = vals > cutoff
        if np.any(active):
            out_b = out[b]
            out_b[:, active] = vecs[:, active] * np.sqrt(vals[active])[None, :]
    return out


def _right_factor_projected(site_tensor, right_factors, projector, env_rank):
    projected = np.einsum("Blrp,p->Blr", site_tensor, projector, optimize=True)
    factors = np.einsum("Blr,Brk->Blk", projected, right_factors, optimize=True)
    return _compress_env_factors(factors, env_rank)


def _right_factor_marginal(site_tensor, right_factors, mode, Measure, q_min, q_max, dq, env_rank):
    basis = _measurement_basis_matrix(mode, site_tensor.shape[-1], Measure, q_min, q_max, dq)
    if basis is None:
        pieces = [
            np.einsum("Blr,Brk->Blk", site_tensor[:, :, :, p], right_factors, optimize=True)
            for p in range(site_tensor.shape[-1])
        ]
    else:
        pieces = []
        for vec in basis:
            projected = np.einsum("Blrp,p->Blr", site_tensor, vec, optimize=True)
            pieces.append(np.einsum("Blr,Brk->Blk", projected, right_factors, optimize=True))

    factors = np.concatenate(pieces, axis=2)
    return _compress_env_factors(factors, env_rank)


def _sample_with_right_factors(left_vec, site_tensor, right_factors, mode, Measure, q_min, q_max, dq, rng):
    basis = _measurement_basis_matrix(mode, site_tensor.shape[-1], Measure, q_min, q_max, dq)
    if basis is None:
        local_dim = site_tensor.shape[-1]
        probs = np.zeros((site_tensor.shape[0], local_dim), dtype=np.float64)
        for p in range(local_dim):
            amp = np.einsum("Bl,Blr->Br", left_vec, site_tensor[:, :, :, p], optimize=True)
            overlaps = np.einsum("Br,Brk->Bk", amp, right_factors, optimize=True)
            probs[:, p] = np.sum(np.abs(overlaps) ** 2, axis=1)
    else:
        probs = np.zeros((site_tensor.shape[0], basis.shape[0]), dtype=np.float64)
        for idx, vec in enumerate(basis):
            projected = np.einsum("Blrp,p->Blr", site_tensor, vec, optimize=True)
            amp = np.einsum("Bl,Blr->Br", left_vec, projected, optimize=True)
            overlaps = np.einsum("Br,Brk->Bk", amp, right_factors, optimize=True)
            probs[:, idx] = np.sum(np.abs(overlaps) ** 2, axis=1)

    probs = np.maximum(probs, 0.0)
    row_sums = np.sum(probs, axis=1)
    if np.any(row_sums <= 0) or not np.all(np.isfinite(row_sums)):
        raise ValueError("Encountered a zero or non-finite conditional probability row.")

    probs = probs / row_sums[:, None]
    cumulative = np.cumsum(probs, axis=1)
    cumulative[:, -1] = 1.0
    choices = np.sum(rng.random(probs.shape[0])[:, None] > cumulative, axis=1).astype(np.int64)

    if basis is None:
        chosen_site = np.take_along_axis(site_tensor, choices[:, None, None, None], axis=3)[:, :, :, 0]
    else:
        chosen_basis = basis[choices]
        chosen_site = np.einsum("Blrp,Bp->Blr", site_tensor, chosen_basis, optimize=True)

    next_left = np.einsum("Bl,Blr->Br", left_vec, chosen_site, optimize=True)
    return choices, next_left


def _left_vec_projected(left_vec, site_tensor, projector):
    projected = np.einsum("Blrp,p->Blr", site_tensor, projector, optimize=True)
    return np.einsum("Bl,Blr->Br", left_vec, projected, optimize=True)


def _can_use_forward_only_postselection(M, Post_P):
    post_modes = sorted(_postselection_dict(Post_P))
    if not post_modes:
        return True
    remaining_modes = [mode for mode in range(M) if mode not in set(post_modes)]
    if not remaining_modes:
        return True
    return max(post_modes) < min(remaining_modes)


def _ensure_trailing_sep(path):
    path_str = str(path)
    if path_str.endswith("\\") or path_str.endswith("/"):
        return path_str
    return path_str + "\\"


def _postselection_auto_reorder_order(M, Post_P):
    post_modes = sorted(_postselection_dict(Post_P))
    post_set = set(post_modes)
    remaining_modes = [mode for mode in range(M) if mode not in post_set]
    return post_modes + remaining_modes


def _mode_mapping_from_order(new_order):
    return {int(old_mode): int(new_idx) for new_idx, old_mode in enumerate(new_order)}


def _permute_covariance_by_mode_order(cov_matrix, new_order):
    cov_matrix = np.asarray(cov_matrix)
    M = cov_matrix.shape[0] // 2
    idx = list(new_order) + [mode + M for mode in new_order]
    return cov_matrix[np.ix_(idx, idx)]


def _permute_disp_by_mode_order(disp, new_order):
    if disp is None:
        return None
    disp = np.asarray(disp)
    M = disp.shape[0] // 2
    idx = list(new_order) + [mode + M for mode in new_order]
    return disp[idx]


def _permute_measure_by_mode_mapping(Measure, old_to_new):
    if Measure is None:
        return []
    return [(int(old_to_new[int(mode)]), params) for mode, params in Measure]


def _permute_post_by_mode_mapping(Post_P, old_to_new):
    post = np.asarray(Post_P, dtype=int)
    if post.size == 0:
        return post.reshape(0, 2)
    out = np.array(post, dtype=int, copy=True)
    out[:, 0] = np.array([old_to_new[int(mode)] for mode in out[:, 0]], dtype=int)
    out = out[np.argsort(out[:, 0])]
    return out


def _restore_samples_from_mode_order(samples_new, new_order):
    samples_old = np.zeros_like(samples_new)
    for new_idx, old_mode in enumerate(new_order):
        samples_old[:, int(old_mode)] = samples_new[:, int(new_idx)]
    return samples_old


def _auto_reordered_mps_path(path, new_order, chi, d):
    base = _ensure_trailing_sep(path)
    order_label = "_".join(str(int(mode)) for mode in new_order)
    return base + f"auto_postselection_reorder_order_{order_label}_d{int(d)}_chi{int(chi)}\\"


def _prepare_postselection_auto_reorder(
    cov_matrix,
    cov_matrix_pure,
    path,
    Measure,
    Post_P,
    disp,
    chi,
    d,
    max_dim=1_000_000,
):
    """Move postselected modes to the front when needed, and rebuild MPS lazily.

    The returned restore callable maps generated samples back to the user's
    original mode order.  This keeps Bee_sampling2_new's external API stable.
    """
    M = len(cov_matrix) // 2
    post = np.asarray(Post_P, dtype=int)
    if post.size == 0 or _can_use_forward_only_postselection(M, post):
        return {
            "reordered": False,
            "cov_matrix": cov_matrix,
            "cov_matrix_pure": cov_matrix_pure,
            "path": str(path),
            "Measure": [] if Measure is None else Measure,
            "Post_P": post.reshape(-1, 2),
            "disp": disp,
            "restore": lambda samples: samples,
            "new_order": list(range(M)),
        }

    new_order = _postselection_auto_reorder_order(M, post)
    old_to_new = _mode_mapping_from_order(new_order)
    cov_reordered = _permute_covariance_by_mode_order(cov_matrix, new_order)
    cov_pure_reordered = _permute_covariance_by_mode_order(cov_matrix_pure, new_order)
    disp_reordered = _permute_disp_by_mode_order(disp, new_order)
    measure_reordered = _permute_measure_by_mode_mapping(Measure, old_to_new)
    post_reordered = _permute_post_by_mode_mapping(post, old_to_new)

    reordered_path = _auto_reordered_mps_path(path, new_order, chi, d)
    if not os.path.exists(reordered_path):
        os.makedirs(reordered_path, exist_ok=True)
    if not os.path.exists(reordered_path + "Gamma_0.npy"):
        First_decomposition(cov_pure_reordered, chi, d, reordered_path, max_dim=max_dim)
        build_MPS(cov_pure_reordered, chi, d, reordered_path)

    return {
        "reordered": True,
        "cov_matrix": cov_reordered,
        "cov_matrix_pure": cov_pure_reordered,
        "path": reordered_path,
        "Measure": measure_reordered,
        "Post_P": post_reordered,
        "disp": disp_reordered,
        "restore": lambda samples: _restore_samples_from_mode_order(samples, new_order),
        "new_order": new_order,
    }


def postselected_forward_batch_sampling(
    cov_matrix,
    cov_matrix_pure,
    path,
    chi,
    d=6,
    dd=12,
    N=100,
    Post_P=np.zeros((0, 2), dtype=int),
    Measure=None,
    q_min=-8,
    q_max=8,
    dq=0.16,
    disp=None,
    Loss=False,
    Displacement=False,
    loss_seed=None,
):
    """Forward-only postselection sampler for prefix postselected modes."""
    if Measure is None:
        Measure = []
    if d == 6:
        d = _infer_mps_fock_cutoff(path)

    M = len(cov_matrix) // 2
    post_dict = _postselection_dict(Post_P)
    if not _can_use_forward_only_postselection(M, Post_P):
        raise ValueError("forward-only postselection requires all postselected modes to precede remaining modes.")

    rng = np.random.default_rng(loss_seed)
    Lambda = np.zeros((chi, M - 1), dtype=np.float32)
    for mode in range(M - 1):
        Lambda[:, mode] = np.load(path + f"Lambda_{mode}.npy")[:chi]

    branch_mu = np.zeros((N, 2 * M), dtype=np.float64)
    if Loss is not False:
        sqrtW = _regularized_thermal_cholesky(cov_matrix, cov_matrix_pure)
        branch_mu += (sqrtW @ rng.normal(size=(2 * M, N))).T
    if Displacement is not False and disp is not None:
        base_disp = np.asarray(disp, dtype=np.float64).reshape(-1)
        if base_disp.shape[0] != 2 * M:
            raise ValueError(f"disp must have length {2 * M}, got {base_disp.shape[0]}.")
        branch_mu += base_disp[np.newaxis, :]

    use_displacement = (Loss is not False) or (Displacement is not False)
    displacements = None
    if use_displacement:
        branch_alpha = batch_mu_to_alpha(branch_mu, hbar=2)
        displacements = batch_displaces(dd, branch_alpha)

    measure_dict = {int(mode): params for mode, params in Measure}
    samples = np.zeros((N, M), dtype=np.int64)
    for mode, value in post_dict.items():
        samples[:, mode] = value

    success_weights = np.ones(N, dtype=np.float64)
    success_probability = None
    pre_tensor = None
    resampled_after_post = False

    first_remaining = min([mode for mode in range(M) if mode not in post_dict], default=M)

    for mode in range(M):
        if mode == first_remaining and not resampled_after_post and post_dict:
            total_weight = float(np.sum(success_weights))
            if total_weight <= 0 or not np.isfinite(total_weight):
                raise ValueError("Postselection produced zero or non-finite total success probability.")
            success_probability = float(np.mean(success_weights))
            selected = rng.choice(N, size=N, replace=True, p=success_weights / total_weight)
            if pre_tensor is not None:
                pre_tensor = pre_tensor[selected]
            if displacements is not None:
                displacements = displacements[selected]
            resampled_after_post = True

        if mode == 0:
            Gamma = np.load(path + f"Gamma_{mode}.npy")[:chi, :chi, :d].astype(np.complex64)
            Gamma_temp = np.zeros((chi, chi, dd), dtype=np.complex64)
            Gamma_temp[:, :, :d] = Gamma
            temp_tensor = np.sum(Gamma_temp, axis=0)
            if use_displacement:
                temp_tensor = np.einsum("mj,Bkj->Bmk", temp_tensor, displacements[:, mode], optimize=True)
            else:
                temp_tensor = np.repeat(temp_tensor[np.newaxis, :, :], N, axis=0)
        else:
            tensor = pre_tensor * Lambda[:, mode - 1]
            Gamma = np.load(path + f"Gamma_{mode}.npy")[:chi, :chi, :d].astype(np.complex64)
            Gamma_temp = np.zeros((chi, chi, dd), dtype=np.complex64)
            Gamma_temp[:, :, :d] = Gamma
            temp_tensor = (tensor @ Gamma_temp.reshape(chi, chi * dd)).reshape(N, chi, dd)
            if use_displacement:
                temp_tensor = np.einsum("Bmj,Bkj->Bmk", temp_tensor, displacements[:, mode], optimize=True)

        local_dim = dd
        if mode in measure_dict:
            theta_str = measure_dict[mode].get("theta", "0")
            theta = eval(theta_str, {"pi": pi, "np": np})
            _, T = make_fock_to_qtheta_transform_hbar2(dd, theta, q_min, q_max, dq)
            temp_tensor = np.tensordot(temp_tensor, T.T.conj(), axes=([2], [0]))
            local_dim = temp_tensor.shape[2]

        temp_abs = np.abs(temp_tensor) ** 2
        if mode == M - 1:
            probs = temp_abs[:, 0, :]
        else:
            probs = np.array([
                np.dot(temp_abs[:, :, j], Lambda[:, mode] ** 2)
                for j in range(local_dim)
            ]).T

        row_sums = np.sum(probs, axis=1)
        if np.any(row_sums <= 0) or not np.all(np.isfinite(row_sums)):
            raise ValueError("Encountered a zero or non-finite probability row.")
        probs = probs / row_sums[:, None]

        if mode in post_dict:
            choice = int(post_dict[mode])
            if choice < 0 or choice >= local_dim:
                raise ValueError(f"Postselection value {choice} is outside [0, {local_dim - 1}] for mode {mode}.")
            choices = np.full(N, choice, dtype=np.int64)
            success_weights *= probs[:, choice]
        else:
            cumulative = np.cumsum(probs, axis=1)
            cumulative[:, -1] = 1.0
            choices = np.sum(rng.random(N)[:, None] > cumulative, axis=1).astype(np.int64)
            samples[:, mode] = choices

        if mode == M - 1:
            break

        batch_to_choice = np.zeros((N, local_dim), dtype=np.complex64)
        batch_to_choice[np.arange(N), choices] = 1.0
        pre_tensor = np.einsum("BmP,BP->Bm", temp_tensor, batch_to_choice, optimize=True)

    if success_probability is None:
        success_probability = float(np.mean(success_weights))
    return samples, success_probability


def exact_postselected_state_mps_to_mps(
    cov_matrix,
    cov_matrix_pure,
    path,
    chi,
    d=6,
    dd=12,
    N=100,
    Post_P=np.zeros((0, 2), dtype=int),
    Measure=None,
    q_min=-5,
    q_max=5,
    dq=0.1,
    disp=None,
    Loss=False,
    Displacement=False,
    loss_seed=None,
    env_rank=None,
):
    """Sample from the postselected state without expanding remaining modes.

    The method builds postselection-aware right environments, then samples the
    remaining modes left-to-right.  For lossy states, the N random displacement
    branches are reweighted by their postselection success probabilities.
    """
    if Measure is None:
        Measure = []
    if d == 6:
        d = _infer_mps_fock_cutoff(path)

    M = len(cov_matrix) // 2
    post_dict = _postselection_dict(Post_P)
    theta_by_mode = _measurement_theta_dict(Measure)
    rng = np.random.default_rng(loss_seed)
    if env_rank is None:
        env_rank = chi

    Lambda = np.zeros((chi, M - 1), dtype=np.float64)
    for mode in range(M - 1):
        Lambda[:, mode] = np.load(path + f"Lambda_{mode}.npy")[:chi]

    branch_mu = np.zeros((N, 2 * M), dtype=np.float64)
    if Loss is not False:
        sqrtW = _regularized_thermal_cholesky(cov_matrix, cov_matrix_pure)
        branch_mu += (sqrtW @ rng.normal(size=(2 * M, N))).T
    if Displacement is not False and disp is not None:
        base_disp = np.asarray(disp, dtype=np.float64).reshape(-1)
        if base_disp.shape[0] != 2 * M:
            raise ValueError(f"disp must have length {2 * M}, got {base_disp.shape[0]}.")
        branch_mu += base_disp[np.newaxis, :]

    if Loss is not False or Displacement is not False:
        branch_alpha = batch_mu_to_alpha(branch_mu, hbar=2)
        displacements = batch_displaces(max(dd, d), branch_alpha)
    else:
        displacements = None

    right_envs = [None] * (M + 1)
    right_envs[M] = np.zeros((N, chi, 1), dtype=np.complex128)
    right_envs[M][:, 0, 0] = 1.0

    for mode in range(M - 1, -1, -1):
        site = _batch_site_tensor_from_mps(path, mode, chi, d, dd, Lambda, displacements)
        if site.shape[0] == 1 and N != 1:
            site = np.repeat(site, N, axis=0)

        if mode in post_dict:
            projector = _postselection_projector_for_local_dim(
                mode, post_dict[mode], site.shape[-1], theta_by_mode, q_min, q_max, dq
            )
            right_envs[mode] = _right_factor_projected(site, right_envs[mode + 1], projector, env_rank)
        else:
            right_envs[mode] = _right_factor_marginal(
                site, right_envs[mode + 1], mode, Measure, q_min, q_max, dq, env_rank
            )

    success_weights = np.maximum(np.sum(np.abs(right_envs[0][:, 0, :]) ** 2, axis=1), 0.0)
    success_probability = float(np.mean(success_weights))
    if success_probability <= 0 or not np.isfinite(success_probability):
        raise ValueError("Postselection produced zero or non-finite total success probability.")

    if Loss is not False:
        branch_probs = success_weights / np.sum(success_weights)
        selected = rng.choice(N, size=N, replace=True, p=branch_probs)
        branch_mu = branch_mu[selected]
        right_envs = [env[selected] for env in right_envs]
        if Loss is not False or Displacement is not False:
            branch_alpha = batch_mu_to_alpha(branch_mu, hbar=2)
            displacements = batch_displaces(max(dd, d), branch_alpha)

    samples = np.zeros((N, M), dtype=np.int64)
    for mode, value in post_dict.items():
        samples[:, mode] = value

    left_vec = np.ones((N, 1), dtype=np.complex128)
    for mode in range(M):
        site = _batch_site_tensor_from_mps(path, mode, chi, d, dd, Lambda, displacements)
        if site.shape[0] == 1 and N != 1:
            site = np.repeat(site, N, axis=0)

        if mode in post_dict:
            projector = _postselection_projector_for_local_dim(
                mode, post_dict[mode], site.shape[-1], theta_by_mode, q_min, q_max, dq
            )
            left_vec = _left_vec_projected(left_vec, site, projector)
            continue

        choices, left_vec = _sample_with_right_factors(
            left_vec,
            site,
            right_envs[mode + 1],
            mode,
            Measure,
            q_min,
            q_max,
            dq,
            rng,
        )
        samples[:, mode] = choices

    return samples, success_probability


def _right_canonicalize_conditional_sites(sites, chi_cond=None, cutoff=1e-12):
    """Right-canonicalize site tensors A[left, right, physical]."""
    if not sites:
        return [], 1.0
    sites = [np.asarray(site, dtype=np.complex128) for site in sites]
    carry_norm = 1.0
    for idx in range(len(sites) - 1, -1, -1):
        site = sites[idx]
        left_dim, right_dim, phys_dim = site.shape
        matrix = site.reshape(left_dim, right_dim * phys_dim)
        U, S, Vh = np.linalg.svd(matrix, full_matrices=False)
        keep = len(S)
        if chi_cond is not None:
            keep = min(keep, int(chi_cond))
        if S.size:
            keep = min(keep, int(np.sum(S > cutoff * max(float(S[0]), 1.0))))
        keep = max(1, keep)
        U = U[:, :keep]
        S = S[:keep]
        Vh = Vh[:keep, :]
        sites[idx] = Vh.reshape(keep, right_dim, phys_dim)
        carry = U * S[np.newaxis, :]
        if idx == 0:
            # The first site's left bond is the scalar boundary.  After the
            # right-canonical sweep this carry contains the unnormalized norm.
            carry_norm = float(np.linalg.norm(carry))
            if carry_norm > 0:
                sites[idx] = sites[idx] * carry_norm
            continue
        prev = sites[idx - 1]
        sites[idx - 1] = np.einsum("lrp,rk->lkp", prev, carry, optimize=True)
    return sites, carry_norm


def project_postselected_mps_to_conditional_mps(
    path,
    chi,
    d=6,
    Post_P=np.zeros((0, 2), dtype=int),
    Measure=None,
    q_min=-5,
    q_max=5,
    dq=0.1,
    disp=None,
    Displacement=False,
    chi_cond=None,
    cutoff=1e-12,
):
    """Project postselected modes and return an MPS over the remaining modes.

    Unlike exact_postselected_state_mps, this never expands the remaining modes
    into a dense d**R tensor.  It removes postselected sites by contracting their
    physical legs with the requested Fock/homodyne projector, then compresses
    the surviving chain back into right-canonical MPS tensors.
    """
    if Measure is None:
        Measure = []
    if d == 6:
        d = _infer_mps_fock_cutoff(path)

    M = 1
    while os.path.exists(path + f"Gamma_{M}.npy"):
        M += 1
    # Keep the conditional MPS in the Fock cutoff used by the source MPS.
    # Homodyne bins are represented by projectors from this Fock space, just
    # like exact_postselected_state_mps.
    physical_dim = d

    post_dict = _postselection_dict(Post_P)
    theta_by_mode = _measurement_theta_dict(Measure)
    Lambda = np.zeros((chi, M - 1), dtype=np.float64)
    for mode in range(M - 1):
        Lambda[:, mode] = np.load(path + f"Lambda_{mode}.npy")[:chi]

    displacements = None
    if Displacement is not False and disp is not None:
        alpha = batch_disp_to_alpha(np.asarray(disp, dtype=np.float64), 1, hbar=2)
        displacements = batch_displaces(physical_dim, alpha)

    pending = np.ones((1, 1), dtype=np.complex128)
    sites = []
    remaining_modes = []

    for mode in range(M):
        site = _batch_site_tensor_from_mps(path, mode, chi, d, physical_dim, Lambda, displacements)[0]
        combined = np.einsum("al,lrp->arp", pending, site, optimize=True)

        if mode in post_dict:
            projector = _postselection_projector_for_local_dim(
                mode, post_dict[mode], combined.shape[-1], theta_by_mode, q_min, q_max, dq
            )
            pending = np.einsum("arp,p->ar", combined, projector, optimize=True)
            continue

        left_dim, right_dim, phys_dim = combined.shape
        matrix = np.moveaxis(combined, -1, 1).reshape(left_dim * phys_dim, right_dim)
        U, S, Vh = np.linalg.svd(matrix, full_matrices=False)
        keep = len(S)
        if chi_cond is not None:
            keep = min(keep, int(chi_cond))
        if S.size:
            keep = min(keep, int(np.sum(S > cutoff * max(float(S[0]), 1.0))))
        keep = max(1, keep)
        U = U[:, :keep]
        S = S[:keep]
        Vh = Vh[:keep, :]
        sites.append(U.reshape(left_dim, phys_dim, keep).transpose(0, 2, 1))
        remaining_modes.append(mode)
        pending = S[:, np.newaxis] * Vh

    if sites:
        final_vec = pending[:, 0]
        sites[-1] = np.einsum("lrp,r->lp", sites[-1], final_vec, optimize=True)[:, np.newaxis, :]
    else:
        final_amp = pending[0, 0]
        return [], [], float(abs(final_amp) ** 2)

    success_probability = float(_conditional_mps_norm(sites))
    sites, _ = _right_canonicalize_conditional_sites(sites, chi_cond=chi_cond, cutoff=cutoff)
    return remaining_modes, sites, success_probability


def _conditional_mps_norm(sites):
    env = np.ones((1, 1), dtype=np.complex128)
    for site in sites:
        env = np.einsum("ab,arp,bsp->rs", env, site, site.conj(), optimize=True)
    return np.real(env[0, 0])


def conditional_mps_to_dense(sites):
    """Convert a small conditional MPS to a dense tensor for validation."""
    if not sites:
        return np.asarray(1.0 + 0.0j)
    state = sites[0][0]  # (right, physical)
    state = np.moveaxis(state, -1, 0)  # (physical, right)
    for site in sites[1:]:
        state = np.tensordot(state, site, axes=([-1], [0]))
        state = np.moveaxis(state, -1, -2)
    return np.take(state, 0, axis=-1)


def sample_from_conditional_mps(
    sites,
    remaining_modes,
    M,
    N,
    Post_P,
    Measure=None,
    q_min=-5,
    q_max=5,
    dq=0.1,
    rng=None,
):
    """Sample all remaining modes from a right-canonical conditional MPS."""
    if Measure is None:
        Measure = []
    rng = np.random.default_rng() if rng is None else rng
    samples = np.zeros((N, M), dtype=np.int64)
    for mode, value in _postselection_dict(Post_P).items():
        samples[:, mode] = value
    if not sites:
        return samples

    left_vec = np.ones((N, 1), dtype=np.complex128)
    for site, mode in zip(sites, remaining_modes):
        site_batch = np.repeat(site[np.newaxis, :, :, :], N, axis=0)
        choices, left_vec = _sample_with_right_canonical_site(
            left_vec, site_batch, mode, Measure, q_min, q_max, dq, rng
        )
        samples[:, mode] = choices
    return samples


def _sample_with_right_canonical_site(left_vec, site_tensor, mode, Measure, q_min, q_max, dq, rng):
    basis = _measurement_basis_matrix(mode, site_tensor.shape[-1], Measure, q_min, q_max, dq)
    if basis is None:
        local_dim = site_tensor.shape[-1]
        probs = np.zeros((site_tensor.shape[0], local_dim), dtype=np.float64)
        amps = []
        for p in range(local_dim):
            amp = np.einsum("Bl,Blr->Br", left_vec, site_tensor[:, :, :, p], optimize=True)
            amps.append(amp)
            probs[:, p] = np.sum(np.abs(amp) ** 2, axis=1)
    else:
        local_dim = basis.shape[0]
        probs = np.zeros((site_tensor.shape[0], local_dim), dtype=np.float64)
        amps = []
        for p, vec in enumerate(basis):
            projected = np.einsum("Blrp,p->Blr", site_tensor, vec, optimize=True)
            amp = np.einsum("Bl,Blr->Br", left_vec, projected, optimize=True)
            amps.append(amp)
            probs[:, p] = np.sum(np.abs(amp) ** 2, axis=1)

    probs = np.maximum(probs, 0.0)
    row_sums = np.sum(probs, axis=1)
    if np.any(row_sums <= 0) or not np.all(np.isfinite(row_sums)):
        raise ValueError("Encountered a zero or non-finite conditional probability row.")
    probs = probs / row_sums[:, None]
    cumulative = np.cumsum(probs, axis=1)
    cumulative[:, -1] = 1.0
    choices = np.sum(rng.random(probs.shape[0])[:, None] > cumulative, axis=1).astype(np.int64)
    next_left = np.stack(amps, axis=1)[np.arange(site_tensor.shape[0]), choices, :]
    return choices, next_left


def sample_from_postselected_conditional_mps_loss_mc(
    cov_matrix,
    cov_matrix_pure,
    path,
    chi,
    d=6,
    N=1000,
    n_loss_branches=64,
    Post_P=np.zeros((0, 2), dtype=int),
    Measure=None,
    q_min=-5,
    q_max=5,
    dq=0.1,
    disp=None,
    Loss=False,
    Displacement=False,
    loss_seed=None,
    chi_cond=None,
):
    """Build postselected conditional-MPS branches and sample from them.

    For mixed/lossy Gaussian states, the loss channel is represented as a
    Monte Carlo ensemble of random displacements.  Each branch is projected into
    its own conditional MPS, weighted by its postselection success probability,
    and then sampled with ordinary right-canonical MPS sampling.
    """
    if Measure is None:
        Measure = []
    if d == 6:
        d = _infer_mps_fock_cutoff(path)

    M = len(cov_matrix) // 2
    rng = np.random.default_rng(loss_seed)
    use_loss = Loss is not False
    use_displacement = use_loss or (Displacement is not False)
    B = max(1, int(n_loss_branches) if use_loss else 1)

    base_disp = np.zeros(2 * M, dtype=np.float64)
    if Displacement is not False and disp is not None:
        base_disp = np.asarray(disp, dtype=np.float64).reshape(-1)
        if base_disp.shape[0] != 2 * M:
            raise ValueError(f"disp must have length {2 * M}, got {base_disp.shape[0]}.")

    branch_disps = np.repeat(base_disp[np.newaxis, :], B, axis=0)
    if use_loss:
        sqrtW = _regularized_thermal_cholesky(cov_matrix, cov_matrix_pure)
        branch_disps += (sqrtW @ rng.normal(size=(2 * M, B))).T

    branches = []
    weights = np.zeros(B, dtype=np.float64)
    remaining_ref = None
    for b in range(B):
        branch_disp = branch_disps[b] if use_displacement else None
        remaining_modes, sites, success = project_postselected_mps_to_conditional_mps(
            path=path,
            chi=chi,
            d=d,
            Post_P=Post_P,
            Measure=Measure,
            q_min=q_min,
            q_max=q_max,
            dq=dq,
            disp=branch_disp,
            Displacement=use_displacement,
            chi_cond=chi_cond,
        )
        if remaining_ref is None:
            remaining_ref = remaining_modes
        elif remaining_modes != remaining_ref:
            raise ValueError("Remaining modes changed across conditional-MPS loss branches.")
        branches.append(sites)
        weights[b] = max(float(success), 0.0)

    total_weight = float(np.sum(weights))
    if total_weight <= 0 or not np.isfinite(total_weight):
        raise ValueError("Postselection produced zero or non-finite total success probability.")

    branch_probs = weights / total_weight
    branch_ids = rng.choice(B, size=N, replace=True, p=branch_probs)
    samples = np.zeros((N, M), dtype=np.int64)
    for b in range(B):
        idx = np.where(branch_ids == b)[0]
        if idx.size == 0:
            continue
        subsamples = sample_from_conditional_mps(
            sites=branches[b],
            remaining_modes=remaining_ref,
            M=M,
            N=idx.size,
            Post_P=Post_P,
            Measure=Measure,
            q_min=q_min,
            q_max=q_max,
            dq=dq,
            rng=rng,
        )
        samples[idx] = subsamples

    return samples, float(np.mean(weights))


def exact_postselected_state_mps_to_mps_right_env(
    cov_matrix,
    cov_matrix_pure,
    path,
    chi,
    d=6,
    dd=12,
    N=100,
    Post_P=np.zeros((0, 2), dtype=int),
    Measure=None,
    q_min=-5,
    q_max=5,
    dq=0.1,
    disp=None,
    Loss=False,
    Displacement=False,
    loss_seed=None,
    env_dtype=np.complex64,
):
    """Right-environment sampler that never expands the remaining modes.

    This keeps future postselection information as bond-space matrices
    E_k with shape (batch, chi, chi).  It is meant for large circuits where
    dense d**R conditional tensors are impossible and where target modes may
    appear before future postselected modes.
    """
    if Measure is None:
        Measure = []
    if d == 6:
        d = _infer_mps_fock_cutoff(path)
    if dd < d:
        dd = d

    M = len(cov_matrix) // 2
    post_dict = _postselection_dict(Post_P)
    theta_by_mode = _measurement_theta_dict(Measure)
    rng = np.random.default_rng(loss_seed)
    env_dtype = np.dtype(env_dtype)

    Lambda = np.zeros((chi, M - 1), dtype=np.float64)
    for mode in range(M - 1):
        Lambda[:, mode] = np.load(path + f"Lambda_{mode}.npy")[:chi]

    branch_mu = np.zeros((N, 2 * M), dtype=np.float64)
    if Loss is not False:
        sqrtW = _regularized_thermal_cholesky(cov_matrix, cov_matrix_pure)
        branch_mu += (sqrtW @ rng.normal(size=(2 * M, N))).T
    if Displacement is not False and disp is not None:
        base_disp = np.asarray(disp, dtype=np.float64).reshape(-1)
        if base_disp.shape[0] != 2 * M:
            raise ValueError(f"disp must have length {2 * M}, got {base_disp.shape[0]}.")
        branch_mu += base_disp[np.newaxis, :]

    use_displacement = (Loss is not False) or (Displacement is not False)
    displacements = None
    if use_displacement:
        branch_alpha = batch_mu_to_alpha(branch_mu, hbar=2)
        displacements = batch_displaces(max(dd, d), branch_alpha)

    right_envs = [None] * (M + 1)
    right_envs[M] = np.zeros((N, chi, chi), dtype=env_dtype)
    right_envs[M][:, 0, 0] = 1.0

    for mode in range(M - 1, -1, -1):
        site = _batch_site_tensor_from_mps(path, mode, chi, d, dd, Lambda, displacements)
        if site.shape[0] == 1 and N != 1:
            site = np.repeat(site, N, axis=0)
        site = site.astype(env_dtype, copy=False)
        right_next = right_envs[mode + 1]

        if mode in post_dict:
            projector = _postselection_projector_for_local_dim(
                mode, post_dict[mode], site.shape[-1], theta_by_mode, q_min, q_max, dq
            ).astype(env_dtype, copy=False)
            right_envs[mode] = _right_env_projected(site, right_next, projector).astype(env_dtype, copy=False)
        else:
            # Future sampled modes are marginalized here. Summing a complete
            # homodyne/Fock POVM is the identity, so do not expand all q-bins
            # while building the right environment. The sampling basis is only
            # needed later when the mode is actually sampled.
            right_envs[mode] = _right_env_marginal(site, right_next).astype(env_dtype, copy=False)

    success_weights = np.maximum(np.real(right_envs[0][:, 0, 0]), 0.0)
    success_probability = float(np.mean(success_weights))
    if success_probability <= 0 or not np.isfinite(success_probability):
        raise ValueError("Postselection produced zero or non-finite total success probability.")

    if Loss is not False:
        branch_probs = success_weights / np.sum(success_weights)
        selected = rng.choice(N, size=N, replace=True, p=branch_probs)
        branch_mu = branch_mu[selected]
        right_envs = [env[selected] for env in right_envs]
        if use_displacement:
            branch_alpha = batch_mu_to_alpha(branch_mu, hbar=2)
            displacements = batch_displaces(max(dd, d), branch_alpha)

    samples = np.zeros((N, M), dtype=np.int64)
    for mode, value in post_dict.items():
        samples[:, mode] = value

    left_env = np.ones((N, 1, 1), dtype=env_dtype)
    for mode in range(M):
        site = _batch_site_tensor_from_mps(path, mode, chi, d, dd, Lambda, displacements)
        if site.shape[0] == 1 and N != 1:
            site = np.repeat(site, N, axis=0)
        site = site.astype(env_dtype, copy=False)

        if mode in post_dict:
            projector = _postselection_projector_for_local_dim(
                mode, post_dict[mode], site.shape[-1], theta_by_mode, q_min, q_max, dq
            ).astype(env_dtype, copy=False)
            left_env = _left_env_projected(left_env, site, projector).astype(env_dtype, copy=False)
            continue

        choices, left_env = _sample_site_with_environments_in_sampling_basis(
            left_env,
            site,
            right_envs[mode + 1],
            mode,
            Measure,
            q_min,
            q_max,
            dq,
            rng,
        )
        left_env = left_env.astype(env_dtype, copy=False)
        samples[:, mode] = choices

    return samples, success_probability


def exact_postselected_state_mps_to_mps_right_env_loss_mc(
    cov_matrix,
    cov_matrix_pure,
    path,
    chi,
    d=6,
    dd=12,
    N=1000,
    n_loss_branches=64,
    sample_batch=100,
    Post_P=np.zeros((0, 2), dtype=int),
    Measure=None,
    q_min=-5,
    q_max=5,
    dq=0.1,
    disp=None,
    Loss=False,
    Displacement=False,
    loss_seed=None,
    env_dtype=np.complex64,
):
    """Memory-safe right-environment sampler with separated loss branches.

    The expensive right environments are built for n_loss_branches random
    displacement branches, then those branches are resampled according to their
    postselection success probabilities to produce N output samples.
    """
    if Measure is None:
        Measure = []
    if d == 6:
        d = _infer_mps_fock_cutoff(path)
    if dd < d:
        dd = d
    if sample_batch <= 0:
        raise ValueError("sample_batch must be positive.")

    M = len(cov_matrix) // 2
    post_dict = _postselection_dict(Post_P)
    theta_by_mode = _measurement_theta_dict(Measure)
    rng = np.random.default_rng(loss_seed)
    env_dtype = np.dtype(env_dtype)

    Lambda = np.zeros((chi, M - 1), dtype=np.float64)
    for mode in range(M - 1):
        Lambda[:, mode] = np.load(path + f"Lambda_{mode}.npy")[:chi]

    use_loss = Loss is not False
    use_displacement = use_loss or (Displacement is not False)
    B_env = int(n_loss_branches) if use_loss else 1
    B_env = max(1, B_env)

    branch_mu = np.zeros((B_env, 2 * M), dtype=np.float64)
    if use_loss:
        sqrtW = _regularized_thermal_cholesky(cov_matrix, cov_matrix_pure)
        branch_mu += (sqrtW @ rng.normal(size=(2 * M, B_env))).T
    if Displacement is not False and disp is not None:
        base_disp = np.asarray(disp, dtype=np.float64).reshape(-1)
        if base_disp.shape[0] != 2 * M:
            raise ValueError(f"disp must have length {2 * M}, got {base_disp.shape[0]}.")
        branch_mu += base_disp[np.newaxis, :]

    displacements_env = None
    if use_displacement:
        branch_alpha = batch_mu_to_alpha(branch_mu, hbar=2)
        displacements_env = batch_displaces(max(dd, d), branch_alpha)

    right_envs = [None] * (M + 1)
    right_envs[M] = np.zeros((B_env, chi, chi), dtype=env_dtype)
    right_envs[M][:, 0, 0] = 1.0

    for mode in range(M - 1, -1, -1):
        site = _batch_site_tensor_from_mps(path, mode, chi, d, dd, Lambda, displacements_env)
        if site.shape[0] == 1 and B_env != 1:
            site = np.repeat(site, B_env, axis=0)
        site = site.astype(env_dtype, copy=False)
        right_next = right_envs[mode + 1]

        if mode in post_dict:
            projector = _postselection_projector_for_local_dim(
                mode, post_dict[mode], site.shape[-1], theta_by_mode, q_min, q_max, dq
            ).astype(env_dtype, copy=False)
            right_envs[mode] = _right_env_projected(site, right_next, projector).astype(env_dtype, copy=False)
        else:
            # Marginalize future non-postselected modes in Fock space; the
            # homodyne basis is used only at the actual sampling step.
            right_envs[mode] = _right_env_marginal(site, right_next).astype(env_dtype, copy=False)

    success_weights = np.maximum(np.real(right_envs[0][:, 0, 0]), 0.0)
    success_probability = float(np.mean(success_weights))
    total_success = float(np.sum(success_weights))
    if total_success <= 0 or not np.isfinite(total_success):
        raise ValueError("Postselection produced zero or non-finite total success probability.")

    if use_loss:
        branch_ids_all = rng.choice(B_env, size=N, replace=True, p=success_weights / total_success)
    else:
        branch_ids_all = np.zeros(N, dtype=np.int64)

    samples = np.zeros((N, M), dtype=np.int64)
    for mode, value in post_dict.items():
        samples[:, mode] = value

    for begin in range(0, N, sample_batch):
        end = min(N, begin + sample_batch)
        branch_ids = branch_ids_all[begin:end]
        B = end - begin
        disp_sel = displacements_env[branch_ids] if displacements_env is not None else None
        batch_samples = np.zeros((B, M), dtype=np.int64)
        for mode, value in post_dict.items():
            batch_samples[:, mode] = value

        left_env = np.ones((B, 1, 1), dtype=env_dtype)
        for mode in range(M):
            site = _batch_site_tensor_from_mps(path, mode, chi, d, dd, Lambda, disp_sel)
            if site.shape[0] == 1 and B != 1:
                site = np.repeat(site, B, axis=0)
            site = site.astype(env_dtype, copy=False)

            if mode in post_dict:
                projector = _postselection_projector_for_local_dim(
                    mode, post_dict[mode], site.shape[-1], theta_by_mode, q_min, q_max, dq
                ).astype(env_dtype, copy=False)
                left_env = _left_env_projected(left_env, site, projector).astype(env_dtype, copy=False)
                continue

            choices, left_env = _sample_site_with_environments_in_sampling_basis(
                left_env,
                site,
                right_envs[mode + 1][branch_ids],
                mode,
                Measure,
                q_min,
                q_max,
                dq,
                rng,
            )
            left_env = left_env.astype(env_dtype, copy=False)
            batch_samples[:, mode] = choices

        samples[begin:end] = batch_samples

    return samples, success_probability


def exact_postselected_wigner_mps(path, chi, d=6, Post_P=np.zeros((0, 2), dtype=int),
                                  Measure=None, target_mode=None, q_min=-5, q_max=5,
                                  dq=0.1, max_dense_size=5_000_000,
                                  return_state=False, disp=None, Displacement=False):
    remaining_modes, conditional_tensor, success_probability = exact_postselected_state_mps(
        path=path,
        chi=chi,
        d=d,
        Post_P=Post_P,
        Measure=Measure,
        q_min=q_min,
        q_max=q_max,
        dq=dq,
        max_dense_size=max_dense_size,
        disp=disp,
        Displacement=Displacement,
    )
    if target_mode is None:
        if len(remaining_modes) != 1:
            raise ValueError("target_mode must be specified when more than one mode remains.")
        target_mode = remaining_modes[0]

    rho = reduced_dm_from_conditional_tensor(conditional_tensor, remaining_modes, target_mode)
    x_grid = np.arange(q_min, q_max + dq, dq)
    prog = sf.Program(1)
    with prog.context as q:
        DensityMatrix(rho) | q[0]
    state = sf.Engine("fock", backend_options={"cutoff_dim": rho.shape[0]}).run(prog).state
    W = state.wigner(0, x_grid, x_grid).real

    if return_state:
        return W, x_grid, success_probability, remaining_modes, conditional_tensor
    return W, x_grid, success_probability


def sampling3_post_section2(chi, path, dd, Lambda, sqrtW, samples_in_parallel, Measure, Post_P,disp,
              q_min=-8, q_max=8, dq=0.16,Loss=False,Displacement=False):

    # Load first MPS tensor
    Gamma = np.load(path + f'Gamma_{0}.npy')
    print('ChiL: {}, d: {}.'.format(Gamma.shape[0], Gamma.shape[2]))
    d = Gamma.shape[2]   # physical dimension
    M = len(sqrtW) // 2  # number of modes / layers
    Pure_state = (Loss is False) and (Displacement is False)
    print("Pure state:", Pure_state)
    # Gaussian displacements for all samples

    if Loss is not False:
        random_array = np.random.normal(size=(2 * M, samples_in_parallel))
        pure_mu = (sqrtW @ random_array).T
        pure_alpha = batch_mu_to_alpha(pure_mu, hbar=2)
    else:
        pure_alpha = np.zeros((samples_in_parallel, M), dtype='complex64')


    if Displacement is not False:
        pure_alpha += batch_disp_to_alpha(disp, samples_in_parallel, hbar=2)

    if Pure_state is False:
        print('Generating displacements')
        displacements = batch_displaces(dd, pure_alpha)

    # Prepare measurement map
    measure_dict = {i: params for (i, params) in Measure}

    np_res = []
    res = []

    # ---------------- SAMPLING LOOP ----------------
    for i in tqdm(range(M)):

        # -------------------------------------------------------
        # (0) FIRST LAYER
        # -------------------------------------------------------
        if i == 0:

            random_thresholds = np.random.rand(samples_in_parallel, 1)

            temp_tensor = np.zeros([chi, chi, dd], dtype='complex64')
            temp_tensor[:, :, :d] = Gamma
            temp_tensor = np.sum(temp_tensor, axis=0)        # (chi, dd)

            if Pure_state is False:
                temp_tensor = np.einsum("mj,Bkj->Bmk", temp_tensor, displacements[:, i])
            else:
                temp_tensor = np.repeat(temp_tensor[np.newaxis, :, :], samples_in_parallel, axis=0)

            # ----------- SPACE TRANSFORM IF i IN Measure -----------
            if i in measure_dict:

                theta_str = measure_dict[i].get('theta', '0')
                theta = eval(theta_str, {'pi': pi})

                # Build transform matrix
                x_grid, T = make_fock_to_qtheta_transform_hbar2(dd, theta, q_min, q_max, dq)

                # Apply transform
                temp_tensor = np.tensordot(temp_tensor, T.T.conj(), axes=([2],[0]))

                # Update dd
                dd = len(x_grid)

            # -------------------------------------------
            # probability + sampling
            # -------------------------------------------
            temp_abs = np.abs(temp_tensor)**2
            probs = [np.dot(temp_abs[:,:,j], Lambda[:,0]**2) for j in range(dd)]
            probs = np.array(probs).T
            probs = probs / np.sum(probs, axis=1)[:,None]

            cumulative_probs = np.cumsum(probs, axis=1)
            random_thresholds = np.repeat(random_thresholds, dd, axis=1)

            matches = np.where(Post_P[:, 0] == i)[0]
            if matches.size > 0:
                k = matches[0]
                PP = int(Post_P[k, 1])
                has_more_photons = make_boolean_matrix(samples_in_parallel, dd, PP)
            else:
                has_more_photons = (random_thresholds > cumulative_probs)            
            #has_more_photons = random_thresholds > cumulative_probs
            n_photons = np.sum(has_more_photons, axis=1)
            res.append(n_photons)

            # Contract back
            batch_to_n_ph = np.zeros([samples_in_parallel, dd], dtype=int)
            for n_ph in range(dd):
                batch_to_n_ph[np.where(n_photons==n_ph)[0], n_ph] = 1

            pre_tensor = np.einsum("BmP, BP -> Bm", temp_tensor, batch_to_n_ph)
            continue

        # -------------------------------------------------------
        # (1) OTHER LAYERS
        # -------------------------------------------------------
        probs = []

        tensor = pre_tensor * Lambda[:, len(res)-1]  # (B, chi)

        Gamma = np.load(path + f'Gamma_{i}.npy')

        # pad into dd
        Gamma_temp = np.zeros([chi, chi, dd], dtype='complex64')
        Gamma_temp[:, :, :Gamma.shape[2]] = Gamma

        # contract
        temp_tensor = (tensor @ Gamma_temp.reshape(chi, chi * dd)).reshape(samples_in_parallel, chi, dd)

        # apply displacement
        if Pure_state is False:
            temp_tensor = np.einsum("Bmj,Bkj->Bmk", temp_tensor, displacements[:, i])

            
        # ----------- SPACE TRANSFORM IF i IN Measure -----------
        if i in measure_dict:

            theta_str = measure_dict[i].get('theta', '0')
            theta = eval(theta_str, {'pi': pi})

            x_grid, T = make_fock_to_qtheta_transform_hbar2(dd, theta, q_min, q_max, dq)

            temp_tensor = np.tensordot(temp_tensor,  T.T.conj(), axes=([2], [0]))

            # update dd
            dd = len(x_grid)

        # probability
        temp_abs = np.abs(temp_tensor) ** 2
        for j in range(dd):
            if len(res) == M-1:
                probs.append(temp_abs[:,0,j])
            else:
                probs.append(np.dot(temp_abs[:,:,j], Lambda[:,len(res)]**2))

        random_thresholds = np.random.rand(samples_in_parallel, 1)

        probs = np.array(probs).T
        probs = probs / np.sum(probs, axis=1)[:,None]

        cum = np.cumsum(probs, axis=1)
        random_thresholds = np.repeat(random_thresholds, dd, axis=1)

        matches = np.where(Post_P[:, 0] == i)[0]
        if matches.size > 0:
            k = matches[0]
            PP = int(Post_P[k, 1])
            has_more_photons = make_boolean_matrix(samples_in_parallel, dd, PP)
        else:
            has_more_photons = (random_thresholds > cum)
        #has_more_photons = random_thresholds > cum
        n_photons = np.sum(has_more_photons, axis=1)
        res.append(n_photons)

        if i == M-1:
            break

        # back contract
        batch_to_n_ph = np.zeros([samples_in_parallel, dd], dtype=int)
        for n_ph in range(dd):
            batch_to_n_ph[np.where(n_photons==n_ph)[0], n_ph] = 1

        pre_tensor = np.einsum("BmP, BP -> Bm", temp_tensor, batch_to_n_ph)

    return np.array(res).T



def Bee_sampling2 (cov_matrix,cov_matrix_pure,path,Measure,post_P,disp,d=6, chi=100,dd=12, N=1000, n=100,Loss=False,Displacement=False,
                                  q_min=-8, q_max=8, dq=0.16,iterations=1):
    """
    Function to sample from a Gaussian state with given covariance matrix and Tensor Network based on cov_matrix_pure.
    """
    M = len(cov_matrix) // 2
    print("Root Directory:", path)
    ###################################### Doing sampling ###################################### 
    
    if Loss is not False:
        thermal_cov = cov_matrix - cov_matrix_pure
        thermal_cov = thermal_cov + 1.000001 * np.eye(len(thermal_cov)) * np.abs(np.min(np.linalg.eigvalsh(thermal_cov))) +1e-6 * np.eye(len(thermal_cov))
        sqrtW = np.linalg.cholesky(thermal_cov)
    else:
        sqrtW = np.zeros((2*M,2*M), dtype='float32')

    
    Lambda = np.zeros([chi, M - 1], dtype='float32')


    for i in range(M - 1):
            Lambda[:, i] = np.load(path + f"Lambda_{i}.npy")
        
    for i in range(iterations):
        samples = np.zeros([0, M], dtype=np.int64)
        for begin_batch in range(0, N, n):
            end_batch = min(N, begin_batch + n)
            samples_in_parallel = end_batch - begin_batch
            subsamples = sampling3_post_section2(chi, path, dd, Lambda, sqrtW, samples_in_parallel,Measure, post_P,disp,q_min, q_max, dq,Loss,Displacement)
            samples = np.concatenate([samples, subsamples], axis=0)
            np.save(path + f"samples_{i}.npy", samples)

    print("Sampling finished, and Samples shape:", samples.shape)
    return samples


def Bee_sampling2_new(cov_matrix, cov_matrix_pure, path, Measure, post_P, disp,
                      d=6, chi=100, dd=12, N=1000, n=100,
                      Loss=False, Displacement=False, q_min=-8, q_max=8,
                      dq=0.16, iterations=1, mode="sampling",
                      return_success_probability=False,
                      max_dense_size=5_000_000,
                      loss_seed=None):
    """Bee_sampling2-compatible entry point with conditional-MPS postselection.

    mode="sampling" keeps the legacy sampling behavior.

    mode="postselection" always projects postselected modes into a new
    conditional MPS over the remaining modes, then samples that MPS. With loss
    it builds a weighted ensemble of conditional-MPS branches. This path does
    not reorder modes and does not build dense d**R conditional tensors.

    mode="postselection_state" uses exact_postselected_state_mps to build the
    dense conditional tensor first, then samples from it. This is intended as a
    small-remaining-mode baseline and may require memory O(d**R).
    """
    if mode == "sampling":
        # Keep the restored legacy sampling API: no success-probability return.
        return_success_probability = False
        return Bee_sampling2(
            cov_matrix=cov_matrix,
            cov_matrix_pure=cov_matrix_pure,
            path=path,
            Measure=Measure,
            post_P=post_P,
            disp=disp,
            d=d,
            chi=chi,
            dd=dd,
            N=N,
            n=n,
            Loss=Loss,
            Displacement=Displacement,
            q_min=q_min,
            q_max=q_max,
            dq=dq,
            iterations=iterations,
        )

    if mode not in ("postselection", "postselection_state"):
        raise ValueError("mode must be 'sampling', 'postselection', or 'postselection_state'.")

    M = len(cov_matrix) // 2
    exact_d = _infer_mps_fock_cutoff(path) if d == 6 else d
    if dd < exact_d:
        dd = exact_d
    # Preserve the legacy path-prefix convention used by First_decomposition
    # and build_MPS: files may be stored as path + "Gamma_0.npy" rather than
    # inside a path directory.
    output_path = str(path)
    Measure_work = [] if Measure is None else Measure
    post_P_work = np.asarray(post_P, dtype=int).reshape(-1, 2)

    samples = np.zeros((0, M), dtype=np.int64)
    success_probability = None

    for i in range(iterations):
        batch_seed = None if loss_seed is None else int(loss_seed) + i * max(N, 1)
        if mode == "postselection_state":
            if Loss is not False:
                raise ValueError("mode='postselection_state' currently supports Loss=False only.")
            remaining_modes, conditional_tensor, success_probability = exact_postselected_state_mps(
                path=str(path),
                chi=chi,
                d=exact_d,
                Post_P=post_P_work,
                Measure=Measure_work,
                q_min=q_min,
                q_max=q_max,
                dq=dq,
                max_dense_size=max_dense_size,
                disp=disp,
                Displacement=Displacement,
            )
            iter_samples = sample_from_conditional_tensor(
                conditional_tensor=conditional_tensor,
                remaining_modes=remaining_modes,
                M=M,
                N=N,
                Post_P=post_P_work,
                Measure=Measure_work,
                q_min=q_min,
                q_max=q_max,
                dq=dq,
            )
        else:
            iter_samples, success_probability = sample_from_postselected_conditional_mps_loss_mc(
                cov_matrix=cov_matrix,
                cov_matrix_pure=cov_matrix_pure,
                path=str(path),
                chi=chi,
                d=exact_d,
                N=N,
                n_loss_branches=max(1, n),
                Post_P=post_P_work,
                Measure=Measure_work,
                q_min=q_min,
                q_max=q_max,
                dq=dq,
                disp=disp,
                Loss=Loss,
                Displacement=Displacement,
                loss_seed=batch_seed,
                chi_cond=chi,
            )
        np.save(output_path + f"samples_{i}.npy", iter_samples)
        samples = iter_samples

    print(f"Sampling finished with Bee_sampling2_new {mode}, and Samples shape:", samples.shape)
    print("Post-selection success probability:", success_probability)
    if return_success_probability:
        return samples, success_probability
    return samples


def simulate_wigner_with_Bee_sampling2_new(
    cov_matrix, cov_matrix_pure, path,
    Measure_base, post_P, disp,
    d=6, chi=100, dd=12,
    q_min=-8, q_max=8, dq=0.16,
    N_angles=12,
    steps=24,
    N=3000, n=1000,
    Loss=False, Displacement=False,
    iterations=1,
    mode_index=None,
    mode="sampling",
    plot=True,
    return_rho=False,
    return_success_probability=False,
    max_dense_size=5_000_000,
    n_loss_samples=256,
    loss_seed=None,
):
    """Wigner generator for either tomography sampling or exact postselection."""
    if mode == "sampling":
        return_success_probability = False
        return simulate_ml_tomography_with_Bee_sampling2(
            cov_matrix=cov_matrix,
            cov_matrix_pure=cov_matrix_pure,
            path=path,
            Measure_base=Measure_base,
            post_P=post_P,
            disp=disp,
            d=d,
            chi=chi,
            dd=dd,
            q_min=q_min,
            q_max=q_max,
            dq=dq,
            N_angles=N_angles,
            steps=steps,
            N=N,
            n=n,
            Loss=Loss,
            Displacement=Displacement,
            iterations=iterations,
            mode_index=mode_index,
            plot=plot,
            return_rho=return_rho,
        )

    if mode != "postselection":
        raise ValueError("mode must be either 'sampling' or 'postselection'.")

    M = len(cov_matrix) // 2
    if mode_index is None:
        mode_index = M - 1

    exact_d = _infer_mps_fock_cutoff(path) if d == 6 else d
    measure_for_post = list(Measure_base) if Measure_base is not None else []
    if Loss is not False:
        W, x_grid, success_probability, rho = exact_postselected_wigner_mps_loss_mc(
            cov_matrix=cov_matrix,
            cov_matrix_pure=cov_matrix_pure,
            path=path,
            chi=chi,
            d=exact_d,
            Post_P=post_P,
            Measure=measure_for_post,
            target_mode=mode_index,
            q_min=q_min,
            q_max=q_max,
            dq=dq,
            max_dense_size=max_dense_size,
            disp=disp,
            Displacement=Displacement,
            n_loss_samples=n_loss_samples,
            loss_seed=loss_seed,
        )
    else:
        W, x_grid, success_probability, remaining_modes, conditional_tensor = exact_postselected_wigner_mps(
            path=path,
            chi=chi,
            d=exact_d,
            Post_P=post_P,
            Measure=measure_for_post,
            target_mode=mode_index,
            q_min=q_min,
            q_max=q_max,
            dq=dq,
            max_dense_size=max_dense_size,
            return_state=True,
            disp=disp,
            Displacement=Displacement,
        )
        rho = reduced_dm_from_conditional_tensor(
            conditional_tensor=conditional_tensor,
            remaining_modes=remaining_modes,
            target_mode=mode_index,
        )

    if plot:
        plot_wigner_marginals(W.real, x_grid, x_grid, 'exact postselection')
        plt.show()
    if return_rho:
        if return_success_probability:
            return W, x_grid, success_probability, rho
        return W, x_grid, rho
    if return_success_probability:
        return W, x_grid, success_probability
    return W, x_grid


def sampling3_post_section2(chi, path, dd, Lambda, sqrtW, samples_in_parallel, Measure, Post_P,disp,
              q_min=-8, q_max=8, dq=0.16,Loss=False,Displacement=False):
    dd_fock=dd
    # Load first MPS tensor
    Gamma = np.load(path + f'Gamma_{0}.npy')
    print('ChiL: {}, d: {}.'.format(Gamma.shape[0], Gamma.shape[2]))
    d = Gamma.shape[2]   # physical dimension
    M = len(sqrtW) // 2  # number of modes / layers
    Pure_state = (Loss is False) and (Displacement is False)
    print("Pure state:", Pure_state)
    # Gaussian displacements for all samples

    if Loss is not False:
        random_array = np.random.normal(size=(2 * M, samples_in_parallel))
        pure_mu = (sqrtW @ random_array).T
        pure_alpha = batch_mu_to_alpha(pure_mu, hbar=2)
    else:
        pure_alpha = np.zeros((samples_in_parallel, M), dtype='complex64')


    if Displacement is not False:
        pure_alpha += batch_disp_to_alpha(disp, samples_in_parallel, hbar=2)

    if Pure_state is False:
        print('Generating displacements')
        displacements = batch_displaces(dd, pure_alpha)

    # Prepare measurement map
    measure_dict = {i: params for (i, params) in Measure}

    def apply_qtheta_measurement(temp_tensor_fock, theta):
        """
        Map the last Fock index onto the discretized rotated quadrature basis.
        The tensors propagated in the sampling loop are contracted with the
        measurement basis through <n | q_theta> = <q_theta | n>^*.
        Quadrature-bin weights belong to the probability discretization layer,
        not to the amplitude transform itself.
        """
        x_grid_local, T_local, weights_local = make_fock_to_qtheta_transform_hbar2_v2(
            dd_fock, theta, q_min, q_max, dq
        )
        temp_tensor_q = np.tensordot(temp_tensor_fock, T_local.conj().T, axes=([2], [0]))
        return x_grid_local, temp_tensor_q, weights_local

    np_res = []
    res = []

    # ---------------- SAMPLING LOOP ----------------
    for i in tqdm(range(M)):

        # -------------------------------------------------------
        # (0) FIRST LAYER
        # -------------------------------------------------------
        if i == 0:

            random_thresholds = np.random.rand(samples_in_parallel, 1)

            temp_tensor = np.zeros([chi, chi, dd], dtype='complex64')
            temp_tensor[:, :, :d] = Gamma
            temp_tensor = np.sum(temp_tensor, axis=0)        # (chi, dd)

            if Pure_state is False:
                temp_tensor = np.einsum("mj,Bkj->Bmk", temp_tensor, displacements[:, i])
            else:
                temp_tensor = np.repeat(temp_tensor[np.newaxis, :, :], samples_in_parallel, axis=0)

            # ----------- SPACE TRANSFORM IF i IN Measure -----------
            if i in measure_dict:

                theta_str = measure_dict[i].get('theta', '0')
                theta = eval(theta_str, {'pi': pi})

                x_grid, temp_tensor, quad_weights = apply_qtheta_measurement(temp_tensor, theta)

                # Update dd
                dd = len(x_grid)
            else:
                quad_weights = None

            # -------------------------------------------
            # probability + sampling
            # -------------------------------------------
            temp_abs = np.abs(temp_tensor)**2
            probs = [np.dot(temp_abs[:,:,j], Lambda[:,0]**2) for j in range(dd)]
            probs = np.array(probs).T
            if quad_weights is not None:
                probs = probs * quad_weights[np.newaxis, :]
            probs = probs / np.sum(probs, axis=1)[:,None]

            cumulative_probs = np.cumsum(probs, axis=1)
            random_thresholds = np.repeat(random_thresholds, dd, axis=1)

            matches = np.where(Post_P[:, 0] == i)[0]
            if matches.size > 0:
                k = matches[0]
                PP = int(Post_P[k, 1])
                has_more_photons = make_boolean_matrix(samples_in_parallel, dd, PP)
            else:
                has_more_photons = (random_thresholds > cumulative_probs)            
            #has_more_photons = random_thresholds > cumulative_probs
            n_photons = np.sum(has_more_photons, axis=1)
            res.append(n_photons)

            # Contract back
            batch_to_n_ph = np.zeros([samples_in_parallel, dd], dtype=int)
            for n_ph in range(dd):
                batch_to_n_ph[np.where(n_photons==n_ph)[0], n_ph] = 1

            pre_tensor = np.einsum("BmP, BP -> Bm", temp_tensor, batch_to_n_ph)
            continue

        # -------------------------------------------------------
        # (1) OTHER LAYERS
        # -------------------------------------------------------

        dd=dd_fock
        probs = []

        tensor = pre_tensor * Lambda[:, len(res)-1]  # (B, chi)

        Gamma = np.load(path + f'Gamma_{i}.npy')

        # pad into dd
        Gamma_temp = np.zeros([chi, chi, dd_fock], dtype='complex64')
        Gamma_temp[:, :, :Gamma.shape[2]] = Gamma

        # contract
        temp_tensor = (tensor @ Gamma_temp.reshape(chi, chi * dd_fock)).reshape(samples_in_parallel, chi, dd_fock)
        # apply displacement
        if Pure_state is False:
            temp_tensor = np.einsum("Bmj,Bkj->Bmk", temp_tensor, displacements[:, i])

            
        # ----------- SPACE TRANSFORM IF i IN Measure -----------
        if i in measure_dict:

            theta_str = measure_dict[i].get('theta', '0')
            theta = eval(theta_str, {'pi': pi})

            x_grid, temp_tensor, quad_weights = apply_qtheta_measurement(temp_tensor, theta)

            # update dd
            dd = len(x_grid)
        else:
            quad_weights = None

        # probability
        temp_abs = np.abs(temp_tensor) ** 2
        for j in range(dd):
            if len(res) == M-1:
                probs.append(temp_abs[:,0,j])
            else:
                probs.append(np.dot(temp_abs[:,:,j], Lambda[:,len(res)]**2))

        random_thresholds = np.random.rand(samples_in_parallel, 1)

        probs = np.array(probs).T
        if quad_weights is not None:
            probs = probs * quad_weights[np.newaxis, :]
        probs = probs / np.sum(probs, axis=1)[:,None]

        cum = np.cumsum(probs, axis=1)
        random_thresholds = np.repeat(random_thresholds, dd, axis=1)

        matches = np.where(Post_P[:, 0] == i)[0]
        if matches.size > 0:
            k = matches[0]
            PP = int(Post_P[k, 1])
            has_more_photons = make_boolean_matrix(samples_in_parallel, dd, PP)
        else:
            has_more_photons = (random_thresholds > cum)
        #has_more_photons = random_thresholds > cum
        n_photons = np.sum(has_more_photons, axis=1)
        res.append(n_photons)

        if i == M-1:
            break

        # back contract
        batch_to_n_ph = np.zeros([samples_in_parallel, dd], dtype=int)
        for n_ph in range(dd):
            batch_to_n_ph[np.where(n_photons==n_ph)[0], n_ph] = 1

        pre_tensor = np.einsum("BmP, BP -> Bm", temp_tensor, batch_to_n_ph)

    return np.array(res).T



def Gaussian_sampling (cov_matrix,local_path, d=6, chi=100,dd=12, N=1000, n=100,iterations=1):
    """
    Function to sample from a Gaussian state with given covariance matrix.
    """
    path = local_path+'_d_{d}_chi_{chi}'
    M = len(cov_matrix) // 2
    print("Root Directory:", path)

    ###################################### Doing decomposition ###################################### 
    sq_cov=SDP_decomposition(cov_matrix, tol=1e-6)

    First_decomposition (sq_cov,chi,d,path,max_dim=10 ** 6)

    ######################################## Biulding MPS ######################################

        
    build_MPS(sq_cov,chi,d,path)

    ######################################## Sampling ######################################
    thermal_cov = cov_matrix - sq_cov
    thermal_cov = thermal_cov + 1.000001 * np.eye(len(thermal_cov)) * np.abs(np.min(np.linalg.eigvalsh(thermal_cov))) +1e-6 * np.eye(len(thermal_cov))
    sqrtW = np.linalg.cholesky(thermal_cov)
    M = sqrtW.shape[0] // 2
    Lambda = np.zeros([chi, M - 1], dtype='float32')


    for i in range(M - 1):
            Lambda[:, i] = np.load(path + f"Lambda_{i}.npy")
        
    for i in range(iterations):
        samples = np.zeros([0, M], dtype='int8')
        for begin_batch in range(0, N, n):
            end_batch = min(N, begin_batch + n)
            samples_in_parallel = end_batch - begin_batch
            subsamples = sampling(chi, path, dd, Lambda, sqrtW, samples_in_parallel, False)
            samples = np.concatenate([samples, subsamples], axis=0)
            np.save(path + f"samples_{i}.npy", samples)
        files_to_delete = glob.glob(path + "*")

    for f in files_to_delete:
        try:
            os.remove(f)
            # print(f"Deleted: {f}")
        except IsADirectoryError:
            # 
            try:
                os.rmdir(f)
            except Exception:
                pass
        except Exception as e:
            print(f"Failed to delete {f}: {e}")


    return samples


def gate_to_cov3(modes, Qgate):
    prog = sf.Program(modes)
    
    with prog.context as q:
        for gate in Qgate:
            gtype = gate[0]

            # --------------------
            # Squeezing
            # --------------------
            if gtype == "Sp":       # p-squeezing
                r = gate[1]
                Sgate(r, np.pi) | q[gate[2]]

            elif gtype == "Sx":     # x-squeezing
                r = gate[1]
                Sgate(r, 0) | q[gate[2]]

            # --------------------
            # Phase rotation
            # --------------------
            elif gtype == "R":
                theta = gate[1]
                Rgate(theta) | q[gate[2]]

            # --------------------
            # Displacement
            # --------------------
            elif gtype == "D":
                amp = float(gate[1]["amp"])
                phi = float(eval(gate[1]["phase"]))
                Dgate(amp/2, phi) | q[gate[2]]


            # --------------------
            # Loss channel
            # --------------------
            elif gtype == "Loss":
                eta = gate[1]        # transmissivity 0–1
                LossChannel(eta) | q[gate[2]]

            # --------------------
            # Beam splitter
            # --------------------
            elif gtype == "BS":
                theta = eval(gate[1]["theta"])
                phi = eval(gate[1]["phi"])
                m1, m2 = gate[2]
                BSgate(theta, phi) | (q[m1], q[m2])

            # --------------------
            # Controlled-Z gate
            # --------------------
            elif gtype == "CZ":
                m1, m2 = gate[2]
                CZgate() | (q[m1], q[m2])

            # --------------------
            # CV-CNOT (SUM gate)
            # --------------------
            elif gtype == "CNOT":
                control, target = gate[2]
                # CNOT_cv = SUM gate = Xgate applied proportional to q
                CXgate(1.0) | (q[control], q[target])

    # Run Gaussian engine
    eng = sf.Engine("gaussian")
    result = eng.run(prog)
    return result.state.cov(), result.state.means()


def safe_float(x):
    """Convert string like 'pi/4' or 'np.pi/3' into float safely."""
    if isinstance(x, (int, float)):
        return float(x)

    if isinstance(x, str):
        # try direct float
        try:
            return float(x)
        except:
            pass
        # try eval
        try:
            return float(eval(x, {"pi": np.pi, "np": np}))
        except:
            return None

    return None


# ============================================================
#  Main circuit drawing function
# ============================================================
def draw_quantum_circuit3(modes, Qgate, Mx=None):
    """
    Visualize quantum circuit with standard symbols:
    Sx, Sp, BS, R, Loss, Disp(D), CZ (circle-dot), CNOT (plus-dot).
    """


    gates = []
    
    for item in Qgate:
        gtype = item[0]

        # Single mode gates
        if gtype in ["Sp", "Sx", "R", "Loss"]:
            param = item[1]
            target = item[2]
            gates.append((gtype, param, target))

        # Two mode gates
        elif gtype in ["BS", "CZ", "CNOT"]:
            param = item[1]
            targets = item[2]
            gates.append((gtype, param, targets))
        
        elif gtype == "D":
            param = item[1]
            targets = item[2]
            gates.append((gtype, param, targets))


    if Mx is None:
        Mx = []

    G = nx.DiGraph()
    y_positions = {i: -i for i in range(modes)}
    gate_nodes = []

    # X-axis placements
    x_sgate = 1
    x_other_start = 3
    other_counter = 0
    spacing = 1     # <--- NEW: horizontal spacing between gates
    # ================================
    # Build graph nodes
    # ================================
    for idx, (gtype, params, targets) in enumerate(gates):

        if gtype in ["Sx", "Sp"]:
            x = x_sgate
        else:
            x = x_other_start + other_counter*spacing
            other_counter += 1

        if gtype == "BS":
            theta = safe_float(params.get("theta", None))
            phi   = safe_float(params.get("phi", None))
            label = f"BS\nθ={theta:.2f}\nφ={phi:.2f}"

        elif gtype == "R":
            val = safe_float(params)
            label = f"R\n{val:.2f}"

        elif gtype == "Loss":
            val = safe_float(params)
            label = f"Loss\n{val:.2f}"

        elif gtype == "D":
            amp = safe_float(params.get("amp", None))
            phi = safe_float(params.get("phase", None))
            label = f"D\nr={amp:.2f}\nφ={phi:.2f}"

        elif gtype in ["Sx", "Sp"]:
            val = safe_float(params)
            label = f"{gtype}\nr={val:.2f}"

        else:
            label = gtype

        if isinstance(targets, int):
            G.add_node(idx, pos=(x, y_positions[targets]), label=label)
            gate_nodes.append((idx, targets, gtype))
        else:
            for t in targets:
                G.add_node(f"{idx}_{t}", pos=(x, y_positions[t]), label=label)
            gate_nodes.append((f"{idx}_{targets[0]}", targets, gtype))

    # ================================
    # Draw circuit
    # ================================
    fig, ax = plt.subplots(figsize=(12, 2 + 0.6 * modes))
    x_end = x_other_start + other_counter + 2

    # Draw horizontal lines
    for m in range(modes):
        y = y_positions[m]
        ax.plot([0, x_end], [y, y], 'k-', linewidth=1.2)
        ax.text(-0.5, y, f"q[{m}]", ha='right', va='center', fontsize=12)

    # Draw gates
    for node, target, gtype in gate_nodes:
        x, y = G.nodes[node]['pos']
        label = G.nodes[node]['label']

        # ---------------- TWO-MODE GATES ----------------
        if isinstance(target, tuple):
            t1, t2 = target
            y1, y2 = y_positions[t1], y_positions[t2]

            # (1) CZ gate
            if gtype == "CZ":
                ax.plot([x, x], [y1, y2], 'k-', linewidth=1.2)
                ax.plot(x, y1, 'o', markersize=8, color='black')
                ax.plot(x, y2, 'o', markersize=8, color='black')
                continue

            # (2) CNOT gate
            if gtype == "CNOT":
                ax.plot([x, x], [y1, y2], 'k-', linewidth=1.2)
                ax.plot(x, y1, 'o', markersize=8, color='black')
                circ = plt.Circle((x, y2), 0.15, fill=False, color='black')
                ax.add_patch(circ)
                ax.plot([x, x], [y2 - 0.15, y2 + 0.15], 'k-')
                ax.plot([x - 0.15, x + 0.15], [y2, y2], 'k-')
                continue

            # (3) BS (white rectangle covering lines)
            height = abs(y1 - y2) + 1.0       # <-- bigger height
            center_y = (y1 + y2) / 2
            ax.add_patch(
                plt.Rectangle(
                    (x - 0.4, center_y - height/2 - 0.1),  # <-- expanded
                    0.8, height + 0.2,
                    facecolor='white',
                    edgecolor='black',
                    linewidth=1.5,
                    zorder=20             # <-- ensure on top of lines
                )
            )
            ax.text(x, center_y, label, ha='center', va='center', fontsize=10, zorder=21)

        # ---------------- SINGLE-MODE GATES ----------------
        else:
            ax.add_patch(
                plt.Rectangle(
                    (x - 0.4, y - 0.44),   # <-- expanded box
                    0.8, 0.8,
                    facecolor='white',
                    edgecolor='black',
                    linewidth=1.5,
                    zorder=20             # <-- on top
                )
            )
            ax.text(x, y, label, ha='center', va='center', fontsize=10, zorder=21)

    # Draw measurement boxes
    for m in range(modes):
        y = y_positions[m]
        fill = 'lightgray' if m in Mx else 'white'
        text = 'Homodyne' if m in Mx else 'PNRD'

        ax.add_patch(
            plt.Rectangle((x_end - 0.35, y - 0.3), 0.7, 0.6,
                          facecolor=fill, edgecolor='black', linestyle='--')
        )
        ax.text(x_end, y, text, ha='center', va='center', fontsize=10)

    ax.axis('off')
    plt.tight_layout()
    plt.show()


def plot_fock_abs_heatmap(fock_state, cutoff=None, title=None, ax=None, show=True,
                          add_colorbar=True, normalize=False):
    """
    Plot a Fock-basis heatmap using absolute values with a white-to-blue colormap.

    Parameters
    ----------
    fock_state : array-like
        Can be either:
        - a ket vector of shape (d,)
        - a density matrix of shape (d, d)
    cutoff : int or None
        If given, crop to the top-left cutoff x cutoff block.
    title : str or None
        Plot title. If None, an automatic title is used.
    ax : matplotlib axis or None
        Existing axis to draw on. If None, a new figure is created.
    show : bool
        Whether to call plt.show() when a new figure is created.
    add_colorbar : bool
        Whether to add a colorbar.
    normalize : bool
        If True, divide the plotted absolute values by their maximum.

    Returns
    -------
    abs_data : np.ndarray
        The plotted absolute-value matrix.
    """
    arr = np.asarray(fock_state)
    if arr.ndim == 1:
        matrix = np.outer(arr, arr.conj())
        auto_title = f"abs(rho), cutoff={matrix.shape[0]}"
    elif arr.ndim == 2:
        matrix = arr
        auto_title = f"abs(rho), cutoff={matrix.shape[0]}"
    else:
        raise ValueError("fock_state must be either a ket vector (1D) or a density matrix (2D).")

    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("The plotted matrix must be square in the Fock basis.")

    if cutoff is not None:
        matrix = matrix[:cutoff, :cutoff]

    abs_data = np.abs(matrix).astype(np.float64)
    if normalize:
        max_val = float(np.max(abs_data))
        if max_val > 0:
            abs_data = abs_data / max_val

    if title is None:
        title = auto_title if cutoff is None else f"abs(rho), cutoff={cutoff}"

    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "white_to_blue",
        ["#ffffff", "#e8f1ff", "#9bc2ff", "#1f5fd6"]
    )

    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.2, 4.8))
        created_fig = True
    else:
        fig = ax.figure

    vmax = float(np.max(abs_data))
    if vmax <= 0:
        vmax = 1.0

    im = ax.imshow(
        abs_data,
        origin="upper",
        cmap=cmap,
        vmin=0.0,
        vmax=vmax,
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_title(title)
    ax.set_xlabel("n")
    ax.set_ylabel("m")

    if add_colorbar:
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    if created_fig:
        plt.tight_layout()
        if show:
            plt.show()

    return abs_data


def build_Measure_embed(vec2, vec_pos):

    Measure_embed = [
        (pos, {"theta": str(float(theta))})
        for pos, theta in zip(vec_pos, vec2)
    ]

    return Measure_embed


def simulate_ml_tomography_with_Bee_sampling2(
    cov_matrix, cov_matrix_pure, path,
    Measure_base, post_P, disp,
    d=6, chi=100, dd=12,
    q_min=-8, q_max=8, dq=0.16,
    N_angles=12,
    steps=24,
    N=3000, n=1000,
    Loss=False, Displacement=False,
    iterations=1,
    mode_index=None,      # 
    plot=True,
    return_rho=False,
):
    # --------- basic sizes ----------
    M = len(cov_matrix) // 2
    if mode_index is None:
        mode_index = M - 1
    if Measure_base is None:
        Measure_base = []
    else:
        Measure_base = list(Measure_base)

    angles = np.linspace(0, pi, N_angles, endpoint=False)
    x_grid = np.arange(q_min, q_max + dq, dq)

    # --------- collect samples for each theta ----------
    samples_per_angle = []

    for theta in angles:
        # 
        Measure_theta = Measure_base + [(mode_index, {"theta": str(theta)})]

        # 
        samp = Bee_sampling2(
            cov_matrix=cov_matrix,
            cov_matrix_pure=cov_matrix_pure,
            path=path,
            Measure=Measure_theta,
            post_P=post_P,
            disp=disp,
            d=d,
            chi=chi,
            dd=dd,
            N=N,
            n=n,
            Loss=Loss,
            Displacement=Displacement,
            q_min=q_min,
            q_max=q_max,
            dq=dq,
            iterations=iterations
        )

        # 
        if not isinstance(samp, np.ndarray) or samp.ndim != 2:
            raise ValueError(f"Bee_sampling2 returned an unexpected format: expected a 2D ndarray")
        if samp.shape[1] <= mode_index:
            raise ValueError(f"Bee_sampling2 returned an unexpected format: expected a 2D ndarray")

        # 
        samples_1mode = samp[:, mode_index].astype(float)
        samples_per_angle.append(samples_1mode)

    # --------- ML reconstruction ----------
    rho_ml = iterative_ml_reconstruction(samples_per_angle, angles, x_grid, d, steps)

    # --------- Wigner ----------
    W = wigner_sf(rho_ml, x_grid)

    # --------- plot ----------
    if plot:
        plot_wigner_marginals(W.real, x_grid,x_grid,'test')
        #plt.savefig('GKP0.png',dpi=800)
        plt.show()

    if return_rho:
        return W, x_grid, rho_ml
    return W, x_grid


def annihilation_operator(d: int) -> np.ndarray:
    """a in truncated Fock basis |0>,...,|d-1|."""
    a = np.zeros((d, d), dtype=np.complex64)
    for n in range(1, d):
        a[n-1, n] = np.sqrt(n)
    return a

def nonGaussian_gate_forFock(gate: str,
                             d: int,
                             gamma: float,
                             *,
                             # Kerr options
                             kerr_form: str = "n2",
                             # Cubic options
                             cubic_form: str = "x3"  # 'x3' means (a+adag)^3 under ħ=2
                             ) -> np.ndarray:
    """
    Return single-mode gate transfer matrix in truncated Fock basis (d x d).

    gate:
      - 'Kerr': diagonal in Fock basis
      - 'Cubic': built from ladder operators a, adag then exponentiated

    gamma:
      - for Kerr: interpreted as kappa
      - for Cubic: interpreted as gamma in the chosen cubic_form
    """
    g = gate.strip().lower()

    if g == "kerr":
        kappa = gamma
        n = np.arange(d, dtype=np.float64)
        form = kerr_form.strip().lower()
        if form == "n2":
            phase = np.exp(-1j * kappa * (n ** 2))
        elif form == "nn1":
            phase = np.exp(-1j * 0.5 * kappa * n * (n - 1.0))
        elif form == "nn1_nohalf":
            phase = np.exp(-1j * kappa * n * (n - 1.0))
        else:
            raise ValueError("kerr_form must be one of: 'n2', 'nn1', 'nn1_nohalf'.")
        return np.diag(phase).astype(np.complex64)

    if g == "cubic":
        a = annihilation_operator(d)
        adag = a.conj().T

        cf = cubic_form.strip().lower()

        # Build the Hermitian generator G, then U = exp(i * gamma * G)
        if cf == "x3":
            # ħ=2 convention: q = a + adag. Cubic phase: exp(i gamma q^3)
            q = a + adag
            G = q @ q @ q  # (a+adag)^3
        elif cf == "a3_plus_adag3":
            # Another common non-Gaussian unitary generator: exp(i gamma (a^3 + adag^3))
            G = (a @ a @ a) + (adag @ adag @ adag)
        elif cf == "a3_minus_adag3":
            # exp(gamma (a^3 - adag^3)) is unitary if gamma is real *and* prefactor is chosen as i*...
            # We keep Hermitian generator: i(a^3 - adag^3) is Hermitian
            G = 1j * ((a @ a @ a) - (adag @ adag @ adag))
        else:
            raise ValueError("cubic_form must be one of: 'x3', 'a3_plus_adag3', 'a3_minus_adag3'.")

        U = expm(1j * gamma * G)
        return U.astype(np.complex64)

    raise ValueError("gate must be 'Kerr' or 'Cubic'.")

def Bee_sampling2_NonGaussianGate (cov_matrix,cov_matrix_pure,path,NonGaussianGate,Measure,post_P,disp,d=6, chi=100,dd=12, N=1000, n=100,Loss=False,Displacement=False,
                                  q_min=-8, q_max=8, dq=0.16,iterations=1):
    """
    Function to sample from a Gaussian state with given covariance matrix and Tensor Network based on cov_matrix_pure.
    """
    M = len(cov_matrix) // 2
    print("Root Directory:", path)
    ###################################### Doing sampling ###################################### 
    
    if Loss is not False:
        thermal_cov = cov_matrix - cov_matrix_pure
        thermal_cov = thermal_cov + 1.000001 * np.eye(len(thermal_cov)) * np.abs(np.min(np.linalg.eigvalsh(thermal_cov))) +1e-6 * np.eye(len(thermal_cov))
        sqrtW = np.linalg.cholesky(thermal_cov)
    else:
        sqrtW = np.zeros((2*M,2*M), dtype='float32')

    
    Lambda = np.zeros([chi, M - 1], dtype='float32')


    for i in range(M - 1):
            Lambda[:, i] = np.load(path + f"Lambda_{i}.npy")
        
    for i in range(iterations):
        samples = np.zeros([0, M], dtype='int8')
        for begin_batch in range(0, N, n):
            end_batch = min(N, begin_batch + n)
            samples_in_parallel = end_batch - begin_batch
            subsamples = sampling3_post_section2_NonGaussianGate(chi, path, dd, Lambda, sqrtW, samples_in_parallel,NonGaussianGate, Measure, post_P,disp,q_min, q_max, dq,Loss,Displacement)
            samples = np.concatenate([samples, subsamples], axis=0)
            np.save(path + f"samples_{i}.npy", samples)

    print("Sampling finished, and Samples shape:", samples.shape)
    return samples


def sampling3_post_section2_NonGaussianGate(chi, path, dd, Lambda, sqrtW, samples_in_parallel,
                           NonGaussianGate, Measure, Post_P, disp,
                           q_min=-8, q_max=8, dq=0.16, Loss=False, Displacement=False):
    dd_fock = dd

    # Load first MPS tensor
    Gamma = np.load(path + f'Gamma_{0}.npy')
    print('ChiL: {}, d: {}.'.format(Gamma.shape[0], Gamma.shape[2]))
    d = Gamma.shape[2]   # physical dimension
    M = len(sqrtW) // 2  # number of modes / layers
    Pure_state = (Loss is False) and (Displacement is False)
    print("Pure state:", Pure_state)

    # Gaussian displacements for all samples
    if Loss is not False:
        random_array = np.random.normal(size=(2 * M, samples_in_parallel))
        pure_mu = (sqrtW @ random_array).T
        pure_alpha = batch_mu_to_alpha(pure_mu, hbar=2)
    else:
        pure_alpha = np.zeros((samples_in_parallel, M), dtype='complex64')

    if Displacement is not False:
        pure_alpha += batch_disp_to_alpha(disp, samples_in_parallel, hbar=2)

    if Pure_state is False:
        print('Generating displacements')
        displacements = batch_displaces(dd, pure_alpha)

    # Prepare measurement map
    measure_dict = {i: params for (i, params) in Measure}

    # Prepare non-Gaussian gate map: {site_index: {'kerr':val} or {'cubic':val}}
    nongate_dict = {i: params for (i, params) in NonGaussianGate}

    np_res = []
    res = []

    # ---------------- SAMPLING LOOP ----------------
    for i in tqdm(range(M)):

        # -------------------------------------------------------
        # (0) FIRST LAYER
        # -------------------------------------------------------
        if i == 0:

            random_thresholds = np.random.rand(samples_in_parallel, 1)

            temp_tensor = np.zeros([chi, chi, dd], dtype='complex64')
            temp_tensor[:, :, :d] = Gamma
            temp_tensor = np.sum(temp_tensor, axis=0)        # (chi, dd)

            if Pure_state is False:
                temp_tensor = np.einsum("mj,Bkj->Bmk", temp_tensor, displacements[:, i])
            else:
                temp_tensor = np.repeat(temp_tensor[np.newaxis, :, :], samples_in_parallel, axis=0)  # (B,chi,dd)

            # ----------- NON-GAUSSIAN GATE IF i IN NonGaussianGate -----------
            if i in nongate_dict:
                gate_spec = nongate_dict[i]  # e.g. {'kerr':0.1} or {'cubic':0.2}
                if 'kerr' in gate_spec:
                    T = nonGaussian_gate_forFock('Kerr', dd_fock, gate_spec['kerr'])  # default n^2
                elif 'cubic' in gate_spec:
                    T = nonGaussian_gate_forFock('Cubic', dd_fock, gate_spec['cubic'])
                else:
                    raise ValueError(f"Unsupported NonGaussianGate spec at site {i}: {gate_spec}")

                temp_tensor = np.tensordot(temp_tensor, T.T, axes=([2], [0]))  # (B,chi,dd_fock)

            # ----------- SPACE TRANSFORM IF i IN Measure -----------
            if i in measure_dict:

                theta_str = measure_dict[i].get('theta', '0')
                theta = eval(theta_str, {'pi': pi})

                # Build transform matrix
                x_grid, T = make_fock_to_qtheta_transform_hbar2(dd_fock, theta, q_min, q_max, dq)

                # Apply transform
                temp_tensor = np.tensordot(temp_tensor, T.T, axes=([2], [0]))

                # Update dd
                dd = len(x_grid)

            # -------------------------------------------
            # probability + sampling
            # -------------------------------------------
            temp_abs = np.abs(temp_tensor)**2
            probs = [np.dot(temp_abs[:, :, j], Lambda[:, 0]**2) for j in range(dd)]
            probs = np.array(probs).T
            probs = probs / np.sum(probs, axis=1)[:, None]

            cumulative_probs = np.cumsum(probs, axis=1)
            random_thresholds = np.repeat(random_thresholds, dd, axis=1)

            matches = np.where(Post_P[:, 0] == i)[0]
            if matches.size > 0:
                k = matches[0]
                PP = int(Post_P[k, 1])
                has_more_photons = make_boolean_matrix(samples_in_parallel, dd, PP)
            else:
                has_more_photons = (random_thresholds > cumulative_probs)

            n_photons = np.sum(has_more_photons, axis=1)
            res.append(n_photons)

            # Contract back
            batch_to_n_ph = np.zeros([samples_in_parallel, dd], dtype=int)
            for n_ph in range(dd):
                batch_to_n_ph[np.where(n_photons == n_ph)[0], n_ph] = 1

            pre_tensor = np.einsum("BmP, BP -> Bm", temp_tensor, batch_to_n_ph)
            continue

        # -------------------------------------------------------
        # (1) OTHER LAYERS
        # -------------------------------------------------------
        dd = dd_fock
        probs = []

        tensor = pre_tensor * Lambda[:, len(res)-1]  # (B, chi)

        Gamma = np.load(path + f'Gamma_{i}.npy')

        # pad into dd
        Gamma_temp = np.zeros([chi, chi, dd_fock], dtype='complex64')
        Gamma_temp[:, :, :Gamma.shape[2]] = Gamma

        # contract
        temp_tensor = (tensor @ Gamma_temp.reshape(chi, chi * dd_fock)).reshape(samples_in_parallel, chi, dd_fock)

        # apply displacement
        if Pure_state is False:
            temp_tensor = np.einsum("Bmj,Bkj->Bmk", temp_tensor, displacements[:, i])

        # ----------- NON-GAUSSIAN GATE IF i IN NonGaussianGate -----------
        if i in nongate_dict:
            gate_spec = nongate_dict[i]
            if 'kerr' in gate_spec:
                T = nonGaussian_gate_forFock('Kerr', dd_fock, gate_spec['kerr'])  # default n^2
            elif 'cubic' in gate_spec:
                T = nonGaussian_gate_forFock('Cubic', dd_fock, gate_spec['cubic'])
            else:
                raise ValueError(f"Unsupported NonGaussianGate spec at site {i}: {gate_spec}")

            temp_tensor = np.tensordot(temp_tensor, T.T, axes=([2], [0]))

        # ----------- SPACE TRANSFORM IF i IN Measure -----------
        if i in measure_dict:

            theta_str = measure_dict[i].get('theta', '0')
            theta = eval(theta_str, {'pi': pi})

            x_grid, T = make_fock_to_qtheta_transform_hbar2(dd_fock, theta, q_min, q_max, dq)

            temp_tensor = np.tensordot(temp_tensor, T.T, axes=([2], [0]))

            # update dd
            dd = len(x_grid)

        # probability
        temp_abs = np.abs(temp_tensor) ** 2
        for j in range(dd):
            if len(res) == M - 1:
                probs.append(temp_abs[:, 0, j])
            else:
                probs.append(np.dot(temp_abs[:, :, j], Lambda[:, len(res)]**2))

        random_thresholds = np.random.rand(samples_in_parallel, 1)

        probs = np.array(probs).T
        probs = probs / np.sum(probs, axis=1)[:, None]

        cum = np.cumsum(probs, axis=1)
        random_thresholds = np.repeat(random_thresholds, dd, axis=1)

        matches = np.where(Post_P[:, 0] == i)[0]
        if matches.size > 0:
            k = matches[0]
            PP = int(Post_P[k, 1])
            has_more_photons = make_boolean_matrix(samples_in_parallel, dd, PP)
        else:
            has_more_photons = (random_thresholds > cum)

        n_photons = np.sum(has_more_photons, axis=1)
        res.append(n_photons)

        if i == M - 1:
            break

        # back contract
        batch_to_n_ph = np.zeros([samples_in_parallel, dd], dtype=int)
        for n_ph in range(dd):
            batch_to_n_ph[np.where(n_photons == n_ph)[0], n_ph] = 1

        pre_tensor = np.einsum("BmP, BP -> Bm", temp_tensor, batch_to_n_ph)

    return np.array(res).T  
