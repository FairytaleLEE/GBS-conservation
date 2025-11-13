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
from strawberryfields.ops import S2gate, MeasureFock,Sgate,BSgate,DensityMatrix
from thewalrus import hafnian as Haf
from joblib import Parallel, delayed
import cvxpy as cp



def nothing_function(object):
    return object

tqdm = nothing_function

complex_type = 'complex64'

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
    
    # if n_batch>300 and matshape[0] > 20:
    #     return Haf_batch(A,n_jobs=10)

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
    # print(target.shape)
    n_batch, n_select = target.shape
    all_haf = np.zeros([0], dtype='complex64')
    if n_select == 0:
        n_batch_max = 99999999999
    else:
        n_batch_max = int(max_memory_in_gb * (10 ** 9) // (n_select ** 2 * 8))
    # print(n_batch_max)
    sigma_time = 0
    haf_time = 0
    for begin_batch in range(0, n_batch, n_batch_max):
        end_batch = min(n_batch, begin_batch + n_batch_max)
        start = time.time()
        Sigma2 = Sigma_select(Sigma, target[begin_batch : end_batch])
        sigma_time += time.time() - start
        start = time.time()
        haf = hafnian(Sigma2).astype('complex64')
        haf_time += time.time() - start
        # print(haf)
        all_haf = np.append(all_haf, haf)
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
    return np.diag(data, 1);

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
    print(results.shape)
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

def sampling2(chi,path, Lambda, sqrtW, samples_in_parallel, compare=False):
    Gamma = np.load(path + f'Gamma_{0}.npy')
    dd=Gamma.shape[2]
    print('ChiL: {}, d: {}.'.format(Gamma.shape[0], Gamma.shape[2]))
    d = Gamma.shape[2]
    M = len(sqrtW) // 2
    
    print('Generating random displacements')
    random_array = np.random.normal(size=(2 * M, samples_in_parallel))
    
    pure_mu = sqrtW @ random_array
    pure_mu = pure_mu.T
    pure_alpha = batch_mu_to_alpha(pure_mu, hbar=2)
    displacements = batch_displaces(dd, pure_alpha)
    #print('Disp', displacements.shape)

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
            print('Pre', pre_tensor.shape)
        else:
            probs = []
            tensor = pre_tensor * Lambda[:, len(res) - 1] # samples_in_parallel x chi
            Gamma = np.load(path + f'Gamma_{i}.npy')
            dd=Gamma.shape[2]
            displacements = batch_displaces(dd, pure_alpha)
            #print('Disp', displacements.shape)
            Gamma_temp = np.zeros([chi, chi, dd], dtype='complex64')
            Gamma_temp[:, :, :dd] = Gamma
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
            print('Pre', pre_tensor.shape)

    results = np.array(res).T

    return results


def sampling2_no_disp(chi,path, Lambda, M, samples_in_parallel, compare=False):
    Gamma = np.load(path + f'Gamma_{0}.npy')
    dd=Gamma.shape[2]
    print('ChiL: {}, d: {}.'.format(Gamma.shape[0], Gamma.shape[2]))
    d = Gamma.shape[2]
    
    #print('Generating random displacements')
    #random_array = np.random.normal(size=(2 * M, samples_in_parallel))
    
    #pure_mu = sqrtW @ random_array
    #pure_mu = pure_mu.T
    #pure_alpha = batch_mu_to_alpha(pure_mu, hbar=2)
    #displacements = batch_displaces(dd, pure_alpha)
    #print('Disp', displacements.shape)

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
            #temp_tensor = np.einsum('mj,Bkj->Bmk', temp_tensor, displacements[:, i])
            temp_tensor = np.repeat(temp_tensor[np.newaxis, :, :], samples_in_parallel, axis=0)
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
            #print('Pre', pre_tensor.shape)
        else:
            probs = []
            tensor = pre_tensor * Lambda[:, len(res) - 1] # samples_in_parallel x chi
            Gamma = np.load(path + f'Gamma_{i}.npy')
            dd=Gamma.shape[2]
            #displacements = batch_displaces(dd, pure_alpha)
            #print('Disp', displacements.shape)
            Gamma_temp = np.zeros([chi, chi, dd], dtype='complex64')
            Gamma_temp[:, :, :dd] = Gamma
            temp_tensor = np.copy(tensor) # samples_in_parallel x chi
            temp_tensor = (temp_tensor @ Gamma_temp.reshape(chi, chi * dd)).reshape(samples_in_parallel, chi, dd)
            #temp_tensor = np.einsum('Bmj,Bkj->Bmk', temp_tensor, displacements[:, i])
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
            #print('Pre', pre_tensor.shape)

    results = np.array(res).T

    return results




def sampling2_post_section(chi,path, Lambda, M, samples_in_parallel, Post_P,compare=False):
    Gamma = np.load(path + f'Gamma_{0}.npy')
    dd=Gamma.shape[2]
    print('ChiL: {}, d: {}.'.format(Gamma.shape[0], Gamma.shape[2]))
    d = Gamma.shape[2]
    
    #print('Generating random displacements')
    #random_array = np.random.normal(size=(2 * M, samples_in_parallel))
    
    #pure_mu = sqrtW @ random_array
    #pure_mu = pure_mu.T
    #pure_alpha = batch_mu_to_alpha(pure_mu, hbar=2)
    #displacements = batch_displaces(dd, pure_alpha)
    #print('Disp', displacements.shape)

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
            #temp_tensor = np.einsum('mj,Bkj->Bmk', temp_tensor, displacements[:, i])
            temp_tensor = np.repeat(temp_tensor[np.newaxis, :, :], samples_in_parallel, axis=0)
            pre_tensor = np.copy(temp_tensor)
            temp_tensor = np.abs(temp_tensor) ** 2
            probs = [np.dot(temp_tensor[:, :, j], Lambda[:, 0] ** 2) for j in range(dd)]
            probs = np.array(probs).T
            probs = probs / np.sum(probs, axis=1)[:, np.newaxis]
            cumulative_probs = np.cumsum(probs, axis=1)
            random_thresholds = np.repeat(random_thresholds, dd, axis=1) # samples_in_parallel x cutoff
            
            matches = np.where(Post_P[:, 0] == i)[0]
            if matches.size > 0:
                k = matches[0]
                PP = int(Post_P[k, 1])
                has_more_photons = make_boolean_matrix(samples_in_parallel, dd, PP)
            else:
                has_more_photons = (random_thresholds > cumulative_probs)
            #has_more_photons = random_thresholds > cumulative_probs # samples_in_parallel x cutoff

            #print(has_more_photons)
            n_photons = np.sum(has_more_photons, axis=1)
            res.append(n_photons)
            batch_to_n_ph = np.zeros([samples_in_parallel, dd], dtype=int)
            for n_ph in range(dd):
                batch_to_n_ph[np.where(n_photons == n_ph)[0], n_ph] = 1
            pre_tensor = np.einsum('BmP, BP -> Bm', pre_tensor, batch_to_n_ph)
            #print('Pre', pre_tensor.shape)
        else:
            probs = []
            tensor = pre_tensor * Lambda[:, len(res) - 1] # samples_in_parallel x chi
            Gamma = np.load(path + f'Gamma_{i}.npy')
            dd=Gamma.shape[2]
            #displacements = batch_displaces(dd, pure_alpha)
            #print('Disp', displacements.shape)
            Gamma_temp = np.zeros([chi, chi, dd], dtype='complex64')
            Gamma_temp[:, :, :dd] = Gamma
            temp_tensor = np.copy(tensor) # samples_in_parallel x chi
            temp_tensor = (temp_tensor @ Gamma_temp.reshape(chi, chi * dd)).reshape(samples_in_parallel, chi, dd)
            #temp_tensor = np.einsum('Bmj,Bkj->Bmk', temp_tensor, displacements[:, i])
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

            matches = np.where(Post_P[:, 0] == i)[0]
            if matches.size > 0:
                k = matches[0]
                PP = int(Post_P[k, 1])
                has_more_photons = make_boolean_matrix(samples_in_parallel, dd, PP)
            else:
                has_more_photons = (random_thresholds > cumulative_probs)

            #print(has_more_photons)
            #has_more_photons = random_thresholds > cumulative_probs # samples_in_parallel x cutoff
            n_photons = np.sum(has_more_photons, axis=1) # samples_in_parallel
            res.append(n_photons)

            if i == M - 1:
                break
            
            batch_to_n_ph = np.zeros([samples_in_parallel, dd], dtype=int)
            for n_ph in range(dd):
                batch_to_n_ph[np.where(n_photons == n_ph)[0], n_ph] = 1
            pre_tensor = np.einsum('BmP, BP -> Bm', pre_tensor, batch_to_n_ph)
            #print('Pre', pre_tensor.shape)

    results = np.array(res).T

    return results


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

def convert_selected_gamma_to_qtheta(path, d, Mx, theta, q_min=-5, q_max=5, dq=0.1):

    x_grid, T = make_fock_to_qtheta_transform_hbar2(d, theta, q_min, q_max, dq)

    for i in Mx:
        D = np.load(path + f"Gamma_{i}.npy")
        #print(D.shape[2])
        Gamma_x = convert_gamma_fock_to_x(D, T)
        np.save(path + f"Gamma_{i}.npy", Gamma_x)
        print(f"Converted Gamma_{i}.npy to p basis with shape {Gamma_x.shape}")

    return

def convert_selected_gamma_to_qtheta_r(path, d, Measure, q_min=-5, q_max=5, dq=0.1):

    for i, params in Measure:
        # parse theta string to a float, allowing 'pi' in the expression
        theta_str = params.get('theta', '0')
        # safe eval: only allow 'pi'
        theta = eval(theta_str, {'pi': pi})
        
        x_grid, T = make_fock_to_qtheta_transform_hbar2(d, theta, q_min, q_max, dq)
        D = np.load(path + f"Gamma_{i}.npy")
        #print(D.shape[2])
        Gamma_x = convert_gamma_fock_to_x(D, T)
        np.save(path + f"Gamma_{i}.npy", Gamma_x)
        print(f"Converted Gamma_{i}.npy to {theta} basis with shape {Gamma_x.shape}")

    return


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
    
    col2_real_filtered = x_grid[samples[:, position].astype(int) - 1]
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
    
    col2_real_filtered = x_grid[samples[:, position].astype(int) - 1]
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



def sampling_TN_post_selection(chi, path ,M ,N ,n ,post_P ,iterations):
    for i in tqdm(range(100)):
        time.sleep(0.01)
    Lambda = np.zeros([chi, M - 1], dtype='float32')
    
    for i in range(M - 1):
            Lambda[:, i] = np.load(path + f"Lambda_{i}.npy")
        
    for i in range(iterations):
        samples = np.zeros([0, M], dtype='int8')
        for begin_batch in range(0, N, n):
            end_batch = min(N, begin_batch + n)
            samples_in_parallel = end_batch - begin_batch
            for i in tqdm(range(100)):
                time.sleep(0.01)
                
            subsamples = sampling2_post_section(chi, path, Lambda, M, samples_in_parallel, post_P, False)
            #subsamples = sampling(chi, path, dd, Lambda, sqrtW, samples_in_parallel, False)
            #subsamples = sampling2(chi, path, Lambda, sqrtW, samples_in_parallel, False)
            #subsamples = sampling2_no_disp(chi, path, Lambda, M, samples_in_parallel, False)
            samples = np.concatenate([samples, subsamples], axis=0)
            np.save(path + f"samples_{i}.npy", samples)
    return samples

def draw_quantum_circuit(modes, gates):
    """
    Visualize a quantum circuit with squeezing gates, phase shifts, and beamsplitters.

    Parameters:
    - modes: int, number of modes
    - gates: list of tuples (gate_type, params, mode or (mode1, mode2))
    """
    G = nx.DiGraph()

    # Create mode lines
    y_positions = {i: -i for i in range(modes)}
    gate_nodes = []

    # Predefine x positions for S gates (all aligned) and BS gates
    s_x = 1
    bs_start_x = 2
    bs_counter = 0

    for idx, (gate_type, params, targets) in enumerate(gates):
        if gate_type == 'Sx':
            x = s_x
        elif gate_type == 'Sp':
            x = s_x
        else:
            x = bs_start_x + bs_counter
            bs_counter += 1

        label = f"{gate_type}\n{params}"

        if isinstance(targets, int):
            G.add_node(idx, pos=(x, y_positions[targets]), label=label)
            gate_nodes.append((idx, targets, gate_type))
        elif isinstance(targets, tuple):
            for t in targets:
                G.add_node(f"{idx}_{t}", pos=(x, y_positions[t]), label=label)
            gate_nodes.append((f"{idx}_{targets[0]}", targets, gate_type))

    # Prepare figure and draw mode lines as background
    fig, ax = plt.subplots(figsize=(10, 2 + 0.5 * modes))
    for mode in range(modes):
        ax.plot([0, bs_start_x + bs_counter + 1], [y_positions[mode]] * 2, 'k-', linewidth=1.2, zorder=0)
        ax.text(-0.5, y_positions[mode], f"q[{mode}]", verticalalignment='center', horizontalalignment='right', fontsize=12, zorder=2)

    # Draw gates on top of lines to occlude underlying wires
    for node, target, gtype in gate_nodes:
        x, y = G.nodes[node]['pos']
        if isinstance(target, tuple):  # BS gate
            y1, y2 = y_positions[target[0]], y_positions[target[1]]
            height = abs(y1 - y2) + 0.6
            center_y = (y1 + y2) / 2
            ax.add_patch(plt.Rectangle((x - 0.3, center_y - height / 2), 0.6, height,
                                       fill=True, facecolor='white', edgecolor='black', zorder=3))
            ax.text(x, center_y, G.nodes[node]['label'], ha='center', va='center', fontsize=10, zorder=4)
        else:
            ax.add_patch(plt.Rectangle((x - 0.3, y - 0.3), 0.6, 0.6,
                                       fill=True, facecolor='white', edgecolor='black', zorder=3))
            ax.text(x, y, G.nodes[node]['label'], ha='center', va='center', fontsize=10, zorder=4)

    ax.axis('off')
    plt.tight_layout()
    plt.show()

def gate_to_circuit(Qgate):
    """
    Convert Qgate format to gates format for drawing.
    
    Qgate format:
    - Single-mode: ('Sp' or 'Sx', r_value, mode)
    - Two-mode BS: ('BS', {'theta': 'pi/6', 'phi': '0'}, (mode1, mode2))
    
    Returns:
    - gates list compatible with draw_quantum_circuit
    """
    gates = []
    for item in Qgate:
        gate_type = item[0]
        if gate_type in ['Sp', 'Sx']:
            r = item[1]
            target = item[2]
            gates.append((gate_type, f"r={r}", target))
        elif gate_type == 'BS':
            params = item[1]
            theta = params['theta']
            phi = params['phi']
            targets = item[2]
            gates.append(('BS', f"theta={theta}\n phi={phi}", targets))
    return gates


def gate_to_cov(modes, Qgate):
    """
    Convert Qgate format into a Strawberry Fields program and return the covariance matrix.

    Parameters:
    - Qgate: list of gates in ('Sp' or 'Sx' or 'BS', params, mode(s)) format
    - modes: number of modes (default 3)

    Returns:
    - 2N x 2N covariance matrix (numpy array)
    """
    prog = sf.Program(modes)

    with prog.context as q:
        for gate in Qgate:
            gtype = gate[0]
            if gtype == 'Sp':
                r = gate[1]
                m = gate[2]
                Sgate(r, np.pi) | q[m]
            elif gtype == 'Sx':
                r = gate[1]
                m = gate[2]
                Sgate(r, 0) | q[m]
            elif gtype == 'BS':
                params = gate[1]
                theta = eval(params['theta'])
                phi = eval(params['phi'])
                m1, m2 = gate[2]
                BSgate(theta, phi) | (q[m1], q[m2])

    eng = sf.Engine("gaussian")
    result = eng.run(prog)
    state = result.state
    return state.cov()

def draw_quantum_circuit2(modes, gates, Mx=None):
    """
    Visualize a quantum circuit with squeezing gates, phase shifts, and beamsplitters.

    Parameters:
    - modes: int, number of modes
    - gates: list of tuples (gate_type, params, mode or (mode1, mode2))
    - Mx: list of mode indices to be measured by Homodyne; others use PNRD.
    """
    if Mx is None:
        Mx = []

    G = nx.DiGraph()

    # Y positions of modes
    y_positions = {i: -i for i in range(modes)}
    gate_nodes = []

    # Fix x-positioning
    s_x = 1
    bs_start_x = 2
    bs_counter = 0

    for idx, (gate_type, params, targets) in enumerate(gates):
        if gate_type in ['Sx', 'Sp']:
            x = s_x
        else:  # BS gate
            x = bs_start_x + bs_counter
            bs_counter += 1

        label = f"{gate_type}\n{params}"

        if isinstance(targets, int):
            G.add_node(idx, pos=(x, y_positions[targets]), label=label)
            gate_nodes.append((idx, targets, gate_type))
        elif isinstance(targets, tuple):
            for t in targets:
                G.add_node(f"{idx}_{t}", pos=(x, y_positions[t]), label=label)
            gate_nodes.append((f"{idx}_{targets[0]}", targets, gate_type))

    # Plot setup
    fig, ax = plt.subplots(figsize=(10, 2 + 0.5 * modes))
    x_end = bs_start_x + bs_counter + 1.5

    # Draw horizontal mode lines
    for mode in range(modes):
        y = y_positions[mode]
        ax.plot([0, x_end], [y] * 2, 'k-', linewidth=1.2, zorder=0)
        ax.text(-0.5, y, f"q[{mode}]", va='center', ha='right', fontsize=12, zorder=2)

    # Draw gates
    for node, target, gtype in gate_nodes:
        x, y = G.nodes[node]['pos']
        if isinstance(target, tuple):  # BS gate
            y1, y2 = y_positions[target[0]], y_positions[target[1]]
            height = abs(y1 - y2) + 0.6
            center_y = (y1 + y2) / 2
            ax.add_patch(plt.Rectangle((x - 0.3, center_y - height / 2), 0.6, height,
                                       fill=True, facecolor='white', edgecolor='black', zorder=3))
            ax.text(x, center_y, G.nodes[node]['label'], ha='center', va='center', fontsize=10, zorder=4)
        else:
            ax.add_patch(plt.Rectangle((x - 0.3, y - 0.3), 0.6, 0.6,
                                       fill=True, facecolor='white', edgecolor='black', zorder=3))
            ax.text(x, y, G.nodes[node]['label'], ha='center', va='center', fontsize=10, zorder=4)

    # Draw measurement boxes at the end
    for mode in range(modes):
        y = y_positions[mode]
        fill_color = 'lightgray' if mode in Mx else 'white'
        label = 'Homodyne' if mode in Mx else 'PNRD'
        ax.add_patch(plt.Rectangle((x_end - 0.3, y - 0.3), 0.6, 0.6,
                                   fill=True, facecolor=fill_color, edgecolor='black', linestyle='--', zorder=3))
        ax.text(x_end, y, label, ha='center', va='center', fontsize=10, zorder=4)

    ax.axis('off')
    plt.tight_layout()
    plt.show()




def generate_Qgate_4row_cluster(nmodes, r, theta):
    """
    Generate a Qgate list for building a 4-row cluster state.

    Parameters:
    - nmodes: total number of modes, must be a multiple of 4
    - r: squeezing parameter
    - theta: beamsplitter angle

    Returns:
    - Qgate: list of quantum gates in the format:
        [('Sp' or 'Sx', r, mode), ('BS', {'theta': ..., 'phi': ...}, (mode1, mode2)), ...]
    """
    import numpy as np
    assert nmodes % 4 == 0, "nmodes must be a multiple of 4"
    ncols = nmodes // 4
    phi = np.pi / 2
    Qgate = []

    # 1) Apply squeezing and phase shift to row 2 and 3
    for col in range(ncols):
        for row in (2, 3):
            mode = col * 4 + row
            if row == 2:
                Qgate.append(('Sp', r, mode))
            elif row == 3:
                Qgate.append(('Sx', r, mode))
            else:
                Qgate.append(('Sx', 0, mode))

    # 2) Apply beamsplitters between row 2 and 3 within each column (EPR pairs)
    for col in range(ncols):
        m0 = col * 4 + 2
        m1 = col * 4 + 3
        Qgate.append(('BS', {'theta': 'pi/4', 'phi': '0'}, (m0, m1)))

    # 3) Connect between columns: m3 ↔ m6
    for col in range(ncols - 1):
        m0 = col * 4 + 3
        m1 = col * 4 + 6
        Qgate.append(('BS', {'theta': 'pi/4', 'phi': '0'}, (m0, m1)))

    # 4) Apply cross-row beamsplitters within each column: 0↔2 and 1↔3
    for col in range(ncols):
        m0 = col * 4 + 0
        m2 = col * 4 + 2
        Qgate.append(('BS', {'theta': f'{theta}', 'phi': '0'}, (m0, m2)))

        m1 = col * 4 + 1
        m3 = col * 4 + 3
        Qgate.append(('BS', {'theta': f'{theta}', 'phi': '0'}, (m1, m3)))

    return Qgate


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
    - samples: array of shape (J, raw_len), raw measurement data for each angle
    - angles: array of J measurement angles
    - x_grid: array of L grid points
    - d: Fock truncation dimension
    - iterations: number of ML iterations

    Returns:
    - rho: reconstructed density matrix (d x d)
    """
    samples = np.array(samples)
    J, raw_len = samples.shape
    position = raw_len - 1

    # Build histogram counts N[j, i]
    L = len(x_grid)
    counts = np.zeros((J, L), dtype=float)
    for j in range(J):
        raw = samples[j]
        real_positions = x_grid[raw.astype(int) - 1]
        counts[j], _ = np.histogram(real_positions, bins=L, range=(x_grid[0], x_grid[-1]))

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



def Gaussian_sampling (cov_matrix,local_path, d=6, chi=100,dd=10, N=1000, n=100,iterations=1):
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


def Gaussian_sampling_v2 (cov_matrix,local_path, d=6, chi=100,dd=10, N=1000, n=100,iterations=1):
    """
    Function to sample from a Gaussian state with given covariance matrix.
    """
    path = local_path+'_d_{d}_chi_{chi}'
    M = len(cov_matrix) // 2
    print("Root Directory:", path)

    ###################################### Doing decomposition ###################################### 
    sq_cov=SDP_decomposition_v2(cov_matrix, tol=1e-6)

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

def is_psd(matrix, tol=1e-7):
    # 
    eigvals = np.linalg.eigvalsh(matrix)  # 
    return np.all(eigvals > -tol)

