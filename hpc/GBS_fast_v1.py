from cluster_utility import *
from MPS_utils import *
from mpi4py import MPI

comm  = MPI.COMM_WORLD
rank  = comm.Get_rank()     # 0,1,2,...,size-1
size  = comm.Get_size()
#########################################################################################
cov_matrix=np.load("cov_512modes.npy")

##########################################################################
# Local Hilbert space dimension for constructing the MPS.
# Usually small because the actual squeezed photon number is small
d=4
# Local Hilbert space dimension for sampling from MPS after displacement.
# Larger because more photons are present in a mode after displacement.
dd=10
chi=100 # Bond dimension
# Number of samples to save in a single numpy file per site.
# This is to prevent losing data when an error occurs,
# and is useful for rescuing partial progress.

# path to save data 
current_dir = '/work3/zeyha'

rootdir = os.path.join(current_dir, 'data')
path = os.path.join(rootdir, f'1024modes_d_{d}_chi_{chi}')

outfile = 'output.out'

print("Root Directory:", rootdir)
print("Output File:", outfile)

#M=1000


M = len(cov_matrix) // 2

########################################################################
for i in range(M):
    compute_site = i  #

    if i < 50:
        sub_sigma =cov_matrix[0:202, 0:202]
        sub_cov=symp.xpxp_to_xxpp(sub_sigma)
    elif i >= M - 51:
        sub_sigma =cov_matrix[-202:, -202:]
        sub_cov=symp.xpxp_to_xxpp(sub_sigma)
    else:
        start = 2 * i - 100
        end = 2 * i + 102  
        sub_sigma =cov_matrix[start:end, start:end]
        sub_cov=symp.xpxp_to_xxpp(sub_sigma)
        

    if i%100==0:
        print(i)

    np.save(path + f'cov_{compute_site}.npy', sub_cov)

###########################################################################

max_memory_in_gb = 1
max_dim = 10 ** 5
err_tol = 1e-10
complex_type = 'complex64'
# -----------------------------------------

def process_one(compute_site):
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


start_time = time.time()
for compute_site in range(rank, M - 1, size):
    print(f"Rank {rank} processing site {compute_site}")
    process_one(compute_site)
end_time = time.time()
print(f"Process 1 finished processing all sites in {end_time - start_time} seconds.")

def process_two(compute_site):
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


start_time = time.time()
for compute_site in range(rank, M, size):
    print(f"Rank {rank} processing site {compute_site}")
    process_two(compute_site)

end_time = time.time()
print(f"Process 2 finished processing all sites in {end_time - start_time} seconds.")
