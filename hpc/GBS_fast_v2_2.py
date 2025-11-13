from cluster_utility import *
from MPS_utils import *
from mpi4py import MPI
import gc

comm  = MPI.COMM_WORLD
rank  = comm.Get_rank()     # 0,1,2,...,size-1
size  = comm.Get_size()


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

rootdir = os.path.join(current_dir, '30000modes/data')
path = os.path.join(rootdir, f'30000modes_d_{d}_chi_{chi}')



print("Root Directory:", rootdir)

#M=1000


M = 30000

########################################################################

###########################################################################

max_memory_in_gb = 0.5
max_dim = 10 ** 5
err_tol = 1e-10
complex_type = 'complex64'
# -----------------------------------------

def process_one(compute_site):
    cov = np.load(path + f'cov_{compute_site}.npy', mmap_mode='r')
    sq_cov = cov

    if compute_site < 50:
        res, num, S_l = get_cumsum_kron(sq_cov, compute_site + 1,
                                        max_dim=max_dim, chi=chi, cutoff=d)
        print(compute_site, np.sum(res))
        np.save(path + f'res_{compute_site}.npy', res)
        np.save(path + f'num_{compute_site}.npy', num)
        np.save(path + f'S_{compute_site}.npy', S_l)
        del res, num, S_l; gc.collect()

    elif compute_site >= M - 50:
        res, num, S_l = get_cumsum_kron(sq_cov,
                                        compute_site + 1 - (M - 50) + 51,
                                        max_dim=max_dim, chi=chi, cutoff=d)
        print(compute_site, np.sum(res))
        np.save(path + f'res_{compute_site}.npy', res)
        np.save(path + f'num_{compute_site}.npy', num)
        np.save(path + f'S_{compute_site}.npy', S_l)
        print(S_l.shape)
        del res, num, S_l; gc.collect()

    else:
        res, num, S_l = get_cumsum_kron(sq_cov, 51,
                                        max_dim=max_dim, chi=chi, cutoff=d)
        print(compute_site, np.sum(res))
        np.save(path + f'res_{compute_site}.npy', res)
        np.save(path + f'num_{compute_site}.npy', num)
        np.save(path + f'S_{compute_site}.npy', S_l)
        del res, num, S_l; gc.collect()

        res, num, S_l = get_cumsum_kron(sq_cov, 50,
                                        max_dim=max_dim, chi=chi, cutoff=d)
        print(compute_site, np.sum(res))
        np.save(path + f'resx_{compute_site}.npy', res)
        np.save(path + f'numx_{compute_site}.npy', num)
        np.save(path + f'Sx_{compute_site}.npy', S_l)
        del res, num, S_l; gc.collect()

    del cov, sq_cov

start_time = time.time()
for compute_site in range(rank, M - 1, size):
    print(f"Rank {rank} processing site {compute_site}")
    process_one(compute_site)
end_time = time.time()
print(f"Process 1 finished processing all sites in {end_time - start_time} seconds.")
