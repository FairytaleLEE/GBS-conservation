from cluster_utility import *
from MPS_utils import *
from mpi4py import MPI

comm  = MPI.COMM_WORLD
rank  = comm.Get_rank()     # 0,1,2,...,size-1
size  = comm.Get_size()


##########################################################################
# Local Hilbert space dimension for constructing the MPS.
# Usually small because the actual squeezed photon number is small
d=6
# Local Hilbert space dimension for sampling from MPS after displacement.
# Larger because more photons are present in a mode after displacement.
cov_matrix=np.load("data/cov_matrix2.npy")
dd=10
chi=500 # Bond dimension
# Number of samples to save in a single numpy file per site.
# This is to prevent losing data when an error occurs,
# and is useful for rescuing partial progress.
name="MB2000"
# path to save data 
current_dir = '/work3/zeyha'

rootdir = os.path.join(current_dir, 'data')
path = os.path.join(rootdir, name+f'modes_d_{d}_chi_{chi}')

print("Root Directory:", rootdir)

#M=1000
#########################################################################################
#########################################################################################
# cov_matrix1, savepath = Measurement_based_covariance_experimental_generation(nmodes, squeezing=squeezing,antisqueezing=antisqueezing , basis=basis,name=name,save=False, show_plot=False)
# np.save("data/cov_matrix.npy", cov_matrix1)


# cov_matrix2, savepath = Measurement_based_covariance_generation(nmodes, r_dB= squeezing, Loss=0, basis=basis,name=name,save=False, show_plot=False)
# np.save("data/cov_matrix2.npy", cov_matrix2)



M = len(cov_matrix) // 2


###########################################################################

max_memory_in_gb = 1
max_dim = 10 ** 6
err_tol = 1e-10
complex_type = 'complex64'
sq_cov = cov_matrix
# ----------------------------------------------------------------------------


start_time = time.time()
for compute_site in range(rank, M - 1, size):
    print(f"Rank {rank} processing site {compute_site}")
    First_decomposition_HPC (compute_site,sq_cov,chi,d,path,max_dim)
end_time = time.time()
print(f"Process 1 finished processing all sites in {end_time - start_time} seconds.")

comm.Barrier()

start_time = time.time()
for compute_site in range(rank, M, size):
    print(f"Rank {rank} processing site {compute_site}")
    build_MPS_HPC(compute_site,M,sq_cov,chi,d,path, max_memory_in_gb=1, err_tol=1e-10,max_dim = 10 ** 5, complex_type = 'complex64')

end_time = time.time()
print(f"Process 2 finished processing all sites in {end_time - start_time} seconds.")
