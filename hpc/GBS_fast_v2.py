from cluster_utility import *
from MPS_utils import *
from mpi4py import MPI


cov_matrix=np.load("/work3/zeyha/30000modes/9-7-SigmaA.npy", allow_pickle=True)
cov_matrix=(cov_matrix + cov_matrix.T)/2
cov_matrix[-40:, -40:] = np.eye(40)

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
print("All done!")