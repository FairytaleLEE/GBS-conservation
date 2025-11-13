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
N = 10000      # total samples per mode
n = 1000       # batch size (reduce if OOM)


# path to save data 
current_dir = '/work3/zeyha'

rootdir = os.path.join(current_dir, '30000modes/data')
path = os.path.join(rootdir, f'30000modes_d_{d}_chi_{chi}')



print("Root Directory:", rootdir)

#M=1000


M = len(cov_matrix) // 2


def batch_mu_to_alpha(mu: np.ndarray, hbar: float = 2.0):
    M = mu.shape[1] // 2
    return (mu[:, :M] + 1j * mu[:, M:]) / np.sqrt(2 * hbar)
########################################################################
cov = symp.xpxp_to_xxpp(cov_matrix)
sq_cov=cov
thermal_cov = sq_cov - cov

thermal_cov = thermal_cov + 1.000001 * np.eye(len(thermal_cov)) * np.abs(np.min(np.linalg.eigvalsh(thermal_cov))) + 1e-8 * np.eye(len(thermal_cov))
sqrtW = np.linalg.cholesky(thermal_cov)

print('Generating random displacements (scatter by local mode blocks) ...')
random_array = np.random.normal(size=(2 * M, N))
pure_mu = (sqrtW @ random_array).T  # (N, 2M)
pure_alphas_all = batch_mu_to_alpha(pure_mu, hbar=2).astype('complex64')  # (N, M)

########################################################################


np.save(path + f'pure_alphas_all.npy', pure_alphas_all)

###########################################################################
print("All done!")