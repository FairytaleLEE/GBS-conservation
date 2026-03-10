import strawberryfields as sf
from strawberryfields.backends.gaussianbackend.gaussiancircuit import GaussianModes
from strawberryfields.backends.bosonicbackend.bosoniccircuit import BosonicModes
from strawberryfields.backends.bosonicbackend.ops import chop_in_blocks_multi, chop_in_blocks_vector_multi
import thewalrus.symplectic as symp
import thewalrus.decompositions as decomps
import numpy as np
from matplotlib import pyplot as plt
import pickle 
from strawberryfields.ops import Sgate, Rgate, BSgate, Gaussian
import math
import os

def r_to_dB(r):
    """Convert squeezing to dB units
    """
    return -10*np.log10(np.exp(-2*r))

def dB_to_r(dB):
    """Convert from dB squeezing to squeezing value
    """
    return -np.log(10**(-dB/10))/2

def build_1D_cluster(nmodes, N, r, out = False):
    """Builds the 2D cluster

    Args:
        nmodes (int): total number of modes, should be an even number.
        N (int): large delay, typically 8
        out (bool): print overview of the circuit building process

    Returns:
        circuit (GaussianModes): object from strawberryfields.backends.gaussianbackend.gaussiancircuit that tracks multimode covs and means. 
    """
    
    circuit = GaussianModes(num_subsystems = nmodes)
    phi = np.pi/2
    theta = np.pi/4
    
    #Prepare pairs of squeezed modes, one in x, one in p
    for i in circuit.get_modes():
        circuit.squeeze(r, 0, i)
        if i%2:
            circuit.phase_shift(phi, i)
            if out:
                print(f'Phase rotation on mode {i}')
    
    #Beamsplitters to create EPR pairs
    for i in circuit.get_modes():
        if i < int(nmodes/2):
            circuit.beamsplitter(theta, 0, 2*i, 2*i+1)
            if out:
                print(f'BS on mode {2*i}, {2*i+1}')
    
    
    #Beamsplitter with delay of 1 to create 1D cluster
    for i in circuit.get_modes():
        if i < int(nmodes/2) - 1:
            circuit.beamsplitter(theta, 0, 2*i+1, 2*i+2)
            if out:
                print(f'BS on mode {2*i+1}, {2*i+2}')                    
      
   
    return circuit


def build_4row_cluster(nmodes, r, theta, out=False):
    assert nmodes % 4 == 0, "nmodes must be a multiple of 4"
    ncols = nmodes // 4
    phi = np.pi/2

    circuit = GaussianModes(num_subsystems=nmodes)

    # 1) 对第 0、1 行做 squeeze + phase
    for col in range(ncols):
        for row in (2, 3):
            mode = col*4 + row
            circuit.squeeze(r, 0, mode)
            if row == 3:
                circuit.phase_shift(phi, mode)
            if out:
                print(f"squeeze {'+ phase' if row==1 else ''} on mode {mode}")

        # 2) 在每列的 0↔1 行 内部做 BS，生成 EPR 对
    for col in range(ncols):
        m0 = col*4 + 2
        m1 = col*4 + 3
        circuit.beamsplitter(np.pi/4, 0, m0, m1)
        if out:
            print(f"BS on column {col}, modes ({m0},{m1})")

        # 2) 在每列的 0↔1 行 内部做 BS，生成 EPR 对
    for col in range(ncols-1):
        m0 = col*4 + 3
        m1 = col*4 + 6
        circuit.beamsplitter(np.pi/4, 0, m0, m1)
        if out:
            print(f"BS on column {col}, modes ({m0},{m1})")

    # 3) 留下第 2、3 行为真空，无操作

    # 4) 在每列上做跨行 BS：0↔2, 1↔3
    for col in range(ncols):
        m0 = col*4 + 0
        m2 = col*4 + 2
        circuit.beamsplitter(theta, 0, m0, m2)
        if out:
            print(f"BS on column {col}, modes ({m0},{m2})")

        m1 = col*4 + 1
        m3 = col*4 + 3
        circuit.beamsplitter(theta, 0, m1, m3)
        if out:
            print(f"BS on column {col}, modes ({m1},{m3})")

    return circuit




def build_2D_cluster(nmodes, N, r, out = False):
    """Builds the 2D cluster

    Args:
        nmodes (int): total number of modes, should be an even number.
        N (int): large delay, typically 8
        out (bool): print overview of the circuit building process

    Returns:
        circuit (GaussianModes): object from strawberryfields.backends.gaussianbackend.gaussiancircuit that tracks multimode covs and means. 
    """
    
    circuit = GaussianModes(num_subsystems = nmodes)
    phi = np.pi/2
    theta = np.pi/4
    
    #Prepare pairs of squeezed modes, one in x, one in p
    for i in circuit.get_modes():
        circuit.squeeze(r, 0, i)
        if i%2:
            circuit.phase_shift(phi, i)
            if out:
                print(f'Phase rotation on mode {i}')
    
    #Beamsplitters to create EPR pairs
    for i in circuit.get_modes():
        if i < int(nmodes/2):
            circuit.beamsplitter(theta, 0, 2*i, 2*i+1)
            if out:
                print(f'BS on mode {2*i}, {2*i+1}')
    
    
    # #Beamsplitter with delay of 1 to create 1D cluster
    for i in circuit.get_modes():
        if i < int(nmodes/2) - 1:
            circuit.beamsplitter(theta, 0, 2*i+1, 2*i+2)
            if out:
                print(f'BS on mode {2*i+1}, {2*i+2}')            
            
    
    
    # #Beamsplitter with delays of N to create 2D cluster
    for i in circuit.get_modes():
        if i < int(nmodes/2) - N:
            circuit.beamsplitter(theta, 0, 2*i+1, 2*i+2*N)
            if out:
                print(f'BS on mode {2*i+1}, {2*i+2*N}')            
    
    
   
    return circuit



def build_2D_cluster_gaussian_modes(nmodes, N, r, out=False):
    prog = sf.Program(nmodes)
    phi = np.pi / 2
    theta = np.pi / 4

    with prog.context as q:
        # Step 1: Squeezing
        for i in range(nmodes):
            Sgate(r, 0) | q[i]
            if i % 2:
                Rgate(phi) | q[i]
                if out:
                    print(f'Phase rotation on mode {i}')

        #Step 2: EPR pairs
        for i in range(int(nmodes / 2)):
            BSgate(theta, 0) | (q[2*i], q[2*i + 1])

        # Step 3: 1D cluster
        for i in range(int(nmodes / 2) - 1):
            BSgate(theta, 0) | (q[2*i + 1], q[2*i + 2])
            if out:
                print(f'BS on mode {2*i+1}, {2*i+2}')

        # Step 4: 2D cluster
        for i in range(int(nmodes / 2) - N):
            BSgate(theta, 0) | (q[2*i + 1], q[2*i + 2*N])
            if out:
                print(f'BS on mode {2*i+1}, {2*i+2*N}')

    # 运行程序，Gaussian backend
    eng = sf.Engine("gaussian")
    results = eng.run(prog)

    # 这里返回 GaussianModes 对象
    return eng.backend.circuit


def build_2D_squashed_cluster(nmodes, N, nbar, out = False):
    squashed = np.array([[1, 0], [0, 4*nbar + 1]])
    prog = sf.Program(nmodes)
    phi = np.pi / 2
    theta = np.pi / 4

    with prog.context as q:
        # Step 1: Squeezing
        for i in range(nmodes):
            Gaussian(squashed) | q[i]
            if i % 2:
                Rgate(phi) | q[i]
                if out:
                    print(f'Phase rotation on mode {i}')

        #Step 2: EPR pairs
        for i in range(int(nmodes / 2)):
            BSgate(theta, 0) | (q[2*i], q[2*i + 1])

        # Step 3: 1D cluster
        for i in range(int(nmodes / 2) - 1):
            BSgate(theta, 0) | (q[2*i + 1], q[2*i + 2])
            if out:
                print(f'BS on mode {2*i+1}, {2*i+2}')

        # Step 4: 2D cluster
        for i in range(int(nmodes / 2) - N):
            BSgate(theta, 0) | (q[2*i + 1], q[2*i + 2*N])
            if out:
                print(f'BS on mode {2*i+1}, {2*i+2*N}')

    # 运行程序，Gaussian backend
    eng = sf.Engine("gaussian")
    results = eng.run(prog)

    # 这里返回 GaussianModes 对象
    return eng.backend.circuit

def build_2D_thermal_cluster(nmodes, N, nbar, out = False):
    squashed = np.array([[2*nbar + 1, 0], [0, 2*nbar + 1]])
    prog = sf.Program(nmodes)
    phi = np.pi / 2
    theta = np.pi / 4

    with prog.context as q:
        # Step 1: Squeezing
        for i in range(nmodes):
            Gaussian(squashed) | q[i]
            if i % 2:
                Rgate(phi) | q[i]
                if out:
                    print(f'Phase rotation on mode {i}')

        #Step 2: EPR pairs
        for i in range(int(nmodes / 2)):
            BSgate(theta, 0) | (q[2*i], q[2*i + 1])

        # Step 3: 1D cluster
        for i in range(int(nmodes / 2) - 1):
            BSgate(theta, 0) | (q[2*i + 1], q[2*i + 2])
            if out:
                print(f'BS on mode {2*i+1}, {2*i+2}')

        # Step 4: 2D cluster
        for i in range(int(nmodes / 2) - N):
            BSgate(theta, 0) | (q[2*i + 1], q[2*i + 2*N])
            if out:
                print(f'BS on mode {2*i+1}, {2*i+2*N}')

    # 运行程序，Gaussian backend
    eng = sf.Engine("gaussian")
    results = eng.run(prog)

    # 这里返回 GaussianModes 对象
    return eng.backend.circuit


def copy_circuit(circuit):
    """Copy a GaussianModes object
    """
    
    nmodes = len(circuit.get_modes())
    circuit_copy = GaussianModes(nmodes)
    circuit_copy.fromscovmat(circuit.scovmat())
    circuit_copy.fromsmean(circuit.smean())
    return circuit_copy


def rotate_circuit(circuit, basis = 'x', out = False, trace_boundary = False):
    """Rotate the even modes (B) in a circuit in a particular basis
    Args:
        circuit (GaussianModes)
        basis (str): 'x', 'p', 'random' or 'pi4'
        out (bool): print circuit rotating message
        trace_boundary (bool): trace boundary modes before rotating

    Returns: 
        circuit_rot (GaussianModes): circuit with rotated B modes
    """

    if trace_boundary:
        raise ValueError('Tracing boundary not implemented in measurement stage.')
        
    #Rotate even modes in some basis
    circuit_rot = copy_circuit(circuit)
    nmodes = len(circuit_rot.get_modes())

    
    #Basis angles
    if basis == 'x':
        angs = np.repeat(0, int(nmodes/2))
    elif basis == 'p':  
        angs = np.repeat(np.pi/2,int(nmodes/2))
    elif basis == 'random':
        #Choose some random basis angles
        angs = np.random.rand(int(nmodes/2)) * np.pi
    elif basis == 'pi4':  
        angs = np.repeat(np.pi/4,int(nmodes/2))

    #Apply phase shift for measurement
    for i in circuit.get_modes():
        if i%2:
            angle = angs[int(i/2)]
            circuit_rot.phase_shift(-angle, i-1)
            if out:
                print(f'Rgate on mode {i-1} with {-angle}')

    return circuit_rot

def rotate_circuit_v2(circuit, basis = 'x', out = False, trace_boundary = False):
    """Rotate the even modes (B) in a circuit in a particular basis
    Args:
        circuit (GaussianModes)
        basis (str): 'x', 'p', 'random' or 'pi4'
        out (bool): print circuit rotating message
        trace_boundary (bool): trace boundary modes before rotating

    Returns: 
        circuit_rot (GaussianModes): circuit with rotated B modes
    """

    if trace_boundary:
        raise ValueError('Tracing boundary not implemented in measurement stage.')
        
    #Rotate even modes in some basis
    circuit_rot = copy_circuit(circuit)
    nmodes = len(circuit_rot.get_modes())

    

    #Apply phase shift for measurement
    for i in circuit.get_modes():
        if i%2:
            angle = basis[int(i/2)]
            circuit_rot.phase_shift(-angle, i-1)
            if out:
                print(f'Rgate on mode {i-1} with {-angle}')

    return circuit_rot


def modes_to_matrix_coords(modes):
    """Converts mode indices into xpxp coords in preparation for chopping
    Args:
        modes (list)
    Returns:
        mode_ind (list)
    """
    mode_ind = np.concatenate((2 * np.array(modes), 2 * np.array(modes) + 1)) #xxpp order
    mode_ind = symp.xxpp_to_xpxp(mode_ind) #Back to xpxp order
    return list(mode_ind)

def chop_system(circuit):
    """Use ops from bosonicbackend to chop the covs and means into A, and B parts. 
    To do: rewrite for gaussian backend ops for speedup, however be careful with their counterintuitive convensions
    
    Args:
        circuit (GaussianModes)
    Returns:
        sigma_A, sigma_AB, sigma_B, r_A, r_B : arrays in xpxp for chopped system
    """
    
    modes = circuit.get_modes()
    
    modes_B = modes[0::2]
    modes_B = modes_to_matrix_coords(modes_B)
    
    cov = np.array([circuit.scovmat()]) #cov in xpxp ordering
    mean = np.array([circuit.smean()]) #mean in xpxp ordering
            
    sigma_A, sigma_AB, sigma_B = chop_in_blocks_multi(cov, modes_B)
    r_A, r_B = chop_in_blocks_vector_multi(mean, modes_B)
    
    #Fix dimension issue from bosonicbackend
    sigma_A = sigma_A[0]
    sigma_AB = sigma_AB[0]
    sigma_B = sigma_B[0]

    r_A = r_A[0]
    r_B = r_B[0]

    return sigma_A, sigma_AB, sigma_B, r_A, r_B


def transfer_matrix(sigma_A, sigma_AB, sigma_B, eps = 0.0002):
    """Compute transfer matrix
    """
    num = np.shape(sigma_A)[0]
    
    #For the position eigenstate POVM
    diags = np.array([eps**2, 1.0 / eps**2])
    sigma_M = np.diag(np.array([ [eps**2, 1/eps**2 ] for i in np.arange(int(num/2))]).reshape(num))
    
    M = sigma_AB @ np.linalg.inv(sigma_B+sigma_M)
    #sigma_new = sigma_A - sigma_AB @ np.linalg.inv(sigma_B + sigma_M) @ sigma_AB.transpose()
    
    return M


def output_state(sigma_A, sigma_AB, M):
    """Obtain outpute state covmat given transfer matrix"
    """
    sigma_new = sigma_A - M @ sigma_AB.transpose()

    return sigma_new


def get_Mabs(M):
    """Get absolute value of transfer matrix M
    """
    M = symp.xpxp_to_xxpp(M)
    n = int(np.shape(M)[0]/2)
    Mx = M[0:n,0:n]
    Mp = M[n:,0:n]

    Mcomplex = Mx + 1j*Mp

    Mabs = np.abs(Mcomplex)
    return Mabs


def trace_boundary_modes(sigma_A, sigma_AB, sigma_B, r_A, r_B, N):
    """Trace the N+1 boundary modes returning new chopped covs and means
    """
    nmodes = np.shape(sigma_A)[0]

    #Delete first N+1 modes of B and last N+1 modes in A

    modes_del_B = np.arange(N+1)
    modes_del_A = np.arange(int(nmodes/2)-(N+1), int(nmodes/2))

    mode_ind_A = modes_to_matrix_coords(modes_del_A)
    mode_ind_B = modes_to_matrix_coords(modes_del_B)


    sigma_A_new = np.delete(np.delete(sigma_A, mode_ind_A, axis =0), mode_ind_A, axis = 1)
    sigma_B_new = np.delete(np.delete(sigma_B, mode_ind_B, axis =0), mode_ind_B, axis = 1)
    sigma_AB_new = np.delete(np.delete(sigma_AB, mode_ind_A, axis =0), mode_ind_B, axis = 1)

    r_A_new = np.delete(r_A, mode_ind_A, axis = 0)
    r_B_new = np.delete(r_B, mode_ind_B, axis = 0)


    return sigma_A_new, sigma_AB_new, sigma_B_new, r_A_new, r_B_new

def get_M(circuit, N, basis, trace_boundary = True):
    """Obtain the transfer matrix from the circuit
    """

    circuit_rot = rotate_circuit(circuit, basis = basis)
    
    
    sigma_A, sigma_AB, sigma_B, r_A, r_B = chop_system(circuit_rot)

    if trace_boundary:
    
        sigma_A, sigma_AB, sigma_B, _, _ = trace_boundary_modes(sigma_A, sigma_AB, sigma_B,r_A,r_B, N)
    
    M = transfer_matrix(sigma_A, sigma_AB, sigma_B)
    
    return M

def get_M_v2(circuit, N, basis, trace_boundary = True):
    """Obtain the transfer matrix from the circuit
    """

    circuit_rot = rotate_circuit_v2(circuit, basis = basis)
    
    
    sigma_A, sigma_AB, sigma_B, r_A, r_B = chop_system(circuit_rot)

    if trace_boundary:
    
        sigma_A, sigma_AB, sigma_B, _, _ = trace_boundary_modes(sigma_A, sigma_AB, sigma_B,r_A,r_B, N)
    
    M = transfer_matrix(sigma_A, sigma_AB, sigma_B)
    
    return M

def get_sigma_A_new(circuit, N, basis, trace_boundary = True):
    """Obtain the new state covmat from the circuit
    """
    circuit_rot = rotate_circuit(circuit, basis = basis)
    
    
    sigma_A, sigma_AB, sigma_B, r_A, r_B = chop_system(circuit_rot)
    
    if trace_boundary:
        sigma_A, sigma_AB, sigma_B, _ ,_  = trace_boundary_modes(sigma_A, sigma_AB, sigma_B,r_A,r_B, N)
    
    
    M = transfer_matrix(sigma_A, sigma_AB, sigma_B)

    sigma_new = output_state(sigma_A, sigma_AB, M)
    
    return sigma_new

def get_sigma_A_new_v2(circuit, N, basis, trace_boundary = True):
    """Obtain the new state covmat from the circuit
    """
    circuit_rot = rotate_circuit_v2(circuit, basis = basis)
    
    
    sigma_A, sigma_AB, sigma_B, r_A, r_B = chop_system(circuit_rot)
    
    if trace_boundary:
        sigma_A, sigma_AB, sigma_B, _ ,_  = trace_boundary_modes(sigma_A, sigma_AB, sigma_B,r_A,r_B, N)
    
    
    M = transfer_matrix(sigma_A, sigma_AB, sigma_B)

    sigma_new = output_state(sigma_A, sigma_AB, M)
    
    return sigma_new
    

#For quantum advantage analysis

def get_average_photons(rs):
    """Obtain average number of photons from a list of squeezing values, assuming pure squeezed vacuum states.
    Args: rs (array): array of squeezing values
    Returns: np.sinh(rs)**2 (array)
    """
    
    return np.sinh(rs)**2

def matrix_element_to_r(exp_rs):
    """Get r values from the x matrix elements of cov (assuming pure)
    """
    return np.log(exp_rs)/2


def decomp_circuit(nmodes, r_dB, N, basis):
    """Decompose the homodyned 2D cluster into a squeezing + passive operation on the A modes.
    This is done by finding the measurement induced covariance matrix of A. 
    Then, doing williamson decomposition on it to determine the symplectic transform that was applied. 
    The symplectic transform is then decomposed further by blochmessiah decomp.

    Args: 
        nmodes: Number of A and B modes
        r_dB: squeezing in dB
        N: large delay
        basis: measurement basis of B modes, 'x', 'p', 'random' or 'pi4' 
    Returns:
        U: (passive symplectic transform)
        D: (squeezing symplectic)
    """
    r = dB_to_r(r_dB)
    circuit = build_2D_cluster(nmodes, N, r)
    
    #Transform remaining modes according to the homodyne measurements
    sigma_A = get_sigma_A_new(circuit, N, basis, trace_boundary = 'False') #We do not trace the boundary
    
    #If we trace boundary, the williamson decomp will have thermal states at the modes connected to the boundary modes.
    
    #The symplectic transform induced by the measurements
    D_williams, S_williams = decomps.williamson(symp.xpxp_to_xxpp(sigma_A)) #Double check that the input must be in xxpp ordering
    
    #The passive, active, passive components of the measurement-induced symplectic in xxpp ordering
    U, D, V = decomps.blochmessiah(S_williams.T)
    
    return U, D

def average_photons(nmodes, D, eta):
    """Compute the average number of photons in a pure, sqz vacuum state given by symplectic D in xxpp given we have a transittivity of eta
    Args:
        nmodes (int)
        D (array): squeezing symplectic in xxpp
        eta (float): 0 < eta < 1, eta = 1 is no loss
    """
    #eta is the circuit transmittivity at each A mode (equal values).

    D = D @ D.T #Turn into sqz vacuum cov matrix
    
    exp_rs = np.diag(D)[0:int(nmodes/2)] #still in xxpp notation - x parts (antisqueezed)

    exp_rs_q = eta * exp_rs + 1 - eta 
    ph_avg_q = get_average_photons(matrix_element_to_r(exp_rs_q)) #average quantum photons
    
    sigma_q = np.diag(np.concatenate([exp_rs_q, exp_rs_q**(-1)])) #xxpp
    sigma_loss = np.diag(np.concatenate([np.zeros(int(nmodes/2)), eta * exp_rs**(-1) + 1 - eta - exp_rs_q **(-1)]))
    
    return np.sum(ph_avg_q)

def average_photons_from_circuit(nmodes, r_dB, N, basis, eta):
    """Compute the average number of photons given transmittivity of eta from the circuit starting point.
    """
    
    U, D = decomp_circuit(nmodes, r_dB, N, basis)

    navg = average_photons(nmodes, D, eta)
    return navg

#Plotting

def plot_subsystem_covmat(sigma_A, sigma_AB, sigma_B):
    fig, axes = plt.subplots(2,2,)
    
    axes[0,0].matshow(sigma_A)
    axes[0,0].set_title('sigma_A')
    axes[0,1].matshow(sigma_AB)
    axes[0,1].set_title('sigma_AB')
    
    axes[1,0].matshow(sigma_AB.transpose())
    axes[1,0].set_title('sigma_BA')
    axes[1,1].matshow(sigma_B)
    axes[1,1].set_title('sigma_B')
    fig.tight_layout()
    plt.show()
    
def M_plot(M):
    
    Mplot = np.abs(symp.xpxp_to_xxpp(M))
    plt.matshow(Mplot)
    plt.title(r'$|M(\theta)|$ in $x_1,...x_n,p_1,...,p_n$ order')
    
    return Mplot

def M_slice_plot(M, alpha = 1.0, label = ''):
    n = int(np.shape(M)[0]/2)
    Mplot = get_Mabs(M)
    
    
    plt.plot(Mplot[int(n/2),:], label = label, alpha  = alpha)
    plt.xlim([0,n])
    plt.title('Slice of M at central mode in subsystem A')
    plt.xlabel('Mode B index')
    plt.ylabel(r'$|M(\theta)|$')
    

def dB_to_avg_photon(dB):
    """
    Convert squeezing level (in dB) to average photon number.
    
    Parameters:
        dB (float): Squeezing level in dB
        
    Returns:
        float: Average photon number
    """
    r = dB / 8.686  # Convert dB to squeezing parameter r
    n_avg = math.sinh(r)**2
    return n_avg


def Measurement_based_covariance_generation(
    nmodes,
    r_dB=None,
    Loss=0.0,
    basis="pi4",
    name="squashed",
    N=8,
    save=True,
    show_plot=True,
):

    # ---------- interpret basis ----------
    angles = None
    r = dB_to_r(r_dB)
    # If user provided a numpy array-like
    if not isinstance(basis, str):
        arr = np.asarray(basis, dtype=float)
        if arr.size == 1:
            # broadcast single angle to all modes
            angles = np.full(nmodes, float(arr))
        elif arr.size == nmodes:
            angles = arr.copy()
        else:
            raise ValueError(
                f"Provided basis array has length {arr.size}, but nmodes={nmodes} was requested."
            )
    else:
        b = basis.lower()
        if b == "random":
            angles = np.random.rand(int(nmodes/2)) * np.pi
        elif b == "x":
            angles = np.repeat(0, int(nmodes/2))
        elif b == "p":
            angles = np.repeat(np.pi/2,int(nmodes/2))
        elif b == "pi4":
            angles = np.repeat(np.pi/4,int(nmodes/2))
        elif b.endswith(".npy") or os.path.isfile(basis):
            # try to load measurement angles from an npy file
            try:
                loaded = np.load(basis)
            except Exception as e:
                raise ValueError(f"Failed to load basis from '{basis}': {e}")
            loaded = np.asarray(loaded, dtype=float)
            if loaded.size == 1:
                angles = np.full(nmodes, float(loaded))
            elif loaded.size == nmodes/2:
                angles = loaded.copy()
            else:
                raise ValueError(
                    f"Loaded basis file has length {loaded.size}, but nmodes/2={nmodes/2} was requested."
                )
        else:
            # not recognized string -> allow forward compatibility by keeping string
            # and letting get_sigma_A_new handle it. We set angles=None in that case.
            angles = None

    # ---------- build cluster and compute sigma_A ----------
    # build circuit
    circuit = build_2D_cluster(nmodes, N, r)

    # call get_sigma_A_new - prefer angles if available, otherwise pass original basis
    try:
        if angles is not None:
            sigma_A = get_sigma_A_new_v2(circuit, N, angles, trace_boundary=False)
        else:
            sigma_A = get_sigma_A_new_v2(circuit, N, basis, trace_boundary=False)
    except TypeError:
        # Fallback: some versions expect exactly the 'basis' argument string
        sigma_A = get_sigma_A_new_v2(circuit, N, basis, trace_boundary=False)

    # ---------- convert and include loss ----------
    cov_matrix = (1 - Loss) * symp.xpxp_to_xxpp(sigma_A) + Loss * np.eye(nmodes)

    # ---------- plotting ----------
    if show_plot:
        plt.figure(figsize=(6, 5))
        plt.matshow(cov_matrix, fignum=0)
        plt.colorbar()
        plt.title(f"Covariance (modes={nmodes}, r_dB={r_dB}, Loss={Loss})")
        plt.tight_layout()
        plt.draw()

    # ---------- saving ----------
    saved_path = None
    if save:
        current_dir = os.getcwd()
        rootdir = os.path.join(current_dir, "data")
        os.makedirs(rootdir, exist_ok=True)
        fname = f"{name}_modes_{nmodes}_dB_{r_dB}_Loss_{Loss}_cov.npy"
        path= os.path.join(rootdir, f"{name}_modes_{nmodes}_dB_{r_dB}_Loss_{Loss}")
        saved_path = os.path.join(rootdir, fname)
        np.save(saved_path, cov_matrix)
    else:
        path = None

    if show_plot:
        # show only after saving (if requested)
        plt.show()

    return cov_matrix, path

def Measurement_based_covariance_squashed_generation(cov_matrix,
    nmodes,
    r_dB=None,
    Loss=0.0,
    basis="pi4",
    name="squashed",
    N=8,
    save=True,
    show_plot=True,
):

    # ---------- interpret basis ----------
    angles = None
    nbar=dB_to_avg_photon(r_dB)
    # If user provided a numpy array-like
    if not isinstance(basis, str):
        arr = np.asarray(basis, dtype=float)
        if arr.size == 1:
            # broadcast single angle to all modes
            angles = np.full(nmodes, float(arr))
        elif arr.size == nmodes:
            angles = arr.copy()
        else:
            raise ValueError(
                f"Provided basis array has length {arr.size}, but nmodes={nmodes} was requested."
            )
    else:
        b = basis.lower()
        if b == "random":
            angles = np.random.rand(int(nmodes/2)) * np.pi
        elif b == "x":
            angles = np.repeat(0, int(nmodes/2))
        elif b == "p":
            angles = np.repeat(np.pi/2,int(nmodes/2))
        elif b == "pi4":
            angles = np.repeat(np.pi/4,int(nmodes/2))
        elif b.endswith(".npy") or os.path.isfile(basis):
            # try to load measurement angles from an npy file
            try:
                loaded = np.load(basis)
            except Exception as e:
                raise ValueError(f"Failed to load basis from '{basis}': {e}")
            loaded = np.asarray(loaded, dtype=float)
            if loaded.size == 1:
                angles = np.full(nmodes, float(loaded))
            elif loaded.size == nmodes/2:
                angles = loaded.copy()
            else:
                raise ValueError(
                    f"Loaded basis file has length {loaded.size}, but nmodes/2={nmodes/2} was requested."
                )
        else:
            # not recognized string -> allow forward compatibility by keeping string
            # and letting get_sigma_A_new handle it. We set angles=None in that case.
            angles = None

    # ---------- build cluster and compute sigma_A ----------
    # build circuit
    circuit = circuit = build_2D_squashed_cluster(nmodes, N, nbar, out = False)

    # call get_sigma_A_new - prefer angles if available, otherwise pass original basis
    try:
        if angles is not None:
            sigma_A = get_sigma_A_new_v2(circuit, N, angles, trace_boundary=False)
        else:
            sigma_A = get_sigma_A_new_v2(circuit, N, basis, trace_boundary=False)
    except TypeError:
        # Fallback: some versions expect exactly the 'basis' argument string
        sigma_A = get_sigma_A_new_v2(circuit, N, basis, trace_boundary=False)

    # ---------- convert and include loss ----------
    cov_matrix_squashed=(1-Loss)*symp.xpxp_to_xxpp(sigma_A)+Loss*np.eye(nmodes)


    #### matching photons
    N_phton_cov= np.trace(cov_matrix - np.eye(nmodes))
    N_phton_cov_squashed= np.trace(cov_matrix_squashed - np.eye(nmodes))

    cov_matrix_squashed=cov_matrix_squashed*(N_phton_cov/N_phton_cov_squashed)+(1-N_phton_cov/N_phton_cov_squashed)*np.eye(nmodes)

    # ---------- plotting ----------
    if show_plot:
        plt.figure(figsize=(6, 5))
        plt.matshow(cov_matrix_squashed, fignum=0)
        plt.colorbar()
        plt.title(f"Covariance_squashed (modes={nmodes}, r_dB={r_dB}, Loss={Loss})")
        plt.tight_layout()
        plt.draw()

    # ---------- saving ----------
    saved_path = None
    if save:
        current_dir = os.getcwd()
        rootdir = os.path.join(current_dir, "data")
        os.makedirs(rootdir, exist_ok=True)
        fname = f"{name}_modes_{nmodes}_dB_{r_dB}_Loss_{Loss}_cov_squashed.npy"
        path= os.path.join(rootdir, f"{name}_modes_{nmodes}_dB_{r_dB}_Loss_{Loss}")
        saved_path = os.path.join(rootdir, fname)
        np.save(saved_path, cov_matrix_squashed)

    if show_plot:
        # show only after saving (if requested)
        plt.show()

    return cov_matrix_squashed, path


def Measurement_based_covariance_thermal_generation(cov_matrix,
    nmodes,
    r_dB=None,
    Loss=0.0,
    basis="pi4",
    name="squashed",
    N=8,
    save=True,
    show_plot=True,
):

    # ---------- interpret basis ----------
    angles = None
    nbar=dB_to_avg_photon(r_dB)
    # If user provided a numpy array-like
    if not isinstance(basis, str):
        arr = np.asarray(basis, dtype=float)
        if arr.size == 1:
            # broadcast single angle to all modes
            angles = np.full(nmodes, float(arr))
        elif arr.size == nmodes:
            angles = arr.copy()
        else:
            raise ValueError(
                f"Provided basis array has length {arr.size}, but nmodes={nmodes} was requested."
            )
    else:
        b = basis.lower()
        if b == "random":
            angles = np.random.rand(int(nmodes/2)) * np.pi
        elif b == "x":
            angles = np.repeat(0, int(nmodes/2))
        elif b == "p":
            angles = np.repeat(np.pi/2,int(nmodes/2))
        elif b == "pi4":
            angles = np.repeat(np.pi/4,int(nmodes/2))
        elif b.endswith(".npy") or os.path.isfile(basis):
            # try to load measurement angles from an npy file
            try:
                loaded = np.load(basis)
            except Exception as e:
                raise ValueError(f"Failed to load basis from '{basis}': {e}")
            loaded = np.asarray(loaded, dtype=float)
            if loaded.size == 1:
                angles = np.full(nmodes, float(loaded))
            elif loaded.size == nmodes/2:
                angles = loaded.copy()
            else:
                raise ValueError(
                    f"Loaded basis file has length {loaded.size}, but nmodes/2={nmodes/2} was requested."
                )
        else:
            # not recognized string -> allow forward compatibility by keeping string
            # and letting get_sigma_A_new handle it. We set angles=None in that case.
            angles = None

    # ---------- build cluster and compute sigma_A ----------
    # build circuit
    circuit = circuit = build_2D_thermal_cluster(nmodes, N, nbar, out = False)

    # call get_sigma_A_new - prefer angles if available, otherwise pass original basis
    try:
        if angles is not None:
            sigma_A = get_sigma_A_new_v2(circuit, N, angles, trace_boundary=False)
        else:
            sigma_A = get_sigma_A_new_v2(circuit, N, basis, trace_boundary=False)
    except TypeError:
        # Fallback: some versions expect exactly the 'basis' argument string
        sigma_A = get_sigma_A_new_v2(circuit, N, basis, trace_boundary=False)

    # ---------- convert and include loss ----------
    cov_matrix_thermal=(1-Loss)*symp.xpxp_to_xxpp(sigma_A)+Loss*np.eye(nmodes)


    #### matching photons
    N_phton_cov= np.trace(cov_matrix - np.eye(nmodes))
    N_phton_cov_thermal= np.trace(cov_matrix_thermal - np.eye(nmodes))

    cov_matrix_thermal=cov_matrix_thermal*(N_phton_cov/N_phton_cov_thermal)+(1-N_phton_cov/N_phton_cov_thermal)*np.eye(nmodes)

    # ---------- plotting ----------
    if show_plot:
        plt.figure(figsize=(6, 5))
        plt.matshow(cov_matrix_thermal, fignum=0)
        plt.colorbar()
        plt.title(f"Covariance_thermal (modes={nmodes}, r_dB={r_dB}, Loss={Loss})")
        plt.tight_layout()
        plt.draw()

    # ---------- saving ----------
    saved_path = None
    if save:
        current_dir = os.getcwd()
        rootdir = os.path.join(current_dir, "data")
        os.makedirs(rootdir, exist_ok=True)
        fname = f"{name}_modes_{nmodes}_dB_{r_dB}_Loss_{Loss}_cov_thermal.npy"
        path= os.path.join(rootdir, f"{name}_modes_{nmodes}_dB_{r_dB}_Loss_{Loss}")
        saved_path = os.path.join(rootdir, fname)
        np.save(saved_path, cov_matrix_thermal)

    if show_plot:
        # show only after saving (if requested)
        plt.show()

    return cov_matrix_thermal, path



