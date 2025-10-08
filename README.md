# TN_Sampling
TN_Sampling is a Python toolkit for generating tensor networks in large-scale continuous-variable (CV) systems (more than 60 initial modes). It can simulate the outcomes of hybrid measurements (the default is photon-number-resolving detection, PNRD; homodyne detection is also supported). Applications such as Gaussian Boson Sampling (GBS), GKP states, and non-Gaussian cluster states can be easily demonstrated on a laptop and accelerated with GPUs.

For the MBGBS project: `cov_matrix, path = Measurement_based_covariance_generation(nmodes=512, r_dB=8, Loss=0.5, basis='pi4',name="MB256",save=True, show_plot=True)` is easy to be used to build covariance matrix of Measurment-based tasks. And can apply `samples=Gaussian_sampling (cov_matrix, path, d=6, chi=100, N=10000, n=1000)` to get Gaussian Boson Samples. MB64 and MB256 are two examples for 64mode-GBS and 256mode-GBS.

## 1. Requirements
## 1. Requirements
1. Python >3.9 & < 3.11   
2. Dependencies:
   - strawberryfields
   - numpy  
   - scipy  
   - matplotlib  
   - tqdm
   - cvxpy
   - joblib
   - thewalrus

## 2. Features
1. **Define large-scale CV circuit**  
   - Provides an easy way to define the circuit.
   - The function `gate_to_cov()` can gnerate covarience matrix from the circuit.
   - Provides the function `draw_quantum_circuit2()` to show circuit in a visual interface (as shown in figure).
2. **Multimode Tensor Network Decomposition**  
   - Supports decomposition of the covariance matrix `First_decomposition()` for subsequent tensor network processing.  
3. **MPS (Matrix Product State) Construction**  
   - `build_MPS()` can build the tensor network structure from decomposition results and saves it to your own path.  
4. **Quantum State Sampling**  
   - Provides a complete sampling workflow, corresponding to diffirent measurement types (PNRD & homodyne). 
   - Provides postselection options to reduce total sampling numbers.
   - `simulate_ml_tomography_r()` can plot the Wigner function after postselecting samples.
     
![Screenshot 2025-06-16 105205](https://github.com/user-attachments/assets/50f1e88f-27ca-4f01-a288-e0e5d78dc820)



## 3. Functions

| Function                                                                                 | Description                                          | Parameters                                                                                                                                              |
|------------------------------------------------------------------------------------------|------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------|
| `First_decomposition(sq_cov, chi, d, path, max_dim)`                                     | Perform first-mode decomposition on the input covariance matrix and save the results. | - `sq_cov`: Input covariance matrix (2D NumPy array)<br> - `chi`: bound dimension, controlling the maximum rank retained<br> - `d`: Local dimension per mode, corresponding to cutoff photons<br> - `path`: File path to save decomposition results <br> - `max_dim`: Maximum allowed dimension during decomposition                                                   |
| `build_MPS(sq_cov, chi, d, path)`                                                        | Construct an MPS tensor network based on decomposition results and save it to disk. | - `sq_cov`: <br> - `chi`: <br> - `d`: <br> - `path`:                                                                             |
| `sampling_TN_post_selection(chi, path, M, N, n, post_P, iterations)`                     | Perform sampling based on tensor network and will give the output after measurement. | - `chi`: <br> - `path`: <br> - `M`: Numbers of modes <br> - `N`: Total sampling numbers <br> - `n`: Parallel sampling numbers in one shot <br> - `post_P`: Values of post-selection<br> - `iterations`: Numbers of sampling iterations                                                                      |
| `gate_to_circuit(Qgate)`                       | Convert Qgate format to gates format for drawing. Returns a list of gates compatible with `draw_quantum_circuit`.                                   | - `Qgate`: List of gates in Qgate format    |
| `gate_to_cov(modes, Qgate)`                    | Convert Qgate into a Strawberry Fields program and return the 2N×2N covariance matrix.                                                              | - `modes`: Number of modes .<br> - `Qgate`: List of gates in `('Sp' or 'Sx' or 'BS', params, mode(s))` format.                                                                           |
| `draw_quantum_circuit2(modes, gates, Mx=None)` | Visualize a quantum circuit with squeezing gates, and beamsplitters; marks homodyne/PNRD measurements. | - `modes`: <br> - `gates`: <br> - `Mx`: List of mode indices to be measured by Homodyne; others use PNRD.  |
| `convert_selected_gamma_to_qtheta_r(path, d, Measure, q_min=-5, q_max=5, dq=0.1)`                                                        | Convert selected gamma in fock space to arbitrary qθ coordinates and save. | - `path`: File path to read and save gamma data<br> - `d`: Local dimension per mode <br> - `Measure`: List of angles in Gaussian measurement <br> - `q_min`: Minimum $q$ coordinate <br> - `q_max`: Maximum $q$ coordinate<br> - `dq`: Grid spacing in $q$ (default $0.1$) |
| `convert_selected_gamma_to_qtheta(path, d, Mx, theta, q_min=-5, q_max=5, dq=0.1)`        | Convert selected gamma in fock space to qθ coordinates and save.     | - `path`: File path to read and save gamma data<br> - `d`: <br> - `Mx`: <br> - `theta`: Phase angle of homodyne.<br> - `q_min`: <br> - `q_max`: <br> - `dq`: qθ step size (default 0.1)                                                                                |
| `convert_selected_gamma_to_x(path, d, Mx, x_min=-5, x_max=5, dx=0.1)`                    | Convert selected gamma space to x coordinates and save.      | 
| `convert_selected_gamma_to_p(path, d, Mx, p_min=-5, p_max=5, dp=0.1)`                    | Convert selected gamma space to p coordinates and save.      | 
| `plot_x_function_withpostsection(samples)`               | Plot wavefunction from sampling results (-5 to 5). | - `samples`: Array of sampled data                |
| `plot_x_function_withpostsection_r(samples,length=5)`               | Plot wavefunction from sampling results (-length to length). | 
| `plot_x_function_withpostsection2(samples, scale=np.sqrt(2*np.pi))`               | Plot wavefunction from sampling results. | - `samples`: Array of sampled data <br> - `scale`: Plot scaling factor of Pauli measurement                                              |
| `simulate_ml_tomography_r(path, path_copy, d, chi, M, N, n, Measure, post_P, q_min=-5, q_max=5, dq=0.1, N_angles=12, steps=50)` | Perform ML‐based quantum homodyne tomography, then reconstruct the density matrix and plot Wigner function. | - `path`: Directory containing original `Gamma_*.npy` files<br> - `path_copy`: Working‐copy directory for resetting and converting `Gamma` files<br> - `d`: <br> - `chi`:<br> - `M`: Number of modes<br> - `N`: Total sampling numbers <br> - `n`: Parallel sampling numbers in one shot<br> - `Measure`: List of specifying fixed mode measurements, e.g. `[(1, {'theta': '0'})]` (list)<br> - `post_P`: Post‐selection pattern array <br> - `q_min`, `q_max`: Range of quadrature grid <br> - `dq`: Step size for quadrature grid <br> - `N_angles`: Number of homodyne angles uniformly from 0 to π <br> - `steps`: Number of ML iterations
