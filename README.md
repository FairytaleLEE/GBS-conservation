# TN_Sampling
A code to generate tensor network for large-scale CV systems, and can simulate hybrid measurement. 

## 1. Requirements
1. Python 3.8 or higher  
2. Dependencies (install via `pip install -r requirements.txt`):  
   - numpy  
   - scipy  
   - matplotlib  
   - tqdm  
   - (Add any other custom dependencies here)

## 2. Features
1. **Multimode Tensor Network Decomposition**  
   - Supports first-mode decomposition of the covariance matrix for subsequent tensor network processing.  
2. **MPS (Matrix Product State) Construction**  
   - Automatically builds the MPS structure from decomposition results and saves it to a specified path.  
3. **Quantum State Sampling and Posterior Filtering**  
   - Provides a complete sampling workflow, including converting from gamma space to x, p, and qθ spaces, and sampling based on posterior probabilities.

## 3. Functions

| Function                                                                                 | Description                                          | Parameters                                                                                                                                              |
|------------------------------------------------------------------------------------------|------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------|
| `First_decomposition(sq_cov, chi, d, path, max_dim)`                                     | Perform first-mode decomposition on the input covariance matrix and save the results. | - `sq_cov`: Input covariance matrix (2D NumPy array)  
<br> - `chi`: Truncation dimension (int) controlling the maximum rank retained  
<br> - `d`: Local dimension per mode (int)  
<br> - `path`: File path to save decomposition results (string)  
<br> - `max_dim`: Maximum allowed dimension during decomposition (int)                                                   |
| `build_MPS(sq_cov, chi, d, path)`                                                        | Construct an MPS tensor network based on decomposition results and save it to disk. | - `sq_cov`: Input covariance matrix (2D NumPy array)  
<br> - `chi`: Truncation dimension (int)  
<br> - `d`: Local dimension per mode (int)  
<br> - `path`: Directory path to save MPS tensor files (string)                                                                            |
| `convert_selected_gamma_to_x(path, d, Mx, x_min=-5, x_max=5, dx=0.1)`                    | Convert selected gamma space to x coordinates and save.      | - `path`: File path to read gamma data (string)  
<br> - `d`: Number of modes (int)  
<br> - `Mx`: Number of x sampling points (int)  
<br> - `x_min`: Minimum x value (float, default -5)  
<br> - `x_max`: Maximum x value (float, default 5)  
<br> - `dx`: x step size (float, default 0.1)                                                                                     |
| `convert_selected_gamma_to_p(path, d, Mx, p_min=-5, p_max=5, dp=0.1)`                    | Convert selected gamma space to p coordinates and save.      | - `path`: File path to read gamma data (string)  
<br> - `d`: Number of modes (int)  
<br> - `Mx`: Number of p sampling points (int)  
<br> - `p_min`: Minimum p value (float, default -5)  
<br> - `p_max`: Maximum p value (float, default 5)  
<br> - `dp`: p step size (float, default 0.1)                                                                                     |
| `convert_selected_gamma_to_qtheta(path, d, Mx, theta, q_min=-5, q_max=5, dq=0.1)`        | Convert selected gamma space to qθ coordinates and save.     | - `path`: File path to read gamma data (string)  
<br> - `d`: Number of modes (int)  
<br> - `Mx`: Number of qθ sampling points (int)  
<br> - `theta`: Phase angle (float)  
<br> - `q_min`: Minimum qθ value (float, default -5)  
<br> - `q_max`: Maximum qθ value (float, default 5)  
<br> - `dq`: qθ step size (float, default 0.1)                                                                                |
| `sampling_TN_post_selection(chi, path, M, N, n, post_P, iterations)`                     | Perform sampling based on tensor network posterior probabilities. | - `chi`: Truncation dimension (int)  
<br> - `path`: Directory path containing MPS tensors (string)  
<br> - `M`: Number of x sampling points (int)  
<br> - `N`: Number of p sampling points (int)  
<br> - `n`: Number of modes (int)  
<br> - `post_P`: Posterior probability threshold or matrix (float or array)  
<br> - `iterations`: Number of sampling iterations (int)                                                                       |
| `plot_x_function_withpostsection2(samples, scale=np.sqrt(2*np.pi)/2*0.8)`               | Plot the x-space wavefunction from sampling results with posterior filtering. | - `samples`: Array of sampled data (NumPy array)  
<br> - `scale`: Plot scaling factor (float, default \(\sqrt{2\pi}/2 \times 0.8\))                                                  |
