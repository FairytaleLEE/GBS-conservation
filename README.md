# TN_Sampling
A code to generate tensor network for large-scale CV systems, and can simulate results from hybrid measurement (Default is PNRD, can choose homodyne). 

## 1. Requirements
1. Python >3.9 & < 3.11   
2. Dependencies:
   - strawberryfields
   - numpy  
   - scipy  
   - matplotlib  
   - tqdm  

## 2. Features
1. **Define large-scale CV circuit**  
   - Provides an easy way to define the circuit.
   - The function `gate_to_cov()` can gnerate covarience matrix from the circuit.
   - Provides the function `draw_quantum_circuit2()` to show circuit in a visual interface.
2. **Multimode Tensor Network Decomposition**  
   - Supports decomposition of the covariance matrix for subsequent tensor network processing.  
3. **MPS (Matrix Product State) Construction**  
   - Automatically builds the MPS structure from decomposition results and saves it to your own path.  
4. **Quantum State Sampling**  
   - Provides a complete sampling workflow, corresponding to diffirent kinds of measurements (PNRD & homodyne). 
   - Provides postselection options to reduce total sampling numbers.

## 3. Functions

| Function                                                                                 | Description                                          | Parameters                                                                                                                                              |
|------------------------------------------------------------------------------------------|------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------|
| `First_decomposition(sq_cov, chi, d, path, max_dim)`                                     | Perform first-mode decomposition on the input covariance matrix and save the results. | - `sq_cov`: Input covariance matrix (2D NumPy array)<br> - `chi`: bound dimension (int), controlling the maximum rank retained<br> - `d`: Local dimension per mode (int), corresponding to cutoff photons<br> - `path`: File path to save decomposition results (string)<br> - `max_dim`: Maximum allowed dimension during decomposition (int)                                                   |
| `build_MPS(sq_cov, chi, d, path)`                                                        | Construct an MPS tensor network based on decomposition results and save it to disk. | - `sq_cov`: <br> - `chi`: <br> - `d`: <br> - `path`:                                                                             |
| `sampling_TN_post_selection(chi, path, M, N, n, post_P, iterations)`                     | Perform sampling based on tensor network and will give the output after measurement. | - `chi`: <br> - `path`: <br> - `M`: Numbers of modes (int)<br> - `N`: Total sampling numbers (int)<br> - `n`: Parallel sampling numbers in one shot(int)<br> - `post_P`: Values of post-selection<br> - `iterations`: Numbers of sampling iterations (int)                                                                       |
| `def gate_to_circuit(Qgate)`                       | Convert Qgate format to gates format for drawing. Returns a list of gates compatible with `draw_quantum_circuit`.                                   | - `Qgate`: List of gates in Qgate format, where each item is:<br>  - Single‑mode: `('Sp' or 'Sx', r_value, mode)`<br>  - Two‑mode BS: `('BS', {'theta': 'pi/6', 'phi': '0'}, (mode1, mode2))` |
| `def gate_to_cov(modes, Qgate)`                    | Convert Qgate into a Strawberry Fields program and return the 2N×2N covariance matrix.                                                              | - `modes`: Number of modes (int).<br> - `Qgate`: List of gates in `('Sp' or 'Sx' or 'BS', params, mode(s))` format.                                                                           |
| `def draw_quantum_circuit2(modes, gates, Mx=None)` | Visualize a quantum circuit with squeezing gates, phase shifts, and beamsplitters; marks homodyne/PNRD measurements at the end of each mode’s wire. | - `modes`: Number of modes (int).<br> - `gates`: List of tuples `(gate_type, params, mode or (mode1, mode2))`.<br> - `Mx`: List of mode indices to be measured by Homodyne; others use PNRD.  |

| `convert_selected_gamma_to_x(path, d, Mx, x_min=-5, x_max=5, dx=0.1)`                    | Convert selected gamma space to x coordinates and save.      | - `path`: File path to read gamma data (string)<br> - `d`: Number of modes (int)<br> - `Mx`: Number of x sampling points (int)<br> - `x_min`: Minimum x value (float, default -5)<br> - `x_max`: Maximum x value (float, default 5)<br> - `dx`: x step size (float, default 0.1)                                                                                     |
| `convert_selected_gamma_to_p(path, d, Mx, p_min=-5, p_max=5, dp=0.1)`                    | Convert selected gamma space to p coordinates and save.      | - `path`: File path to read gamma data (string)<br> - `d`: Number of modes (int)<br> - `Mx`: Number of p sampling points (int)<br> - `p_min`: Minimum p value (float, default -5)<br> - `p_max`: Maximum p value (float, default 5)<br> - `dp`: p step size (float, default 0.1)                                                                                     |
| `convert_selected_gamma_to_qtheta(path, d, Mx, theta, q_min=-5, q_max=5, dq=0.1)`        | Convert selected gamma space to qθ coordinates and save.     | - `path`: File path to read gamma data (string)<br> - `d`: Number of modes (int)<br> - `Mx`: Number of qθ sampling points (int)<br> - `theta`: Phase angle (float)<br> - `q_min`: Minimum qθ value (float, default -5)<br> - `q_max`: Maximum qθ value (float, default 5)<br> - `dq`: qθ step size (float, default 0.1)                                                                                |
| `plot_x_function_withpostsection2(samples, scale=np.sqrt(2*np.pi)/2*0.8)`               | Plot the x-space wavefunction from sampling results with posterior filtering. | - `samples`: Array of sampled data (NumPy array)<br> - `scale`: Plot scaling factor (float, default \(\sqrt{2\pi}/2 \times 0.8\))                                                  |
