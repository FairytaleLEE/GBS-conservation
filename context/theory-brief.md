# Theory Brief

## 물리 객체

현재 물리 입력은 point coordinate와 line connectivity로 표현된다. 이는 실험,
FEM, 또는 preprocessing에서 생성된 structured geometry로 해석한다.

## Graph Encoding

현재 encoding은 point configuration 사이의 displacement/strain을 사용해
adjacency matrix를 만든다. 초기 재현 case는 다음을 사용한다.

- before geometry: `POINT TYPE 1`
- after geometry: `POINT TYPE 2`
- node ordering: `snake`
- spectral rescaling: `alpha = 0.7`
- GBS embedding mean photon parameter: `mean_photon_per_mode = 0.4`

## Covariance Model

adjacency matrix는 Strawberry Fields graph embedding과 현재 `Beework.py`
covariance builder를 사용해 Gaussian Boson Sampling representation으로
embedding된다.

다시 검토해야 할 가정:
- strain magnitude가 최선의 edge weight인지 여부
- degree normalization이 의도한 물리적 의미를 보존하는지 여부
- spectral rescaling을 global fixed value로 둘지 sweep할지 여부
- covariance correlation이 physical stress 또는 deformation feature와
  명확하게 대응되는지 여부

## Sampling Model

MPS emulation은 GBS sampling을 위한 tractable approximation/simulation
경로로 사용한다. 중요한 numerical parameter는 다음과 같다.

- `d`: MPS physical Fock cutoff
- `dd`: sampling cutoff
- `chi`: MPS bond dimension
- `max_dim`: intermediate decomposition limit
- `N`: sample 수
- `batch`: sampling batch size

현재 MPS path는 convergence가 확인되기 전까지 emulation benchmark로 취급한다.
