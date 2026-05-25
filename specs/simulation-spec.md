# Simulation Specification

## 현재 Simulation Target

기존 point data에서 초기 structured GBS pipeline을 재현한다.

`POINT TYPE 1 -> POINT TYPE 2 -> strain adjacency -> covariance -> MPS samples`

## 입력

- raw Excel file: `previous/Points and Lines_quater_filtering.xlsx`
- sheet:
  - `POINT TYPE 1`
  - `POINT TYPE 2`
  - `POINT TYPE 3`

## 기본 Parameter

Covariance:
- ordering: `snake`
- alpha: `0.7`
- mean photon per mode: `0.4`

MPS smoke:
- chi: `50`
- d: `6`
- dd: `8`
- samples: `1000`
- batch: `100`
- max_dim: `50000`

Previous-reference MPS target:
- chi: `200`
- d: `10`
- dd: `10`
- samples: `10000`
- batch: `1000`
- max_dim: `100000`

## 필요한 산출물

Covariance generation:
- `.npz` dataset under `new/data/data_cov`
- adjacency/covariance diagnostic figure
- summary text

MPS emulation:
- decomposition arrays
- `Gamma_*.npy`, `Lambda_*.npy`
- `samples_0.npy`
- sample matrix figure
- total photon histogram
- mean-by-mode figure
- summary text

## Convergence Check

- `d`: `6 -> 8 -> 10` 순서로 증가시킨다.
- `chi`: `50 -> 100 -> 200` 순서로 증가시킨다.
- samples: `1000 -> 5000 -> 10000` 순서로 증가시킨다.
- mode별 decomposition fidelity를 추적한다.
- total photon distribution 안정성을 추적한다.
- mode별 mean photon 안정성을 추적한다.

## 예상 Bottleneck

- MPS build의 hafnian 관련 tensor construction
- `chi`와 `d`에 따른 memory scaling
- 큰 `N`과 `dd`에서의 sampling cost
