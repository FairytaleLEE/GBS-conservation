# Covariance Mapping Benchmark Checklist

## 목적

FEM point/strain graph에서 covariance matrix로 가는 mapping 후보를 같은
기준으로 비교한다. 이 checklist는 large-scale MPS 기반 GBS emulation 전에
사용한다.

## Benchmark 대상 Mapping

- [ ] Strain magnitude adjacency
- [ ] Signed strain split mapping
- [ ] Geometry-weighted strain mapping
- [ ] Spectral-mode filtered mapping
- [ ] Degree-normalized physical graph mapping

## 공통 입력 기록

- [ ] raw data path
- [ ] point sheet 이름
- [ ] before/after point configuration
- [ ] line connectivity source
- [ ] node ordering
- [ ] edge strain 정의
- [ ] isolated node 처리 방식

## Mapping Parameter 기록

- [ ] edge weight formula
- [ ] strain threshold 또는 quantile
- [ ] distance scale `sigma`
- [ ] degree normalization 여부
- [ ] spectral filtering rank 또는 제거 mode
- [ ] spectral rescaling `alpha`
- [ ] `mean_photon_per_mode`

## Selection Rule 기록

- [ ] selection rule 이름
- [ ] selection mask 적용 위치
- [ ] metadata CSV path
- [ ] metadata column: `node_index`, `material`, `region`
- [ ] synthetic metadata 사용 여부
- [ ] mask 적용 후 edge 수
- [ ] mask 적용 후 isolated node 수
- [ ] material 내부 edge와 interface edge 구분

## Graph Diagnostics

- [ ] node 수
- [ ] edge 수
- [ ] adjacency sparsity
- [ ] weighted degree min/mean/max
- [ ] spectral radius
- [ ] dominant eigenvector localization
- [ ] connected component 구조

## Covariance Diagnostics

- [ ] covariance shape
- [ ] finite value check
- [ ] covariance eigenvalue min/max
- [ ] condition number
- [ ] squeezing parameter min/mean/max
- [ ] total mean photon proxy
- [ ] mode별 mean photon proxy
- [ ] covariance heatmap 저장

## Cutoff / Sampling Risk Diagnostics

- [ ] 예상 photon scale
- [ ] 권장 `d`
- [ ] 권장 `dd`
- [ ] cutoff saturation risk
- [ ] high photon tail 예상
- [ ] `d`, `dd` sweep 필요 여부

## MPS Bond-Dimension Proxy

- [ ] bond stress profile
- [ ] covariance block norm profile
- [ ] ordering별 profile 비교
- [ ] preliminary `First_decomposition` fidelity
- [ ] retained Schmidt length profile
- [ ] 권장 `chi`
- [ ] 권장 `max_dim`

## k-Subgraph Statistics Plan

- [ ] 분석할 `k` 범위
- [ ] motif type: path / triangle / star / cluster
- [ ] sample co-occurrence definition
- [ ] graph baseline definition
- [ ] covariance baseline definition
- [ ] random or degree-matched baseline definition

## MPS 실행 전 Gate Criteria

다음을 만족할 때만 MPS sampling으로 넘긴다.

- [ ] covariance가 finite이고 shape이 올바르다.
- [ ] spectral radius와 photon scale이 기록되어 있다.
- [ ] cutoff saturation risk가 너무 높지 않다.
- [ ] preliminary fidelity가 허용 범위에 있다.
- [ ] ordering 선택 근거가 있다.
- [ ] baseline comparison plan이 있다.

## 결과 저장 규칙

- [ ] parameter JSON 저장
- [ ] covariance `.npz` 저장
- [ ] graph diagnostics table 저장
- [ ] covariance diagnostics figure 저장
- [ ] benchmark summary markdown 또는 CSV 저장
- [ ] MPS로 넘긴 경우 run metadata JSON 저장

## v1 실행 명령 Template

```bash
.venv310/bin/python -m src.simulations.covariance_benchmark \
  --point-type 1 \
  --alpha 0.7 \
  --mu 0.4 \
  --selection none,strain_top_quantile,material_same,material_interface,region_gate \
  --output results/covariance-benchmarks
```

## 비교표 Template

| mapping | alpha | photon parameter | spectrum risk | cutoff risk | MPS proxy | physical interpretability | next action |
|---|---:|---:|---|---|---|---|---|
| strain magnitude |  |  |  |  |  |  |  |
| signed split |  |  |  |  |  |  |  |
| geometry weighted |  |  |  |  |  |  |  |
| spectral filtered |  |  |  |  |  |  |  |
| degree normalized |  |  |  |  |  |  |  |
