# Covariance Mapping Design

## 목적

대규모 MPS 기반 GBS emulation을 실행하기 전에, FEM point/strain graph에서
covariance matrix로 가는 mapping을 비교 설계한다. 현재 working pipeline은
수정하지 않는다. 이 문서는 mapping 후보, 물리적 의미, 진단 지표를 정의하는
설계 문서이다.

현재 FEM은 직접 다루지 않고, 기존 point/line 및 strain data를 FEM output에
해당하는 upstream numerical data로 간주한다.

## 공통 입력

- point coordinate: node 위치
- line connectivity: 물리적 또는 기하학적 edge 후보
- displacement: before/after point 위치 차이
- edge strain: edge length 변화율
- node ordering: MPS 비용과 locality에 영향을 주는 mode ordering

공통 workflow:

```text
point/line data
-> displacement or strain field
-> weighted graph
-> selection-rule mask
-> adjacency matrix
-> GBS graph embedding
-> covariance matrix
-> diagnostics
```

## Selection Rule Layer

mapping으로 만든 연속 weight graph `A`에 대해, covariance 변환 전에
binary mask `S_ij`를 적용한다.

```text
A_selected = A * S
```

목적은 단순히 edge를 줄이는 것이 아니라, "어떤 물리 channel을 GBS graph에
넣을 것인가"를 명시하는 것이다.

현재 v1에서 지원할 selection rule:

- `none`: mask를 적용하지 않는 기준선
- `strain_top_quantile`: strain 크기가 큰 edge만 유지
- `material_same`: 같은 material label을 갖는 node 사이 edge만 유지
- `material_interface`: 다른 material label 사이 edge만 유지
- `region_gate`: 같은 region label 내부 edge만 유지

metadata CSV가 있으면 `node_index, material, region` column을 사용한다.
CSV가 없으면 geometry 기반 탐색용 synthetic label을 만들 수 있지만, 이 경우
결과는 물리 결론이 아니라 selection rule pipeline 검증용으로만 해석한다.

물리적 의미:
- 동일 물질 내부 coupling과 물질 경계면 coupling을 분리할 수 있다.
- 연속 displacement/strain field 위에 discrete physical layer를 올릴 수 있다.
- GBS sampling에서 강조되는 higher-order cluster가 특정 material 또는 interface와
  연결되는지 후속 분석할 수 있다.

## Mapping 1: Strain Magnitude Adjacency

정의:

```text
A_ij = |epsilon_ij|
```

여기서 `epsilon_ij`는 edge `(i, j)`의 길이 변화율이다. 현재 `new/`
pipeline의 기본 mapping에 가장 가깝다.

물리적 의미:
- 큰 strain이 걸린 edge일수록 강한 graph coupling으로 본다.
- deformation이 집중되는 bond를 GBS graph의 주요 연결로 encoding한다.
- crack, stress concentration, deformation channel 탐색에 직관적이다.

장점:
- 해석이 쉽다.
- 기존 point/line data와 바로 연결된다.
- sparse physical graph를 유지한다.

주의점:
- strain의 부호 정보를 버린다.
- compression과 tension을 구분하지 않는다.
- high-strain edge가 항상 중요한 collective mode라는 보장은 없다.

## Mapping 2: Signed Strain Split Mapping

정의:

```text
A^+_ij = max(epsilon_ij, 0)
A^-_ij = max(-epsilon_ij, 0)
```

또는 compression/tension을 별도 graph로 만들고 각각 covariance를 생성한다.

물리적 의미:
- tension과 compression을 서로 다른 물리 channel로 분리한다.
- 단순 strain magnitude보다 deformation mode의 방향성을 보존한다.
- 구조물의 늘어남/줄어듦이 서로 다른 correlation pattern을 만드는지 비교할 수 있다.

장점:
- 부호 정보 보존
- 물리 해석력이 높음
- 두 graph의 covariance/sampling 결과 비교 가능

주의점:
- GBS adjacency는 안정적 embedding을 위해 적절한 scaling과 positive
  definiteness 검사가 필요하다.
- signed matrix를 그대로 쓰기보다 split 또는 shifted encoding이 안전하다.

## Mapping 3: Geometry-Weighted Strain Mapping

정의:

```text
A_ij = |epsilon_ij| * exp(-r_ij^2 / (2 sigma^2))
```

여기서 `r_ij`는 node 간 거리, `sigma`는 length scale이다.

물리적 의미:
- strain 크기와 공간적 locality를 동시에 반영한다.
- 가까운 node 사이의 deformation coupling을 더 강하게 보고, 긴 거리 연결은 억제한다.
- 실제 continuum system에서 local interaction이 우세하다는 가정을 반영한다.

장점:
- physical locality를 명시적으로 반영
- MPS ordering과 bond-dimension 요구를 줄일 가능성
- random long-range artifact를 억제

주의점:
- `sigma` 선택이 결과에 큰 영향을 준다.
- 너무 작은 `sigma`는 graph를 과도하게 sparse하게 만들 수 있다.
- 너무 큰 `sigma`는 strain magnitude mapping과 거의 같아진다.

## Mapping 4: Spectral-Mode Filtered Mapping

정의:

strain adjacency `A`의 dominant mode 또는 low-rank structure를 분리한다.

예시:

```text
A_filtered = A - lambda_1 v_1 v_1^T
```

또는 상위 `r`개 mode만 유지한다.

물리적 의미:
- 전체적인 rigid/global deformation과 local residual deformation을 분리한다.
- dominant deformation mode가 GBS covariance를 지배하는지 확인한다.
- local anomaly, crack-like residual, localized stress pattern을 강조할 수 있다.

장점:
- classical spectral analysis와 직접 연결된다.
- global/local feature를 분리할 수 있다.
- covariance spectrum과 GBS sampling 변화 비교가 명확하다.

주의점:
- dominant mode 제거가 물리적 signal을 제거할 수도 있다.
- 음수 edge가 생기면 clipping 또는 re-normalization이 필요하다.
- filtering 기준이 ad hoc이 되지 않도록 사전 정의가 필요하다.

## Mapping 5: Degree-Normalized Physical Graph Mapping

정의:

```text
A_norm = D^{-1/2} A D^{-1/2}
```

이후 spectral radius를 `alpha < 1`로 rescale한다.

물리적 의미:
- node별 연결 수 또는 local density 차이를 보정한다.
- 특정 고차수 node가 graph embedding을 과도하게 지배하지 않도록 한다.
- geometry sampling density가 불균일할 때 비교 가능성을 높인다.

장점:
- numerical stability가 좋다.
- graph embedding 전 spectral control이 쉽다.
- 서로 다른 point set 또는 mode 수 비교에 유리하다.

주의점:
- degree 자체가 물리적으로 의미 있는 경우 이를 약화할 수 있다.
- isolated node 처리 방식을 명확히 해야 한다.
- normalization 전후의 physical interpretation이 달라질 수 있다.

## 공통 Numerical Diagnostics

### Covariance Spectrum

확인 항목:
- covariance eigenvalue distribution
- symplectic eigenvalue 또는 purity proxy
- condition number
- large/small eigenvalue outlier

목적:
- embedding이 numerical instability를 만들지 않는지 확인
- 특정 mapping이 covariance를 과도하게 ill-conditioned하게 만드는지 평가

### Mean Photon Number

확인 항목:
- total mean photon number
- mode별 mean photon proxy
- squeezing parameter distribution

목적:
- mapping 간 GBS resource scale 비교
- photon number 증가가 physical signal 증가인지 단순 scaling 효과인지 구분

### Cutoff Saturation

확인 항목:
- sampled photon count가 `d-1` 또는 `dd-1`에 닿는 비율
- mode별 max photon count
- total photon histogram tail

목적:
- MPS cutoff가 충분한지 확인
- `d`, `dd` convergence 필요 여부 판단

### MPS Bond-Dimension Proxy

확인 항목:
- `First_decomposition` fidelity profile
- retained Schmidt values 개수
- bond stress profile
- covariance block norm across graph ordering

목적:
- mapping이 MPS emulation에 얼마나 어려운지 사전 평가
- ordering이 entanglement/correlation locality를 개선하는지 확인

### k-Subgraph Statistics

확인 항목:
- sampled high-occupancy node set
- k-node co-occurrence frequency
- triangle/path/star motif activation
- adjacency/covariance에서 높은 weight를 갖는 subgraph와 sample pattern 비교

목적:
- classical `k <= 2` correlation을 넘어서는 higher-order structure 탐색
- GBS sampling이 graph motif 또는 physical cluster를 강조하는지 평가

## 권장 비교 순서

1. 현재 baseline인 strain magnitude mapping을 고정한다.
2. degree normalization 유무를 비교한다.
3. geometry weighting의 `sigma` sweep을 수행한다.
4. signed split mapping으로 tension/compression 차이를 본다.
5. spectral filtering으로 global/local mode를 분리한다.
6. 각 mapping에 대해 covariance diagnostics를 먼저 수행한다.
7. cutoff와 MPS proxy가 양호한 mapping만 MPS sampling으로 넘긴다.

## 현재 단계에서의 원칙

- 큰 MPS run 전에 covariance-level diagnostics를 먼저 수행한다.
- mapping 비교 시 photon scale을 맞추거나 별도로 기록한다.
- 물리적 해석은 mapping 정의와 분리해서 작성한다.
- 좋은 figure보다 먼저 reproducible parameter record를 확보한다.
