# Figure Specification

## 일반 규칙

- 개발 단계에서는 figure를 PNG로 저장한다.
- final figure는 PNG와 PDF를 모두 저장한다.
- 읽기 쉬운 label과 일관된 color scale을 사용한다.
- diagnostic figure를 과도하게 해석하지 않는다.
- physical interpretation과 numerical diagnostic을 분리한다.

## 현재 Diagnostic Figure

Covariance:
- geometry overlay
- geometry 위의 strain adjacency
- adjacency matrix와 covariance matrix
- 주요 squeezing mode
- dominant eigenvector
- covariance structure comparison

MPS:
- sample matrix
- total photon histogram
- mode별 mean photon

## Figure 위치

현재 sandbox:
- `new/fig`

연구 output:
- `results/figures`

최종 paper figure:
- `paper/figures`
- `output/final-figures`

## Caption Template

```text
그림 X. [dataset / parameter set]에 대한 [observable].
Graph는 [point configuration]에서 [weighting rule]을 사용해 구성했다.
GBS/MPS parameter는 [d, dd, chi, N]이다.
이 figure는 [observation]을 보여준다. 해석: [careful statement].
```
