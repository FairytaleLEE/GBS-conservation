# 연구 재현성 Checklist

## Data

- [ ] raw data path를 기록했다.
- [ ] processed data path를 기록했다.
- [ ] coordinate ordering을 문서화했다.
- [ ] unit 또는 coordinate scale을 문서화했다.
- [ ] filtering 또는 thresholding을 문서화했다.

## Graph Construction

- [ ] node 정의를 고정했다.
- [ ] edge 정의를 고정했다.
- [ ] adjacency weighting rule을 문서화했다.
- [ ] spectral rescaling parameter를 기록했다.
- [ ] isolated node 처리 방식을 확인했다.

## Covariance Generation

- [ ] GBS embedding parameter를 기록했다.
- [ ] covariance shape을 확인했다.
- [ ] finite value 여부를 확인했다.
- [ ] squeezing statistics를 기록했다.
- [ ] diagnostic covariance plot을 저장했다.

## MPS / Sampling

- [ ] `d`, `dd`, `chi`, `max_dim`, sample count를 기록했다.
- [ ] decomposition fidelity profile을 기록했다.
- [ ] MPS tensor output path를 기록했다.
- [ ] sample matrix를 저장했다.
- [ ] sampling diagnostic figure를 저장했다.

## Interpretation

- [ ] classical spectral baseline을 계산했다.
- [ ] pairwise/covariance observable을 계산했다.
- [ ] higher-order/sample observable을 계산했다.
- [ ] physical interpretation과 speculation을 분리했다.
