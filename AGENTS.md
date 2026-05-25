# 연구 에이전트 지침

이 저장소는 물리적으로 동기화된 그래프에 대한 구조적 Gaussian Boson
Sampling(GBS)을 다루는 시뮬레이션 기반 물리 연구 프로젝트이다.

현재 범위:
- 기존 point/line 데이터를 물리 기하 입력으로 사용한다.
- 아직 FEM workflow는 추가하지 않는다.
- 아직 manuscript 또는 LaTeX section은 작성하지 않는다.
- `previous/`는 읽기 전용 legacy reference로 유지한다.
- 생성된 연구 코드는 안정화 전에는 `new/`에 두고, 안정화 후 `src/`로
  승격한다.

주요 workflow:

Physical system
-> geometry / graph construction
-> adjacency matrix
-> covariance matrix
-> classical spectral analysis
-> GBS sampling / MPS emulation
-> physical interpretation
-> figures

코드 작성 기준:
- 거대한 notebook보다 재사용 가능한 Python module을 우선한다.
- 의미 있는 실행마다 parameter와 output 위치를 저장한다.
- model construction, simulation, analysis, plotting을 분리한다.
- parameter를 키우기 전 작은 smoke run을 먼저 수행한다.
- 명시적 지시 없이 raw data를 삭제하거나 이동하지 않는다.
