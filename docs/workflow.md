# 연구 Workflow

현재 연구 pipeline은 다음과 같다.

Physical system
-> numerical model / point data
-> geometrical graph
-> adjacency matrix
-> covariance matrix
-> classical spectral analysis
-> GBS sampling / MPS emulation
-> physical interpretation
-> paper figures / manuscript

현재 제외 범위:
- FEM은 현재 구현 범위에 포함하지 않는다. 기존 point/line 데이터를
  numerical model output으로 간주한다.
- manuscript 작성은 보류한다. `paper/`는 이후 작업을 위한 placeholder이다.

현재 구현된 경로:

1. `previous/Points and Lines_quater_filtering.xlsx`에서 legacy Excel geometry를 불러온다.
2. point ordering과 strain 기반 adjacency를 생성한다.
3. 현재 `Beework.py` API를 통해 GBS covariance matrix를 생성한다.
4. 저장된 covariance에서 MPS emulation을 수행한다.
5. 진단용 figure를 `new/fig`에 저장한다.

승격 계획:
- `previous/`는 읽기 전용으로 유지한다.
- `new/`는 active migration sandbox로 사용한다.
- 안정화된 module은 `src/models`, `src/simulations`, `src/analysis`,
  `src/plotting`으로 승격한다.
