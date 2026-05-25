# Source Code Layout

검증이 끝난 안정적인 연구 코드는 `new/`에서 이곳으로 승격한다.

예정 module:

- `models/`: physical/geometry/graph model construction
- `simulations/`: covariance generation, GBS, MPS emulation
- `analysis/`: graph, covariance, sample statistics
- `plotting/`: reusable figure generation

현재 active implementation은 아직 `new/`에 있다.

- `new/gbs_covariance.py`
- `new/mps_run.py`
- `new/plot_covariance_check.py`
