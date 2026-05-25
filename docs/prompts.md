# 재사용 가능한 Codex Prompt

## 1. 시뮬레이션 계획 Prompt

목표:
현재 theory description을 바탕으로 simulation plan을 만든다.

요구사항:
- 물리적 가정을 식별한다.
- 입력 parameter를 정의한다.
- observable을 정의한다.
- convergence test를 제안한다.
- 예상 figure를 제안한다.
- classical regime과 quantum regime을 구분한다.

제약:
- 아직 코드는 생성하지 않는다.
- 물리적 타당성에 집중한다.
- numerical bottleneck을 명시한다.

출력:
- simulation workflow
- 필요한 module
- validation strategy
- figure plan

## 2. 코드 생성 Prompt

목표:
`specs/simulation-spec.md`를 바탕으로 modular simulation code를 생성한다.

요구사항:
- model, simulation, analysis, plotting을 분리한다.
- docstring을 추가한다.
- 재현 가능한 parameter log를 저장한다.
- sanity check를 포함한다.

제약:
- monolithic notebook을 피한다.
- 재사용 가능한 function을 우선한다.
- numerical stability를 고려한다.

출력:
- file list
- dependency list
- 생성된 script
- 예시 실행 command

## 3. Figure 생성 Prompt

목표:
publication-quality figure를 생성한다.

요구사항:
- 일관된 style을 사용한다.
- unit과 label을 포함한다.
- PNG와 PDF를 모두 저장한다.
- `specs/figure-spec.md`를 따른다.

제약:
- label이 겹치지 않게 한다.
- color scale이 서로 모순되지 않게 한다.
- grayscale에서도 읽을 수 있어야 한다.

출력:
- figure path
- caption 제안
- 가능한 interpretation

## 4. 논문 초안 Prompt

목표:
생성된 결과를 바탕으로 paper-style draft를 작성한다.

요구사항:
- `context/paper-brief.md`를 따른다.
- observation과 interpretation을 구분한다.
- 과도한 claim을 피한다.
- 간결한 academic tone을 사용한다.

제약:
- 설명되지 않은 physics를 invent하지 않는다.
- assumption을 명시한다.
- speculative interpretation은 별도로 표시한다.

출력:
- draft section
- 제안 figure
- 부족한 정보 목록
