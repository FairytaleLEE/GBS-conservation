# 연구 아이디어

## 제목

Structured Gaussian Boson Sampling for Physically Motivated Graph Problems

## 동기

많은 실제 물리 시스템은 자연스럽게 graph structure를 생성한다.

예시는 다음과 같다.
- FEM deformation meshes
- strain-induced connectivity
- crack formation networks
- molecular interaction graphs

이 프로젝트는 random graph benchmark 대신 물리적으로 해석 가능한 graph
encoding을 연구한다.

## 핵심 질문

구조적 Gaussian Boson Sampling이 classical covariance analysis를 넘어서는
물리적으로 의미 있는 higher-order correlation을 드러낼 수 있는가?

## 현재 작업 범위

현재 프로젝트는 기존 point/line data에서 시작한다. FEM generation은 보류하고
upstream input으로 취급한다.

현재 workflow:

Real system
-> point/line geometry
-> geometrical graph
-> adjacency matrix
-> covariance matrix
-> GBS sampling / MPS emulation
-> physical interpretation

## Classical Regime

`k <= 2`:
- pairwise correlations
- covariance matrix analysis
- spectral decomposition

## Quantum-Inspired Regime

`k > 2`:
- higher-order correlations
- loop structures
- hafnian-based sampling
- MPS emulation cost

## 수치적 목표

- structured graph에서 covariance matrix를 생성한다.
- GBS sampling을 classical graph/covariance baseline과 비교한다.
- loop-cluster statistics를 분석한다.
- subgraph size `k`에 따른 scaling을 연구한다.
- MPS emulation cost를 benchmark한다.

## 장기 비전

- hardware-efficient GBS embedding
- AI-assisted graph optimization
- experimental validation
- real-world structured quantum sampling application
