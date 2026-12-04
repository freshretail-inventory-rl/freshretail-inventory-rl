# 수행한 작업과 성과

데이터 준비부터 `v0` 원형 시뮬레이터, `v1`/`v2` 신선식품 MDP 고도화, 플러그앤플레이 RL 레지스트리(6종 알고리즘), 공정 GBDT ML 베이스라인, MILP Hindsight Oracle, 순수 RL 구조/최적화(`hurdle_mlp` / `hurdle_q_net` + Cosine 스케줄링), 전체 일반화 캠페인 및 텔레메트리 시각화까지 구현과 검증을 완료했다.

## 진행 현황 요약

| 단계 | 수행한 내용 | 상태 |
|---|---|---|
| 데이터 분석·전처리 | 판매·품절 분석, 매장 분할, 경험적 베이즈 수요 복원, 49/70일 리플레이 | 완료 |
| 환경 설계 (`v0` → `v1` → `v2`) | `v0` 호환성 보존 + 3일 유통기한·LIFO 혼합출고·고정비·가우시안 노이즈·`promo_flag` | 완료·회귀 검증 통과 |
| 물리 모델 보정 | Oldest-first overflow 정리, 기존 행사일 lift 감쇠(`0.35`), 품절 비례배분, 구재고 위주 행사비 | 완료·단위 테스트 55개 |
| 기준선 & Oracle | `CBS`, `PerishableCBS`, `GBDT Tuned / Shelf-Aware (Black-box)`, `scipy.optimize.milp` Hindsight Oracle | 완료 |
| RL 아키텍처 & 최적화 | `(s,S)` `hurdle_mlp` / `hurdle_q_net`, `TAIL_DIM=14` 스케일·여유용량 인코더, 스케일 분해 Critic, Cosine LR/Entropy | 전체 코드·테스트 제공 |
| 최종 최적화 캠페인 | 5 seeds × 512 시나리오 (`validation`, `final`, `unseen`) + 요인 분해(`S0`→`S4`) 256개 작업 | 완료 (`4702.6s`) |
| Kev-4B 연결 | 공개 관측 입력, 41개 선택지 검증, 실패 보존 스모크 | v0 LLM 스모크/한계 분리 보관 |

## 핵심 최종 결과 (`2026-12-04` RL 최적화 캠페인)

1. **테스트·재현성**: `v0` 기존 36개 테스트 100% 보존 + `hurdle_mlp`/`hurdle_q_net`/Oracle/텔레메트리/비트 재현성 포함 **55개 테스트 통과** (`CUDA` 전용 1개 제외 CPU 54개 pass).
2. **`v2` Validation (512 scenarios, 5 seeds)**: **`RLOO-PPO`**가 **630.54 ± 5.03** (`1%-trimmed 517.38`)로 `CBS(861.69)` 대비 **+26.8%**, `GBDT Tuned(706.47)` 대비 **+10.7%**, 최강 공정 ML인 `GBDT Shelf-Aware(672.55)` 대비 **+6.2%**(시나리오 승률 **75.6%**)를 달성했다. `GRPO(641.34)`, `PPO-MC(658.26)`, `PPO-GAE(659.46)`까지 PPO 계열 4종 모두 공정 GBDT를 앞섰으며, `Double DQN`도 `849.92 → 700.07(−17.6%)`로 크게 도약했다.
3. **미래 기간(`Final`) 및 신규 매장(`Unseen`) 1위 석권**: `78~91일` 미래(`RLOO-PPO 714.34` vs `GBDT SA 733.38`, **+2.6%**) 및 신규 매장(`RLOO-PPO 715.90` vs `GBDT SA 744.23`, **+3.8%**, 승률 **68.2%**)에서 모두 1위를 기록했다. `v1` 역시 Validation(`665.51`), Final(`745.40`), Unseen(`746.41`) 전 구간 RL 1위, `v0` Unseen에서도 `GRPO(432.51)`가 GBDT(`433.75`)를 추월했다.
4. **단계별 텔레메트리 & 행동 메커니즘**: `fig1`~`fig6` 그래프를 통해 Cosine `approx_kl→0.001~0.002` 및 `clip_fraction→1~2%` 안착, Critic `EV=0.75`, 임박 재고 조건부 `promo_flag` 정밀 타격(`131x~556x`) 및 클리핑 유무(`PPO` vs `A2C`) 차이를 정량 확인했다.
