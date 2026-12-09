# HTML 판 슬라이드별 근거와 재디자인 검토 내역

HTML 판(`freshretail_inventory_rl.html`, 30장)의 각 슬라이드가 참조한 문서·코드·실험 결과다. 쪽 번호는 HTML 판 기준이다. 코드 링크의 줄 번호는 `origin/main` 683dc97(PR #12 병합) 기준이다.

## 슬라이드별 근거

### 01. 표지

- 문서
  - [`README.md#L210-L218`](../../README.md#L210-L218): '## 팀원' 절의 '너굴맨 · 3명'과 학번 포함 세 명의 이름(L216-L218)
  - [`README.md#L184`](../../README.md#L184): '### 배포 모델 평가' 절의 최종 모델 90개 = 알고리즘 6종 × 프리셋 3개 × 학습 시드 5개, release final-models-20261208
  - [`README.md#L5-L7`](../../README.md#L5-L7): 부제 주제(실제 판매·품절 데이터, 발주 · promo_flag 판촉 제어)와 '강화학습개론 팀 프로젝트'
- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): GitHub 링크에 사용한 REPO_URL
- 초안
  - [`docs/report/build_deck.py#L37-L60`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L37-L60): TEAM_NAME 너굴맨과 TEAM_MEMBERS 학번·이름 20211021 노승혁, 20230741 박광웅, 120260607 신대니
  - [`docs/report/build_deck.py#L382-L401`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L382-L401): title_slide 함수(kicker '강화학습개론 팀 프로젝트', 제목, 부제, '너굴맨 · 팀원 3명', GitHub 박스 '코드 · README 실행 방법 · 학습된 모델 90개(Release)')
- 외부 자료
  - [github.com/freshretail-inventory-rl/freshretail-inventory-rl](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl): 슬라이드의 GitHub 링크

### 02. 목차

- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): CHAPTERS(7개 장 이름)와 APPENDIX '팀원 기여 · 공개 자료'; agenda() 함수의 장 목록과 쪽 범위 출력; BUILDERS 순서(index 1의 목차가 2쪽); 장 번호에서 계산한 쪽 범위 3, 4-6, 7-8, 9-11, 12-13, 14-24, 25, 26-27

### 03. 프로젝트 목표: 14일 재고 총비용 최소화

- 문서
  - [`README.md#L19-L27`](../../README.md#L19-L27): '## 프로젝트 주제와 목표' 절: 발주량·promo_flag 결정, 14일 총비용 = 보유·품절·폐기·고정 발주·용량 초과·판촉비 합(L21), FreshRetailNet-50K 복원 수요(L23), 2일 뒤 입고, v1·v2의 3일 유통기한, 순차 의사결정, GBDT Shelf-Aware predict-then-optimize(L27)
  - [`docs/environment.md#L13-L14`](../../docs/environment.md#L13-L14): '## 환경과 발주' 절: 발주량 0~40, 2일 뒤 아침 입고(lead time 2일), 14일 episode
  - [`docs/environment.md#L62-L74`](../../docs/environment.md#L62-L74): '## 비용과 reward' 절: s = 12(폐기 1단위), K = 12, v1/v2 capacity 50, reward = −c_t, γ = 1, 반환값 = −(14일 비용)
  - [`docs/environment.md#L102-L103`](../../docs/environment.md#L102-L103): 비교 정책: Hindsight Oracle(미래 수요 MILP), CBS 휴리스틱, GBDT 3종
  - [`docs/experiments.md#L22`](../../docs/experiments.md#L22): 비교 기준선 목록(Hindsight Oracle, 기본 CBS, Perishable CBS, 튜닝 휴리스틱, GBDT 3종)
- 코드
  - [`inventory_sim/config.py#L12-L14`](../../inventory_sim/config.py#L12-L14): EPISODE_DAYS = 14, LEAD_TIME = 2, MAX_ORDER = 40
  - [`inventory_sim/config.py#L244-L279`](../../inventory_sim/config.py#L244-L279): PRESET_REGISTRY v1/v2: spoilage_cost 12, fixed_order_cost 12, overflow_cost 12, shelf_life 3, capacity 50, 판촉은 v2만
- 초안
  - [`docs/report/build_deck.py#L404-L431`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L404-L431): topic_slide 함수(본문 전체)

### 04. 연구 질문과 주요 결과

- 실험 결과
  - [`docs/results/main-20261208/summary.md#L1-L14`](../../docs/results/main-20261208/summary.md#L1-L14): 연구 질문 1의 답: 테스트 매장 671.97 vs 712.12, 5.6%
  - [`docs/results/main-20261208/store_cluster_intervals.json`](../../docs/results/main-20261208/store_cluster_intervals.json): 매장 · 시드 재표집 구간 [−52.9, −27.9]
  - [`docs/results/main-20261208/ablation_ladder.json`](../../docs/results/main-20261208/ablation_ladder.json): 연구 질문 2: 환경 요소별 차이
  - [`docs/results/main-20261208/all_trials.csv`](../../docs/results/main-20261208/all_trials.csv): v0 0.8% · v1 3.3% · v2 5.6%, 발주 횟수 8.14 vs 9.07(order_rate × 14)
  - [`docs/results/main-20261208/extra_seeds_v2_trials.csv`](../../docs/results/main-20261208/extra_seeds_v2_trials.csv): 학습 시드 15개 결과
  - [`docs/results/main-20261208/budget_1500_trials.csv`](../../docs/results/main-20261208/budget_1500_trials.csv): 수집 1500회 결과

### 05. 공개 판매 기록 기반 재고 시뮬레이터 자체 구축

- 문서
  - [`README.md#L21-L25`](../../README.md#L21-L25): Gymnasium 재고 시뮬레이터 직접 구현, 데이터셋 페이지·train.parquet·eval.parquet 링크, 두 원본 파일 결합 후 매장·날짜 재분할
  - [`docs/data.md#L14`](../../docs/data.md#L14): 898개 매장, series 50,000개(= 5만 개)
  - [`docs/data.md#L44-L49`](../../docs/data.md#L44-L49): 마지막 fit 7일 중 전량 재고일의 인위적 품절, WAPE 0.164(1~49일)와 0.158(1~70일), 16.4% / 15.8%(×100) 표기
  - [`docs/environment.md#L110-L114`](../../docs/environment.md#L110-L114): '## 확장 프리셋': v0 기본 발주, v1 유통기한·capacity 추가, v2 promo 결정 추가
  - [`README.md#L120`](../../README.md#L120): 단위·회귀 테스트 61개, CUDA 전용 1개는 CPU에서 건너뜀
  - [`docs/training.md#L224`](../../docs/training.md#L224): tests/ 61개, CUDA 전용 1개 CPU skipped
- 코드
  - [`inventory_sim/env.py#L82-L206`](../../inventory_sim/env.py#L82-L206): class InventoryEnv(gym.Env): reset(L154-L191)의 매장-SKU 시나리오 샘플링, step(L193-L206)의 하루 진행과 reward = −total_cost
  - [`inventory_sim/env.py#L212-L325`](../../inventory_sim/env.py#L212-L325): _advance_day: 입고, 발주, 판매, 폐기, 일별 비용
  - [`tests/test_inventory_ppo.py#L31-L32`](../../tests/test_inventory_ppo.py#L31-L32): CUDA 전용 테스트 1개(skipUnless cuda), CPU 재실행 'Ran 61 tests ... OK (skipped=1)', 통과 60개
  - [`inventory_sim/oracle.py#L84-L100`](../../inventory_sim/oracle.py#L84-L100): solve_episode_oracle: 미래 수요 기반 MILP 발주·promo 계획
  - [`inventory_sim/oracle.py#L446-L476`](../../inventory_sim/oracle.py#L446-L476): evaluate_hindsight_oracle의 계획 재생과 milp_gaps = 재생 비용 − MILP 목적값(L474)
- 실험 결과
  - [`docs/results/main-20261208/README.md#L267`](../../docs/results/main-20261208/README.md#L267): '### Oracle과의 차이와 비용 항목': 3 presets × 4 evaluation stages = 12개 조합의 재생 비용 − MILP 목적값
  - [`docs/results/main-20261208/validation_49_results.json#L1688-L1689`](../../docs/results/main-20261208/validation_49_results.json#L1688-L1689): validation MILP gap 쌍(L4412-L4413, L7136-L7137 포함), 12개 조합 중 3개
  - [`docs/results/main-20261208/final_unseen_70_results.json#L818-L819`](../../docs/results/main-20261208/final_unseen_70_results.json#L818-L819): final 단계 MILP gap 쌍(L2670, L4522, L6376, L8228, L10080, L11934, L13786, L15638 포함), 나머지 9개 조합
- 초안
  - [`docs/report/build_deck.py#L434-L469`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L434-L469): pipeline_slide 함수(lead, stages, checks, links, note; 쪽 참조 (9쪽)/(12쪽)은 목차 쪽 추가로 이동, 각각 s_baselines(MILP gap)와 s_split에 대응)
- 외부 자료
  - [huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K): 데이터셋 페이지와 resolve/main/data/train.parquet, eval.parquet 링크
  - [github.com/freshretail-inventory-rl/freshretail-inventory-rl](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/main/inventory_sim/env.py): InventoryEnv 구현 링크

### 06. 데이터셋: FreshRetailNet-50K 실제 판매·품절 기록

- 문서
  - [`docs/data.md#L13-L20`](../../docs/data.md#L13-L20): '## 데이터셋 개요': Dingdong, CC BY 4.0(L13); 18개 도시, 898 매장, 865 상품, 50,000 series(L14); 2024-03-28~06-25 90일 + 06-26~07-02 7일 = 97일(L15-L17); train 627/34,654, val 136/7,824, eval 135/7,522(L18); 단계별 용도(L19); 컬럼 sale_amount(정규화), hours_sale, hours_stock_status, discount, holiday_flag, activity_flag, first~third_category_id(L20)
  - [`docs/data.md#L5`](../../docs/data.md#L5): lead: Dingdong의 공개 매장-상품 일별·시간별 판매·품절 기록
  - [`docs/data.md#L33-L34`](../../docs/data.md#L33-L34): '## 전처리' step 4: 도시별 층화, 시드 42, 70% / 15% / 15%; step 5: 품절 시간 포함 행 59.8%
  - [`docs/environment.md#L87-L94`](../../docs/environment.md#L87-L94): '## 학습·검증·평가': 학습·검증 기간·학습 매장 이후 2주의 train 매장, val = 테스트 매장, eval = 신규 매장, 둘 다 최종 평가 전용
- 코드
  - [`scripts/build_processed_dataset.py#L45`](../../scripts/build_processed_dataset.py#L45): SEED = 42
  - [`scripts/build_processed_dataset.py#L71-L92`](../../scripts/build_processed_dataset.py#L71-L92): assign_stratified_store_splits: 도시별 0.70 / 0.15 / 나머지
- 초안
  - [`docs/report/build_deck.py#L472-L494`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L472-L494): data_slide 함수(lead, KPI, 컬럼, 분할 표)
- 외부 자료
  - [huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K): 데이터셋 카드(제공 기관, 라이선스)
- 저장소에 근거 파일 없음: lead 문구 '중국'(Dingdong의 국적): 저장소 파일에 근거 없음, 외부 데이터셋 카드·논문(arxiv.org/abs/2505.16319)만 근거

### 07. 전처리: 품절로 가려진 수요 복원

- 문서
  - [`docs/data.md#L30-L51`](../../docs/data.md#L30-L51): '## 전처리': train+eval 97일 panel(L30), 복원 후 반올림 ×10 스케일(L32), 1~T일 train 매장 통계(L34), first_category × weekend별 p_h, α 포함 c_h(L35-L36), Y, W(L37), μ(L38), b 사전 강도(L39), D̂ 수식(L41), 마지막 fit 7일 WAPE 기준 α·b 선택, WAPE 정의(L44), 표 12,504/0.5/1.0/0.164와 11,993/0.5/1.0/0.158(L46-L49), promo lift [1.10, 2.00] (L51)
  - [`docs/environment.md#L9`](../../docs/environment.md#L9): simulator에서 재생한 Empirical Bayes 복원 수요
  - [`docs/environment.md#L123-L125`](../../docs/environment.md#L123-L125): 카테고리 lift shrinkage와 [1.10, 2.00] clip; 판촉 배수 = lift + N(0, 0.25), [1.0, 2.50] clip(판촉의 수요 비감소); 행사·할인일 historical_promo_attenuation 0.35(35%)
- 코드
  - [`scripts/build_processed_dataset.py#L38`](../../scripts/build_processed_dataset.py#L38): SCALE_FACTOR = 10.0
  - [`scripts/build_processed_dataset.py#L94-L107`](../../scripts/build_processed_dataset.py#L94-L107): load_panel: train + eval parquet 결합
  - [`scripts/build_processed_dataset.py#L128-L196`](../../scripts/build_processed_dataset.py#L128-L196): estimate_intraday_profiles(p_h), in_stock_weights(α 포함 c_h), observed_inputs(Y, W), eb_recover(D̂)
  - [`scripts/build_inventory_replay.py#L40-L41`](../../scripts/build_inventory_replay.py#L40-L41): α grid (0, 0.5, 1)와 b grid (0.25, 0.5, 1, 2, 4)
  - [`scripts/build_inventory_replay.py#L125-L169`](../../scripts/build_inventory_replay.py#L125-L169): select_recovery_parameters / _score_parameters: WAPE 기준 α·b 선택
  - [`inventory_sim/calibration.py#L36-L98`](../../inventory_sim/calibration.py#L36-L98): fit_category_promo_lifts: prior_strength 50, min_lift 1.10, max_lift 2.00(L40-L42)
  - [`inventory_sim/config.py#L47-L50`](../../inventory_sim/config.py#L47-L50): promo_lift_std 0.25, promo_lift_clip (1.0, 2.50)
  - [`inventory_sim/config.py#L273`](../../inventory_sim/config.py#L273): v2 historical_promo_attenuation = 0.35
  - [`inventory_sim/env.py#L225-L232`](../../inventory_sim/env.py#L225-L232): _advance_day의 추가 판촉 수요 attenuation 적용
  - [`inventory_sim/dynamics.py#L84-L90`](../../inventory_sim/dynamics.py#L84-L90): raw_promo = mean_lift + promo_lift_std·z, promo_lift_clip 적용
- 초안
  - [`docs/report/build_deck.py#L497-L529`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L497-L529): preprocessing_slide 함수(단계, 수식, WAPE 표, 항목)

### 08. MDP 설계: state와 action

- 문서
  - [`docs/environment.md#L23-L36`](../../docs/environment.md#L23-L36): '## State (정책 관측)': 10행 key/shape/content/preset 표(L23-L34); v1·v2 scale features + expiring ratio + capacity ratio 파생 입력, 전 preset 14차원 tail(L36)
  - [`docs/environment.md#L42-L49`](../../docs/environment.md#L42-L49): '## Action': Discrete(41) / Discrete(82) = promo_flag × 41 + 발주량; 마지막 2일 발주 0, v1·v2 action_mask 전달, v2 promo 선택 유지; 결정 시점 v0·v1 12개, v2 14개(L47); prior_anchor hurdle policy(L49)
  - [`docs/training.md#L103`](../../docs/training.md#L103): DecisionEnv 결정 횟수 12 / 14
- 코드
  - [`inventory_sim/env.py#L127-L148`](../../inventory_sim/env.py#L127-L148): action_space Discrete(num_actions)와 Dict observation_space
  - [`inventory_sim/env.py#L208-L210`](../../inventory_sim/env.py#L208-L210): _can_order: 마지막 lead_time(2)일 발주 차단
  - [`inventory_sim/env.py#L327-L346`](../../inventory_sim/env.py#L327-L346): _observation: 공통 key 7개 + v1/v2 inventory_by_age, aux_history, action_mask
  - [`inventory_sim/config.py#L136-L140`](../../inventory_sim/config.py#L136-L140): num_actions = 41, promo 포함 시 82
  - [`inventory_sim/config.py#L164-L196`](../../inventory_sim/config.py#L164-L196): encode/decode_action(promo_flag × 41 + 발주량), valid_action_mask
  - [`inventory_sim/rl/policy.py#L30-L193`](../../inventory_sim/rl/policy.py#L30-L193): ObservationEncoder: TAIL_DIM = 14(L33, v0의 유일한 파생 블록); v1·v2는 expiring_ratio(1, L150) + capacity_ratio(1, L154) + scale_features 6개(L167-L174) 추가 후 14차원 tail(L192): 1 + 1 + 6 + 14 = 22
  - [`inventory_sim/rl/policy.py#L409-L535`](../../inventory_sim/rl/policy.py#L409-L535): HurdleGaussianActorCritic: 발주 여부 gate 후 prior_anchor 중심 이산화 Gaussian(L488-L493)
  - [`inventory_sim/rl/rollout.py#L34-L45`](../../inventory_sim/rl/rollout.py#L34-L45): DecisionEnv의 강제 행동일 통합: 결정 시점 v0·v1 12개, v2 14개
- 초안
  - [`docs/report/build_deck.py#L532-L563`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L532-L563): mdp_slide 함수(state 표, action 박스, 전체 항목)

### 09. 보상 설계 · 강화학습 정책이 줄이는 비용

- 문서
  - [`docs/environment.md#L55-L74`](../../docs/environment.md#L55-L74): '## 비용과 reward': c_t 수식(L56), 변수 정의(L59-L60), 계수 표 h1/p9/s12/K12/o12/F2/u1.2/φ0.25와 capacity 50(L62-L72), reward = −c_t, γ = 1, reward_scale 100, 품절:보유 9:1은 가정(L74)
  - [`docs/environment.md#L116-L126`](../../docs/environment.md#L116-L126): '## 확장 프리셋' 표: v0 deterministic + FIFO; v1 shelf life 3, lifo_share 0.75, 고정 발주비·capacity, noise 0.15; v2 promo lift와 promo_lifo_share 0.10
- 코드
  - [`inventory_sim/env.py#L193-L206`](../../inventory_sim/env.py#L193-L206): step: reward = −total_cost
  - [`inventory_sim/env.py#L285-L304`](../../inventory_sim/env.py#L285-L304): 일별 비용 항목: 보유, 품절, 폐기, 고정 발주, 판촉 F + u·(sold_older + φ·sold_fresh), 용량 초과
  - [`inventory_sim/config.py#L28-L29`](../../inventory_sim/config.py#L28-L29): 기본값 holding_cost 1.0, shortage_cost 9.0(v0)
  - [`inventory_sim/config.py#L244-L279`](../../inventory_sim/config.py#L244-L279): PRESET_REGISTRY v1/v2 비용, shelf_life 3, capacity 50, lifo_share 0.75, promo_lifo_share 0.10, promo_fresh_cost_share 0.25, demand_noise_std 0.15
  - [`inventory_sim/rl/advantages.py#L29-L31`](../../inventory_sim/rl/advantages.py#L29-L31): reward_scale = 100.0(1/100 스케일)
- 초안
  - [`docs/report/build_deck.py#L566-L593`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L566-L593): reward_slide 함수(lead, 수식·범례, 계수 표, 항목 4개)

### 10. RL 알고리즘 6종: advantage 추정 방식 비교

- 문서
  - [`docs/training.md#L141-L154`](../../docs/training.md#L141-L154): 6종 알고리즘 표: advantage/target, critic(Double DQN 'none (Q-network)'), 업데이트 규칙, 4/4/4/4/2 epoch와 gradient step 8회(L147-L152); 4개 단위 CRN 그룹, critic 대체 그룹 내 비교, 12(v0, v1) / 14(v2) 결정에 대한 GRPO 동일 advantage, RLOO-PPO step별 advantage(L154)
  - [`docs/training.md#L103`](../../docs/training.md#L103): 결정 시점 v0·v1 12개, v2 14개
  - [`docs/environment.md#L49`](../../docs/environment.md#L49): lead: hurdle action 분포(발주 여부 후 수량), Double DQN의 hurdle Q-network
  - [`docs/experiments.md#L117`](../../docs/experiments.md#L117): policy-gradient 5종의 hurdle_mlp 공유; A2C 변형: GAE advantage, Huber value loss, minibatch 2 epoch 재사용, importance-ratio 보정 없음
  - [`docs/training.md#L111`](../../docs/training.md#L111): lead: concave quadratic Q-network(HurdleQNetwork)
- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): s_algorithms 빌더(HTML 10쪽)
  - [`inventory_sim/rl/advantages.py#L29-L51`](../../inventory_sim/rl/advantages.py#L29-L51): GAE lam = 0.95
  - [`inventory_sim/rl/advantages.py#L54-L73`](../../inventory_sim/rl/advantages.py#L54-L73): MonteCarloReturn: reward-to-go − critic value
  - [`inventory_sim/rl/advantages.py#L76-L121`](../../inventory_sim/rl/advantages.py#L76-L121): GroupRelativeAdvantage: leave-one-out 그룹 평균을 그룹 표준편차로 나눔(L113-L118); step_level False = 에피소드 합(GRPO), True = reward-to-go(RLOO)
  - [`inventory_sim/rl/registry.py#L66-L104`](../../inventory_sim/rl/registry.py#L66-L104): estimator/updater 쌍: grpo/rloo_ppo + ppo, ppo_gae, ppo_mc, a2c = gae + reinforce(VanillaPG), dqn
  - [`inventory_sim/rl/registry.py#L183-L184`](../../inventory_sim/rl/registry.py#L183-L184): hurdle_mlp A2C 2 epoch
  - [`inventory_sim/rl/registry.py#L119-L120`](../../inventory_sim/rl/registry.py#L119-L120): arch가 hurdle_mlp일 때 Double DQN의 hurdle_q_net 사용
  - [`inventory_sim/rl/ppo.py#L116-L165`](../../inventory_sim/rl/ppo.py#L116-L165): PPO clip 0.2, 4 epoch
  - [`inventory_sim/rl/ppo.py#L261-L334`](../../inventory_sim/rl/ppo.py#L261-L334): VanillaPG: minibatch epoch, ratio·clipping 없는 log-prob × advantage loss(L324), Huber value loss smooth_l1_loss(L328-L331)
  - [`inventory_sim/rl/dqn.py#L78-L150`](../../inventory_sim/rl/dqn.py#L78-L150): HurdleQNetwork: 발주량 concave quadratic Q-head(L150)
  - [`inventory_sim/rl/dqn.py#L273-L331`](../../inventory_sim/rl/dqn.py#L273-L331): DoubleDQNTrainer: 수집당 gradient step 8회(L283), Huber TD loss(L331)
  - [`inventory_sim/rl/rollout.py#L85-L113`](../../inventory_sim/rl/rollout.py#L85-L113): GroupedBatchSampler: 시나리오 key를 group_size회 반복하고 noise 시드 공유(CRN)
- 초안
  - [`docs/report/build_deck.py#L617-L641`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L617-L641): algorithms_slide 함수(제목, lead, 6행 표, 항목 두 묶음)

### 11. 비교 정책 · Rule-based Heuristic, Supervised Learning, Oracle

- 문서
  - [`docs/environment.md#L102-L103`](../../docs/environment.md#L102-L103): Oracle MILP 계획의 simulator 재생; 기본 CBS = 최근 7일 비품절 판매 평균 × 3, 상한 40; 비교 정책 목록
  - [`docs/training.md#L88`](../../docs/training.md#L88): CappedBaseStock(multiplier=3.0, order_cap=40); 튜닝 휴리스틱은 학습 기간 시나리오에서 CBS·Perishable CBS multiplier 고정
  - [`docs/training.md#L108`](../../docs/training.md#L108): GBDT Naive tau = 0.90, 학습 기간 튜닝 GBDT Tuned, 학습 시나리오 256개 기반 Shelf-Aware fit_tuned, evaluate_hindsight_oracle
  - [`docs/experiments.md#L22-L23`](../../docs/experiments.md#L22-L23): Oracle은 엄밀한 하한이 아님(일부 재생 비용 > MILP 목적값); Shelf-Aware = 3일 τ-quantile + 1일 median 모델, τ × 최소 발주 × promo 임계값을 학습 시나리오 256개에서 선택
- 코드
  - [`inventory_sim/oracle.py#L84-L100`](../../inventory_sim/oracle.py#L84-L100): solve_episode_oracle: 사후 MILP(scipy milp, L374)
  - [`inventory_sim/oracle.py#L446-L476`](../../inventory_sim/oracle.py#L446-L476): evaluate_hindsight_oracle: milp_gaps = 재생 비용 − MILP 목적값, max/mean 기록(L549-L550)
  - [`inventory_sim/baselines.py#L29-L54`](../../inventory_sim/baselines.py#L29-L54): CappedBaseStock: multiplier 3.0 × 평균 비품절 판매, 발주 상한
  - [`inventory_sim/baselines.py#L57-L149`](../../inventory_sim/baselines.py#L57-L149): PerishableCappedBaseStock: 만료 임박 재고 반영 CBS 조정
  - [`scripts/tune_cbs.py#L1-L8`](../../scripts/tune_cbs.py#L1-L8): 튜닝 휴리스틱: 학습 기간 사례에서 고른 CBS / Perishable CBS multiplier
  - [`inventory_sim/ml_baselines.py#L107-L111`](../../inventory_sim/ml_baselines.py#L107-L111): _critical_ratio = p / (p + h) = 9 / 10 = 0.90 (GBDT Naive 90% quantile)
  - [`inventory_sim/ml_baselines.py#L278-L302`](../../inventory_sim/ml_baselines.py#L278-L302): GBDTTunedNewsvendorPolicy(학습 기간 quantile 튜닝)
  - [`inventory_sim/ml_baselines.py#L303-L420`](../../inventory_sim/ml_baselines.py#L303-L420): GBDTShelfAwarePolicy.fit_tuned: τ grid, min_batch grid, promo 임계값; 3일 quantile + 1일 median 모델(L202)
  - [`scripts/run_local_campaign.py#L778-L779`](../../scripts/run_local_campaign.py#L778-L779): --ml-tune-cases 256, --ml-min-batch-grid 1 3 5 8 12
- 실험 결과
  - [`docs/results/main-20261208/README.md#L267`](../../docs/results/main-20261208/README.md#L267): 12개 조합, 조합별 평균 gap 최댓값 0.2363, 단일 시나리오 gap 최댓값 38.0(모두 v1 unseen_val)
  - [`docs/results/main-20261208/final_unseen_70_results.json#L10080-L10081`](../../docs/results/main-20261208/final_unseen_70_results.json#L10080-L10081): max_milp_gap 38.0, mean_milp_gap 0.23633(0.2363 반올림), 12개 평균 중 최대(다른 쌍: final JSON L818, L2670, L4522, L6376, L8228, L11934, L13786, L15638; validation_49_results.json L1688, L4412, L7136)
- 초안
  - [`docs/report/build_deck.py#L596-L614`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L596-L614): baselines_slide 함수(lead, 7행 표, 항목 3개, gap 링크)
- 외부 자료
  - [github.com/freshretail-inventory-rl/freshretail-inventory-rl](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/main/docs/results/main-20261208/final_unseen_70_results.json#L10080-L10081): 슬라이드의 '재생 비용과 목적값 대조' 링크

### 12. 학습 · 검증 · 테스트 분할

- 문서
  - [`docs/environment.md#L83-L96`](../../docs/environment.md#L83-L96): 단계 표: train 627 1~49일, validation 50~56 warm-up과 57~70 평가, refit 1~70, 미래·새·테스트 매장 71~77 warm-up과 78~91 평가, eval 135, val 136(L87-L94); 학습 매장 이후 2주·eval 확인 후 정책 구조 변경, val은 최종 설계·튜닝 미사용(L96)
  - [`docs/data.md#L18`](../../docs/data.md#L18): 매장 분할 train 627, val 136, eval 135
  - [`docs/data.md#L33`](../../docs/data.md#L33): 도시별 층화 70/15/15 분할 → 627 / 136 / 135
- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): s_split 빌더(HTML 12쪽)
  - [`inventory_sim/scenarios.py#L26-L32`](../../inventory_sim/scenarios.py#L26-L32): STAGES: validation(fit 49, train, 57일), refit(fit 70, train), final/unseen/unseen_val(fit 70, train/eval/val, 78일)
  - [`scripts/run_local_campaign.py#L801-L804`](../../scripts/run_local_campaign.py#L801-L804): phase validation_49 → [validation], refit_70 → [final, unseen, unseen_val]
- 실험 결과
  - [`docs/results/main-20261208/README.md#L5`](../../docs/results/main-20261208/README.md#L5): 12월 4일: 학습 매장 이후 2주·eval 확인 후 정책 구조 변경; val은 최종 campaign 설계·튜닝 미사용
- 초안
  - [`docs/report/build_deck.py#L690-L726`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L690-L726): split_slide 함수(제목, lead, 타임라인 행 1-49 / 50-56 / 57-70일; 1-70 / 71-77 / 78-91일, 눈금 1/49/70/91일, 주석 2줄, 4행 표)

### 13. 평가 지표와 실행 환경

- 문서
  - [`docs/environment.md#L104-L105`](../../docs/environment.md#L104-L105): 주 지표 = 14일 총비용 평균; 시드 43 고정 512개 시나리오; 정책당 n = 5 시드 Welch 95% 구간, 다중비교 보정 없음; fill rate 기록
  - [`docs/training.md#L90`](../../docs/training.md#L90): 비용 차이 = RL − 비교 정책; 학습 시드 5개 Welch 구간
  - [`docs/experiments.md#L14`](../../docs/experiments.md#L14): AMD EPYC 74F3, CPU 전용, Python 3.12.3, PyTorch 2.15.0 (CPU)
  - [`docs/experiments.md#L16`](../../docs/experiments.md#L16): 선택 시드 43 기반 512개 시나리오, 시나리오·수요 noise 전 정책 공유(CRN)
  - [`docs/experiments.md#L21`](../../docs/experiments.md#L21): 학습 시드 42~46
  - [`docs/experiments.md#L195`](../../docs/experiments.md#L195): fill_rate = sold / (sold + unmet organic demand); v2 sold에 판촉 유발 판매 포함; organic 서비스 수준은 unmet 단위와 shortage 비용 기준
  - [`docs/training.md#L224`](../../docs/training.md#L224): 단위·회귀 테스트 61개
  - [`README.md#L119`](../../README.md#L119): 단위·회귀 테스트 61개(CUDA 전용 1개 skip), tests/ 내 test_ 함수 61개
- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): s_setup 빌더(HTML 13쪽)
  - [`scripts/run_local_campaign.py#L135-L147`](../../scripts/run_local_campaign.py#L135-L147): eval_seed로 1회 생성한 eval key를 전 정책에 cache 사용
  - [`scripts/run_local_campaign.py#L784-L785`](../../scripts/run_local_campaign.py#L784-L785): eval_cases 512, eval_seed 43
  - [`scripts/seed_confidence_intervals.py#L24-L29`](../../scripts/seed_confidence_intervals.py#L24-L29): Welch 구간(ttest_ind equal_var=False)
  - [`inventory_sim/baselines.py#L252`](../../inventory_sim/baselines.py#L252): fill_rate = sold / (sold + lost)
  - [`inventory_sim/env.py#L271-L276`](../../inventory_sim/env.py#L271-L276): lost_sales는 organic 수요만 집계, sold는 판촉 유발 판매 포함
  - [`requirements.txt#L1-L6`](../../requirements.txt#L1-L6): gymnasium, scikit-learn
  - [`requirements-rl.txt#L1-L3`](../../requirements-rl.txt#L1-L3): torch
- 실험 결과
  - [`docs/results/main-20261208/README.md#L25-L36`](../../docs/results/main-20261208/README.md#L25-L36): 실행 조건: EPYC 74F3 CPU 전용, Python 3.12.3 · PyTorch 2.15.0, 512 평가 시나리오(시드 43), 시드 42~46, CRN
- 초안
  - [`docs/report/build_deck.py#L729-L746`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L729-L746): setup_slide 함수(lead, 3개 band)

### 14. 공통 학습 설정과 알고리즘별 학습률

- 문서
  - [`docs/training.md#L156-L182`](../../docs/training.md#L156-L182): 750 × 64, hidden 128, minibatch 256, Adam (eps 1e-5), 8%까지 cosine (DQN 10%), entropy 0.004 → 0.0006 linear, group size 4, clip 0.2, 4 epoch, GAE λ 0.95, value weight 0.5, γ 1, reward scale 100, grad norm 1.0, replay 100,000, ε 0.5 → 0.02(앞 60%), soft update τ 0.02, gradient step 8회
  - [`docs/training.md#L184-L200`](../../docs/training.md#L184-L200): v2 validation 기준 선택, 시드 42~44, 750 collection(L188); grid lr {5e-4, 1.5e-3, 3e-3, 6e-3}, group {2, 4, 8, 16}, A2C epoch {1, 2}(L189); 경계값 1.2e-2(677.10, 712.08)와 2.5e-4(715.30, 698.77) 모두 더 높음(L190); 선택값 625.87 / 633.78 / 651.10 / 656.99 / 687.21 / 691.04(L195-L200)
  - [`docs/experiments.md#L20-L23`](../../docs/experiments.md#L20-L23): 750 collection × 64, hidden 128, minibatch 256, 8%까지 cosine (DQN 10%), entropy 0.004 → 0.0006(L20); 학습 시드 42~46(L21); 학습 시나리오 256개 GBDT 튜닝(L23)
  - [`docs/experiments.md#L194`](../../docs/experiments.md#L194): 선택 효과 항목: 최종 시드 42~46에 선택 시드 42~44 포함; RL은 v2 validation, GBDT는 학습 기간 시나리오에서 튜닝
- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): s_hparams 빌더(HTML 11쪽)
  - [`scripts/run_local_campaign.py#L770-L778`](../../scripts/run_local_campaign.py#L770-L778): 기본값: 업데이트당 64 episode, hidden 128, minibatch 256, ml-tune-cases 256
  - [`scripts/run_local_campaign.py#L508`](../../scripts/run_local_campaign.py#L508): 업데이트마다 cosine schedule 적용
  - [`inventory_sim/rl/ppo.py#L239-L258`](../../inventory_sim/rl/ppo.py#L239-L258): apply_cosine_schedule: min_lr_ratio 0.08; entropy 0.004 → 0.0006 진행도 linear
  - [`inventory_sim/rl/ppo.py#L116-L164`](../../inventory_sim/rl/ppo.py#L116-L164): PPO 기본값: clip 0.2, 4 epoch, value weight 0.5, max_grad_norm 1.0, Adam eps 1e-5
  - [`inventory_sim/rl/dqn.py#L276-L311`](../../inventory_sim/rl/dqn.py#L276-L311): DoubleDQNTrainer 기본값: buffer 100,000, gradient step 8회, reward_scale 100, γ 1, τ 0.02, ε 0.5 → 0.02, decay fraction 0.6
  - [`inventory_sim/rl/dqn.py#L376-L389`](../../inventory_sim/rl/dqn.py#L376-L389): DQN lr 10%까지 cosine(0.1 + 0.9 · cosine, L384); 업데이트 60% 동안 linear ε decay(L376, L388-L389)
  - [`inventory_sim/rl/advantages.py#L29-L31`](../../inventory_sim/rl/advantages.py#L29-L31): GAE λ 0.95, reward scale 100
- 실험 결과
  - [`docs/results/main-20261208/README.md#L38-L51`](../../docs/results/main-20261208/README.md#L38-L51): 동일 선택 표와 고정 설정, reward 배수 1/100 포함(L51)
  - [`docs/results/main-20261208/summary.md#L292-L349`](../../docs/results/main-20261208/summary.md#L292-L349): sweep 행: rloo_ppo 3e-3 g4 625.87(L334), grpo 3e-3 g4 633.78(L309), ppo_gae 6e-3 651.10(L325), ppo_mc 1.5e-3 656.99(L330), dqn 6e-3 687.21(L304), a2c 5e-4 e2 691.04(L294); 경계값 ppo_gae 1.2e-2 677.10(L329), dqn 1.2e-2 712.08(L307), a2c 2.5e-4 698.77 / 715.30(L295, L297)
  - [`docs/results/main-20261208/algo_settings.json#L1-L8`](../../docs/results/main-20261208/algo_settings.json#L1-L8): 선택된 learning rate, group size, A2C epoch
- 초안
  - [`docs/report/build_deck.py#L644-L687`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L644-L687): hparams_slide 함수(제목, lead, 공통 표, 항목 2개, 순위 표시 포함 알고리즘별 표(625.87 bold, 633.78 underline), 탐색 범위 항목, Double DQN 표)

### 15. Main table: 테스트 매장의 정책별 14일 평균 비용

- 문서
  - [`docs/training.md#L88-L90`](../../docs/training.md#L88-L90): 튜닝 휴리스틱: 학습 기간 시나리오에서 고정한 multiplier, 평가 기간별 두 정책 중 낮은 값; 절감률 = (비교 − RL) / 비교
  - [`docs/environment.md#L102`](../../docs/environment.md#L102): Hindsight Oracle의 14일 수요 MILP 계획, 보고 비용 = simulator 재생 비용
  - [`docs/experiments.md#L22`](../../docs/experiments.md#L22): Oracle은 사후 기준값이며 엄밀한 하한이 아님
- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): s_main_result 빌더(HTML 14쪽), 절감률 열을 반복하는 KPI 타일; s_v2_chart 빌더(HTML 15쪽)
  - [`scripts/tune_cbs.py#L52-L73`](../../scripts/tune_cbs.py#L52-L73): 학습 단계 사례에서 고른 multiplier의 단계별 평가
  - [`inventory_sim/oracle.py#L84`](../../inventory_sim/oracle.py#L84): solve_episode_oracle(scipy MILP, L374)
  - [`inventory_sim/oracle.py#L446-L474`](../../inventory_sim/oracle.py#L446-L474): evaluate_hindsight_oracle: 시나리오별 재생 비용
- 실험 결과
  - [`docs/results/main-20261208/summary.md#L12-L14`](../../docs/results/main-20261208/summary.md#L12-L14): v2 final 699.04 (3.72) / 732.77 (6.12) / 802.98 / 4.6%; unseen 701.03 (4.40) / 744.74 (6.60) / 811.63 / 5.9%; unseen_val 671.97 (5.46) / 712.12 (3.73) / 767.88 / 5.6%; 검산 (712.12−671.97)/712.12 = 5.64%, 33.73/732.77 = 4.60%, 43.71/744.74 = 5.87%; 튜닝 휴리스틱 802.98 / 811.63 / 767.88
  - [`docs/results/main-20261208/README.md#L124-L143`](../../docs/results/main-20261208/README.md#L124-L143): 동일 값(L139-L141); 괄호 = 학습 시드 5개 SD; 절감률 정의; 튜닝 휴리스틱 = CBS와 Perishable CBS 중 낮은 비용(L143)
  - [`docs/results/main-20261208/README.md#L3-L5`](../../docs/results/main-20261208/README.md#L3-L5): 4.6% / 5.9% / 5.6%; val은 최종 설계·튜닝 미사용
  - [`docs/results/main-20261208/cbs_tuned.json`](../../docs/results/main-20261208/cbs_tuned.json): 튜닝된 CBS multiplier와 비용; 튜닝 휴리스틱(학습 구간 튜닝 CBS 두 종 중 낮은 비용) v0 456.83 · v1 808.03 · v2 767.88
  - [`docs/results/main-20261208/summary.md#L153-L196`](../../docs/results/main-20261208/summary.md#L153-L196): 막대: Oracle 350.73 / 369.41 / 371.05(L196, L166, L181), RLOO-PPO 671.97 / 699.04 / 701.03, GRPO 675.75 / 709.04 / 708.60, GBDT SA 712.12 / 732.77 / 744.74, base CBS 936.61 / 1006.48 / 991.12; 차이 −40.1 [−47.1, −33.2] (L186), −33.7 [−41.4, −26.1] (L156), −43.7 [−52.1, −35.3] (L171)
  - [`docs/results/main-20261208/seed_ci_vs_gbdt_sa.json`](../../docs/results/main-20261208/seed_ci_vs_gbdt_sa.json): refit_70 v2 rl_rloo_ppo의 final / unseen / unseen_val Welch 구간
  - [`docs/results/main-20261208/README.md#L141`](../../docs/results/main-20261208/README.md#L141): v2 테스트 매장 Oracle 350.73, RLOO-PPO 671.97; 321.24 = 671.97 − 350.73
  - [`docs/results/main-20261208/all_trials.csv`](../../docs/results/main-20261208/all_trials.csv): Main table: refit_70 · v0 · v1 · v2 · 테스트 매장(unseen_val)의 정책별 시드 비용(평균 · SD 계산)
  - [`docs/results/main-20261208/summary.md#L1-L14`](../../docs/results/main-20261208/summary.md#L1-L14): Main table 대조: 대표 RL · GBDT Shelf-Aware · 절감률 5.6%
- 초안
  - [`docs/report/build_deck.py#L749-L766`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L749-L766): main_result_slide 함수(제목, lead, 3행 표, 이유 박스, 주석 2개; 초안 '19쪽'은 '20쪽' s_ablation_v0_v2로 변경)
  - [`docs/report/build_deck.py#L769-L795`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L769-L795): v2_chart_slide 함수(6개 series × 3개 매장군, RLOO-PPO vs GBDT 구간 쌍, Oracle 항목; 중첩 항목을 3열 표로 변경)

### 16. v2 테스트 매장의 GBDT Shelf-Aware 대비 비용 차이

- 코드
  - [`docs/report/plot_seed_ci.py#L16-L50`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/plot_seed_ci.py#L16-L50): draft forest: v2 unseen_val, 정책 순서 RLOO-PPO/GRPO/PPO-MC/PPO-GAE/Double DQN/A2C, x 간격 25, 제목·x 라벨(HTML _g3_forest 동일)
  - [`docs/report/build_html_deck.py`](build_html_deck.py): SEED_CI와 ci() helper(phase != ablation_49); _g3_forest와 s_ci 빌더(HTML 16쪽)
  - [`scripts/seed_confidence_intervals.py#L24-L29`](../../scripts/seed_confidence_intervals.py#L24-L29): Welch 구간 계산
  - [`scripts/evaluate_store_clusters.py#L75-L98`](../../scripts/evaluate_store_clusters.py#L75-L98): 매장 + 시드 bootstrap 구간
- 실험 결과
  - [`docs/results/main-20261208/seed_ci_vs_gbdt_sa.json`](../../docs/results/main-20261208/seed_ci_vs_gbdt_sa.json): 표 셀 24개 전체와 forest 점 6개(validation_49 validation, refit_70 final/unseen/unseen_val); 예: unseen_val PPO-MC −13.7 [−24.0, −3.4], PPO-GAE +0.7 [−19.4, +20.7]; 테스트 매장의 RL − GBDT Shelf-Aware 차이와 학습 시드 Welch 95% 구간
  - [`docs/results/main-20261208/summary.md#L138-L190`](../../docs/results/main-20261208/summary.md#L138-L190): 본문의 동일 차이와 구간
  - [`docs/results/main-20261208/README.md#L210-L219`](../../docs/results/main-20261208/README.md#L210-L219): 네 기간별 v2 RL − GBDT SA 표
  - [`docs/results/main-20261208/README.md#L145-L147`](../../docs/results/main-20261208/README.md#L145-L147): Welch 정의: 시드별 512개 시나리오 평균 1개, n = 5, 개별 비교
  - [`docs/results/main-20261208/store_cluster_intervals.json#L812-L827`](../../docs/results/main-20261208/store_cluster_intervals.json#L812-L827): v2 unseen_val rl_ppo_mc store_and_seed_ci [−28.31, +0.83] → [−28.3, +0.8]
  - [`docs/results/main-20261208/README.md#L168-L184`](../../docs/results/main-20261208/README.md#L168-L184): 매장·시드 resampling 방법(20,000회 반복, 시드 43)
  - [`docs/results/main-20261208/README.md#L33`](../../docs/results/main-20261208/README.md#L33): 시드별 GBDT 기준선 재학습('시드별 GBDT 기준선')
  - [`docs/results/main-20261208/store_cluster_intervals.json`](../../docs/results/main-20261208/store_cluster_intervals.json): 매장 · 시드 재표집 95% 구간(RLOO-PPO [−52.9, −27.9], PPO-MC [−28.3, +0.8])
- 초안
  - [`docs/report/build_deck.py#L798-L819`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L798-L819): ci_slide 함수(forest figure, 열별 순위 표시 6×4 구간 표(RLOO-PPO bold, GRPO underline), 항목 3개)

### 17. 분석 1: 환경 요소별 비용 차이 (v0 → v2)

- 문서
  - [`docs/experiments.md#L143-L161`](../../docs/experiments.md#L143-L161): '## 4.' 단계 정의(K=12, cap=50, overflow 12, v1 유통기한·LIFO, v2 promo_flag; L145), ladder 표(L149-L157), RLOO-PPO 고정 정책(L161)
  - [`docs/experiments.md#L73-L90`](../../docs/experiments.md#L73-L90): '### 2-3.' v0/v1 final 요약 표와 0을 포함하는 v0 구간(L90)
  - [`docs/experiments.md#L183`](../../docs/experiments.md#L183): 세 매장군 v1 절감률 2.9%·3.4%·3.3%
  - [`docs/environment.md#L108-L120`](../../docs/environment.md#L108-L120): lead 프리셋 정의: v0 기본 lost-sales 발주, v1 유통기한·고정 발주비·capacity(·noise) 추가, v2 promo 결정 추가
- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): s_ablation_v0_v2 빌더
  - [`scripts/run_local_campaign.py#L75`](../../scripts/run_local_campaign.py#L75): ABLATION_PRESETS S1_noise, S2a_fixed_cost, S2b_capacity, S2_batch_cap
  - [`scripts/run_local_campaign.py#L97-L110`](../../scripts/run_local_campaign.py#L97-L110): 단계 설정: S1 noise 0.15; S2a fixed_order_cost 12; S2b capacity 50, overflow 12; S2_batch_cap 둘 다
  - [`inventory_sim/scenarios.py#L26-L33`](../../inventory_sim/scenarios.py#L26-L33): validation 단계 = 57~70일(fit 49), final/unseen/unseen_val = 78~91일(fit 70)
- 실험 결과
  - [`docs/results/main-20261208/summary.md#L198-L206`](../../docs/results/main-20261208/summary.md#L198-L206): '## Factor ablation': 단계별 최고 RL과 최고 RL − GBDT SA(+1.5, −3.8, +0.7, −22.8, −26.0, −31.3, −42.6 및 구간); RLOO-PPO − GBDT SA +6.5 [−1.6, +14.7] (S2a, L202)와 −22.5 [−25.6, −19.3] (S2b, L203)
  - [`docs/results/main-20261208/README.md#L236-L250`](../../docs/results/main-20261208/README.md#L236-L250): '### 요인 분해': 두 sibling 단계 모두 '+ 수요 노이즈'에서 시작, 단계 평균 기준 최고 RL(L238), ladder 표(L240-L248), RLOO-PPO 고정 +6.5 / −22.5(L250)
  - [`docs/results/main-20261208/summary.md#L4-L10`](../../docs/results/main-20261208/summary.md#L4-L10): v0/v1 final, unseen, unseen_val 행: RL 평균(SD), GBDT SA(SD), 튜닝 휴리스틱, GBDT SA 대비 절감 1.4/0.0/0.8/2.9/3.4/3.3%; 최고 RL v0 rl_grpo, v1 rl_rloo_ppo
  - [`docs/results/main-20261208/summary.md#L249-L251`](../../docs/results/main-20261208/summary.md#L249-L251): v0 final/unseen/unseen_val GRPO − GBDT SA −6.2 [−15.8, +3.4], −0.2 [−9.2, +8.8], −3.5 [−11.8, +4.8]: 세 구간 모두 0 포함
  - [`docs/results/main-20261208/seed_ci_vs_gbdt_sa.json`](../../docs/results/main-20261208/seed_ci_vs_gbdt_sa.json): ablation 단계와 v0/v1 final 비교 Welch 구간
  - [`docs/results/main-20261208/ablation_ladder.json`](../../docs/results/main-20261208/ablation_ladder.json): ablation ladder 집계 원자료
- 초안
  - [`docs/report/build_deck.py#L909-L945`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L909-L945): ablation_slide 함수(제목, lead, 표 2개, 항목 4개)

### 18. 분석 2: v2 학습 곡선

- 문서
  - [`docs/experiments.md#L132-L135`](../../docs/experiments.md#L132-L135): v2 시드 평균 telemetry: approx_kl 최댓값 0.0375~0.1563 → 최종 0.0016~0.0030, clip_fraction 24.9~41.0% → 1.5~3.2%, PPO-GAE(6e-3) 최대(L135); policy-gradient 750에서 최저(L134)
  - [`docs/experiments.md#L134`](../../docs/experiments.md#L134): 체크포인트별 검증 비용(50회 733.9 → 750회 627.2)
- 코드
  - [`docs/report/plot_learning_curves.py#L16-L68`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/plot_learning_curves.py#L16-L68): draft 그림: PPO 4종 v2 validation 곡선(±SD band), GBDT SA 점선, 측정 collection x 눈금, 축 라벨, 750 collection 막대(RL 4종, 규칙, GBDT SA, base CBS, Hindsight Oracle) 소수 2자리 라벨
  - [`docs/report/build_html_deck.py`](build_html_deck.py): _g4_curves와 _g4_hbars helper; s_curves_v2 빌더(HTML 18쪽)
  - [`scripts/run_local_campaign.py#L55`](../../scripts/run_local_campaign.py#L55): validation checkpoint 50, 100, 200, 350, 500, 750
  - [`scripts/run_local_campaign.py#L770`](../../scripts/run_local_campaign.py#L770): collection당 64 episode(x축 라벨)
- 실험 결과
  - [`docs/results/main-20261208/validation_49_results.json`](../../docs/results/main-20261208/validation_49_results.json): results.v2.validation.learning_curves(50/100/200/350/500/750, 평균·SD)와 final_comparison: 627.24, 631.32, 654.35, 654.46, 669.88, 861.69, 326.45; RLOO-PPO 수집 50회 733.9 → 750회 627.2, 200회 663.2 < GBDT Shelf-Aware 669.88
  - [`docs/results/main-20261208/summary.md#L364-L367`](../../docs/results/main-20261208/summary.md#L364-L367): v2 학습 곡선 평균; PPO 4종 모두 750이 최저 checkpoint(627.2, 631.3, 654.3, 654.5)
  - [`docs/results/main-20261208/summary.md#L138-L151`](../../docs/results/main-20261208/summary.md#L138-L151): v2 validation 750 collection 비용과 기준선(GBDT SA 669.88, CBS 861.69, Oracle 326.45)
  - [`docs/results/main-20261208/telemetry_curves.json`](../../docs/results/main-20261208/telemetry_curves.json): curves.v2.*.approx_kl_mean / clip_fraction_mean; 재계산 KL 최댓값 0.0375(MC), 0.0502, 0.0503, 0.1563(GAE), 750 step 마지막 값 0.0016~0.0030; clip 최댓값 24.88~40.98%, 마지막 1.53~3.23%
- 초안
  - [`docs/report/build_deck.py#L863-L870`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L863-L870): curves_slide 함수(제목, lead, KL / clip fraction 항목)

### 19. 분석 3: 정책 최적화 진단 · entropy, KL, clip fraction

- 문서
  - [`docs/experiments.md#L135-L139`](../../docs/experiments.md#L135-L139): KL 0.0375~0.1563 → 0.0016~0.0030, clip fraction 24.9~41.0% → 1.5~3.2%, entropy 처음 → 마지막, A2C 684.76, Double DQN 판촉 18.0% vs 15.6%
- 코드
  - [`scripts/plot_campaign_diagnostics.py`](../../scripts/plot_campaign_diagnostics.py): 그림 2 생성 스크립트
- 실험 결과
  - [`docs/results/main-20261208/telemetry_curves.json`](../../docs/results/main-20261208/telemetry_curves.json): 슬라이드 그림 수치: v2 entropy · approximate KL의 학습 시드 평균 · SD
  - [`docs/assets/fig2_ppo_policy_diagnostics.png`](../../docs/assets/fig2_ppo_policy_diagnostics.png): 같은 수치의 팀 원본 그림(clip fraction · 판촉 비율 포함)

### 20. 분석 4: 알고리즘별 비용 항목

- 문서
  - [`docs/experiments.md#L98-L111`](../../docs/experiments.md#L98-L111): 6행 표(L100-L107), 6종 모두 overflow 비용 감소(L109), 발주 횟수·고정 발주비(L109), PPO-GAE −15.5 → +16.8, 품절 +17.0 [+5.4, +28.6] → +62.0, 기간·학습 범위 동시 변경(L111)
- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): _g4_v2_future_trials(refit_70, v2, final, collections 0/750)와 _g4_diff(scipy Welch); s_algo_cost_components 빌더(HTML 17쪽)
  - [`inventory_sim/env.py#L285-L304`](../../inventory_sim/env.py#L285-L304): 일별 비용 항목(품절, 고정 발주, 용량 초과)
  - [`inventory_sim/baselines.py#L240-L259`](../../inventory_sim/baselines.py#L240-L259): CSV 열의 mean_*_cost와 order_rate 집계
- 실험 결과
  - [`docs/results/main-20261208/all_trials.csv`](../../docs/results/main-20261208/all_trials.csv): 시드별 mean_cost / mean_overflow_cost / mean_shortage_cost / mean_order_cost / order_rate; 재계산 A2C 11.24, DQN 9.98, GBDT 9.21회 발주(order_rate 평균 × 14); 고정 발주비 +24.4 [+15.9, +32.8], +9.2 [+1.8, +16.7]; v2 테스트 매장(refit_70 · unseen_val)의 비용 항목별 시드 값, Welch 95% 구간 계산
  - [`docs/results/main-20261208/README.md#L221-L234`](../../docs/results/main-20261208/README.md#L221-L234): 동일 비용 항목 표(L225-L230), PPO-GAE validation 품절 +17.0 [+5.4, +28.6] (L232), 발주 횟수 order_rate × 14, 고정비 발주당 12(L234)
  - [`docs/results/main-20261208/summary.md#L142`](../../docs/results/main-20261208/summary.md#L142): PPO-GAE validation 총비용 −15.5 [−26.6, −4.5]
  - [`docs/results/main-20261208/summary.md#L153-L161`](../../docs/results/main-20261208/summary.md#L153-L161): v2 final 총비용과 RL − GBDT SA 구간
- 초안
  - [`docs/report/build_deck.py#L822-L860`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L822-L860): v2_future_trials, cost_difference, algo_compare_slide 함수(동일 필터·Welch 검정을 쓰는 HTML _g4_v2_future_trials/_g4_diff)

### 21. 분석 5: RLOO-PPO의 적은 발주 횟수와 비용 항목별 절감

- 문서
  - [`docs/experiments.md#L185-L186`](../../docs/experiments.md#L185-L186): 항목 구간과 2,460 = 41 사례 × 12일 × 5 시드, 44.6% vs 65.7%
- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): _g4_v2_future_trials / _g4_diff: 초안과 동일한 필터·Welch 검정; s_behavior_future 빌더: 막대 = 항목별 시드 평균, 표 = 총비용 + 6개 항목 _g4_diff
  - [`docs/results/ordering-behavior-20261207/analyze_ordering.py#L115-L165`](../../docs/results/ordering-behavior-20261207/analyze_ordering.py#L115-L165): ordering_analysis.md를 만드는 수요 구간·발주 상한 표 print_tables
  - [`inventory_sim/env.py#L285-L304`](../../inventory_sim/env.py#L285-L304): 6개 비용 항목 정의(보유, 품절, 폐기, 고정 발주, 판촉, 용량 초과)
  - [`inventory_sim/baselines.py#L243-L258`](../../inventory_sim/baselines.py#L243-L258): episode별 mean_*_cost와 order_rate 열 집계
- 실험 결과
  - [`docs/results/main-20261208/all_trials.csv`](../../docs/results/main-20261208/all_trials.csv): rl_rloo_ppo와 ml_gbdt_shelf_aware 각 5개 시드 행; 재계산 평균 465.19/462.35, 63.81/63.26, 36.94/45.89, 100.35/110.48, 10.57/27.35, 22.17/23.43(막대, .1 반올림)과 구간 7개 전체; order_rate × 14 = 8.36 vs 9.21 → 8.4 vs 9.2; v2 테스트 매장의 RLOO-PPO · GBDT Shelf-Aware 비용 항목, 발주 횟수 = order_rate × 14
  - [`docs/results/main-20261208/ordering_analysis.md#L40-L51`](../../docs/results/main-20261208/ordering_analysis.md#L40-L51): '### future cost components': 동일 평균과 RL − GBDT 구간(−33.7, +2.8, +0.5, −8.9, −10.1, −16.8, −1.3), 발주 8.4 vs 9.2(L51)
  - [`docs/results/main-20261208/ordering_analysis.md#L13-L21`](../../docs/results/main-20261208/ordering_analysis.md#L13-L21): '### future bins': <=6 구간 발주 5.60 / 7.18회, 11.1 / 7.8 단위(L17); >30 구간 n = 41, 11.95 / 11.93회, 34.4 / 35.6 단위(L21)
  - [`docs/results/main-20261208/ordering_analysis.md#L60-L65`](../../docs/results/main-20261208/ordering_analysis.md#L60-L65): 고수요 발주 상한: 1096 / 2460 (44.6%) vs 1615 / 2460 (65.7%)
  - [`docs/results/main-20261208/README.md#L252-L263`](../../docs/results/main-20261208/README.md#L252-L263): v2 학습 매장 이후 2주 항목별 비용 표(L262-L263)
  - [`docs/results/main-20261208/README.md#L283-L285`](../../docs/results/main-20261208/README.md#L283-L285): 고수요 41/512, 34.4 vs 35.6, 적격 2,460일 중 1,096(44.6%) vs 1,615(65.7%); 마지막 2일은 분모 제외; 항목 구간
  - [`docs/results/main-20261208/v2_order_cases.csv.gz`](../../docs/results/main-20261208/v2_order_cases.csv.gz): 구간·상한 집계의 시나리오별 발주 기록; period=heldout(테스트 매장) 시나리오별 발주: 기본 수요 30 초과 35개, +53.1 [−40.8, +147.0], 상한 발주일 769 · 1,278 / 2,100
- 초안
  - [`docs/report/build_deck.py#L948-L966`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L948-L966): behavior_slide 함수(제목, lead, 막대 차트, 차이 표, 항목 2개)
  - [`docs/report/build_deck.py#L822-L838`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L822-L838): v2_future_trials / cost_difference: refit_70 v2 final 행, collections 0/750, scipy Welch 구간

### 22. 분석 6: 에피소드 일별 발주 · 판촉 · 폐기 행동

- 문서
  - [`docs/experiments.md#L159-L175`](../../docs/experiments.md#L159-L175): 재고 상태별 판촉 실행률 표(RLOO-PPO 53.1% · GRPO 53.3% · GBDT 52.4%)와 해석
- 코드
  - [`scripts/plot_campaign_diagnostics.py`](../../scripts/plot_campaign_diagnostics.py): 그림 6 생성 스크립트
- 실험 결과
  - [`docs/results/main-20261208/daily_profiles_v2.json`](../../docs/results/main-20261208/daily_profiles_v2.json): 슬라이드 그림 수치: 일별 평균 발주량 · 폐기 수량(RLOO-PPO, GRPO, GBDT Shelf-Aware, Hindsight Oracle); 누적 폐기량 3.75 · 4.95 · 0.36, 8일차 0.61 vs 0.40, 13일차 0.69 vs 0.49, 13~14일차 발주 0
  - [`docs/assets/fig6_episode_day_behavior_v2.png`](../../docs/assets/fig6_episode_day_behavior_v2.png): 같은 수치의 팀 원본 그림(판촉 비율 · 재고 상태별 판촉 포함)
  - [`docs/results/main-20261208/README.md#L287`](../../docs/results/main-20261208/README.md#L287): 만료 임박 판촉 비율 RLOO-PPO 53.1%·0.2%, GBDT SA 52.4%·0.0%; 2~14일 일별 조건부 비율, 일 단위 동일 가중; 신뢰구간 없음

### 23. 분석 7: 개발 중 평가한 두 매장군의 결과

- 문서
  - [`docs/results/main-20261208/README.md#L5`](../../docs/results/main-20261208/README.md#L5): 12월 4일 이전 버전 평가 후 정책 구조 · 학습 설정 변경
  - [`README.md#L83`](../../README.md#L83): 개발 중 두 매장군의 결과를 본 뒤 정책 구조와 학습 설정 조정
- 실험 결과
  - [`docs/results/main-20261208/all_trials.csv`](../../docs/results/main-20261208/all_trials.csv): 학습 매장 이후 2주 · 신규 매장의 정책별 시드 비용(평균 · SD)
  - [`docs/results/main-20261208/seed_ci_vs_gbdt_sa.json`](../../docs/results/main-20261208/seed_ci_vs_gbdt_sa.json): 두 매장군의 RL − GBDT Shelf-Aware 차이와 Welch 95% 구간

### 24. 분석 8: 판촉 효과 가정과 발주 기준점 변경

- 문서
  - [`docs/experiments.md#L163-L175`](../../docs/experiments.md#L163-L175): 동일 방법과 표(L167, L173); 만료 임박 재고 시 두 정책 모두 약 절반 판촉, 없을 때 거의 미판촉
  - [`docs/experiments.md#L192`](../../docs/experiments.md#L192): 표 라벨의 'lift 크기와 과거 행사일 감쇠' 문구
- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): s_promo_checks 빌더
  - [`scripts/run_local_campaign.py#L77-L94`](../../scripts/run_local_campaign.py#L77-L94): PROMO_SENSITIVITY 프리셋(lift_scale 0.5/1.5, attenuation 0/1)과 lift 재조정 1 + s(lift − 1)
  - [`inventory_sim/env.py#L222-L236`](../../inventory_sim/env.py#L222-L236): 과거 판촉·할인일 추가 판촉 수요 historical-promo attenuation
  - [`inventory_sim/config.py#L273`](../../inventory_sim/config.py#L273): v2 historical_promo_attenuation = 0.35
  - [`scripts/run_supplementary.py#L34-L51`](../../scripts/run_supplementary.py#L34-L51): promo_sensitivity와 arch_ablation(factored_mlp, variant no_anchor) job
  - [`inventory_sim/rl/policy.py#L409-L495`](../../inventory_sim/rl/policy.py#L409-L495): HurdleGaussianActorCritic prior_anchor(L488-L493); anchor 없는 FactoredActorCritic(L279)
  - [`docs/results/main-20261208/summarize.py#L144-L163`](../../docs/results/main-20261208/summarize.py#L144-L163): supplementary(): 보충 표 2개
- 실험 결과
  - [`docs/results/main-20261208/README.md#L287`](../../docs/results/main-20261208/README.md#L287): 만료 임박 판촉 비율 RLOO-PPO 53.1%·0.2%, GBDT SA 52.4%·0.0%; 2~14일 일별 조건부 비율, 일 단위 동일 가중; 신뢰구간 없음
  - [`docs/results/main-20261208/daily_profiles_v2.json`](../../docs/results/main-20261208/daily_profiles_v2.json): 비율의 근거인 일별 판촉 profile 원자료
  - [`docs/results/main-20261208/ordering_analysis.md#L35`](../../docs/results/main-20261208/ordering_analysis.md#L35): validation promo_cost RL − GBDT −2.5 [−8.6, +3.7]
  - [`docs/results/main-20261208/summary.md#L280-L290`](../../docs/results/main-20261208/summary.md#L280-L290): 판촉 가정 민감도 −42.6 / −38.6 / −46.3 / −37.2 / −43.5 및 구간(L282-L286); no_anchor 변형 campaign 대비 +3.7 [−6.2, +13.6], GBDT SA 대비 −38.9 [−48.0, −29.8] (L290)
  - [`docs/results/main-20261208/README.md#L317-L337`](../../docs/results/main-20261208/README.md#L317-L337): '판촉 가정 민감도'(lift' = 1 + s(lift − 1), attenuation 기본 0.35, 표 L321-L327)와 '정책 구조 비교'(factored_mlp는 발주 anchor 없음; anchor·구조 동시 상이, L337)
  - [`docs/results/main-20261208/README.md#L19-L21`](../../docs/results/main-20261208/README.md#L19-L21): 점검별 학습 시드 5개; 이미 판촉이 있던 날 historical_promo_attenuation 0.35
  - [`docs/results/main-20261208/supplementary_trials.csv`](../../docs/results/main-20261208/supplementary_trials.csv): 판촉 민감도·no-anchor trial 원자료
- 초안
  - [`docs/report/build_deck.py#L1006-L1033`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L1006-L1033): checks_slide 함수(제목, lead, 만료 임박 표, 문단 3개, 판촉 가정 표, no-anchor 문단)

### 25. 분석 9: 학습량과 학습 시드 수

- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): s_budget_seeds 빌더; 750·1500 열 내 rank()(두 열 모두 RLOO-PPO bold, GRPO underline)
  - [`scripts/run_local_campaign.py#L508`](../../scripts/run_local_campaign.py#L508): apply_cosine_schedule(updater, update, updates, ...): collection 수에 따른 schedule 길이(lead: 학습률 스케줄 동시 확장)
  - [`inventory_sim/rl/ppo.py#L239-L258`](../../inventory_sim/rl/ppo.py#L239-L258): total_steps 기준 cosine learning rate·entropy anneal
  - [`docs/results/main-20261208/summarize.py#L107-L143`](../../docs/results/main-20261208/summarize.py#L107-L143): budget()과 seed_sensitivity()의 두 표 계산
  - [`scripts/seed_confidence_intervals.py#L24-L29`](../../scripts/seed_confidence_intervals.py#L24-L29): welch_interval(scipy ttest_ind, equal_var=False)
- 실험 결과
  - [`docs/results/main-20261208/summary.md#L222-L245`](../../docs/results/main-20261208/summary.md#L222-L245): v2 750/1500 평균과 1500 − 750 Welch 구간(L236-L241); policy-gradient 평균 변화 −1.7%, 12/12 감소(L242); 1500 v0/v1/v2 상위 2개 RLOO-PPO/GRPO(L243-L245); 750 상위 2개(L224-L235; v0 GRPO 368.29/RLOO 371.32, v1 RLOO 663.44/GRPO 673.63, v2 RLOO 627.24/GRPO 631.32)
  - [`docs/results/main-20261208/summary.md#L265-L269`](../../docs/results/main-20261208/summary.md#L265-L269): v2 final RLOO-PPO − GBDT SA: 750 −33.7 [−41.4, −26.1], 1500 −37.5 [−51.7, −23.3]
  - [`docs/results/main-20261208/summary.md#L273-L278`](../../docs/results/main-20261208/summary.md#L273-L278): validation/final/unseen/unseen_val 시드 5개 vs 15개 구간(오른쪽 표)
  - [`docs/results/main-20261208/README.md#L289-L315`](../../docs/results/main-20261208/README.md#L289-L315): '### 학습량 수집 1500회' 표(L293-L300), 12개 비교 모두 낮음 −1.7%(L302), 상위 2개 불변(L303), 미래 −33.7 → −37.5(L304); '### 학습 시드 5개 vs 15개': 본 표 시드 42~46 유지(L308), 표(L310-L315)
  - [`docs/results/main-20261208/README.md#L96-L99`](../../docs/results/main-20261208/README.md#L96-L99): 1500 collection 실행: --updates 1500과 동일 algo settings
  - [`docs/results/main-20261208/budget_1500_trials.csv`](../../docs/results/main-20261208/budget_1500_trials.csv): 1500 collection trial 지표 원자료
  - [`docs/results/main-20261208/extra_seeds_v2_trials.csv`](../../docs/results/main-20261208/extra_seeds_v2_trials.csv): 시드 47~56 v2 trial 원자료
- 초안
  - [`docs/report/build_deck.py#L969-L1003`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L969-L1003): robustness_slide 함수(제목, lead, 표 2개, 항목 6개, 열별 순위 표시)

### 26. 결론 · RLOO-PPO가 비용을 줄인 조건과 한계

- 문서
  - [`docs/experiments.md#L183-L199`](../../docs/experiments.md#L183-L199): '## 5. 토의': 절감, 비용 항목, 고수요 역전, [−52.9, −27.9], v1만 43~56일(L193), 고수요 발주량 후속 과제(L199)
- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): s_conclusion 빌더
  - [`inventory_sim/scenarios.py#L30-L33`](../../inventory_sim/scenarios.py#L30-L33): final / unseen / unseen_val 모두 78일부터 평가(78~91 단일 구간)
  - [`scripts/evaluate_store_clusters.py#L75-L101`](../../scripts/evaluate_store_clusters.py#L75-L101): intervals(): 매장·시드 bootstrap
- 실험 결과
  - [`docs/results/main-20261208/summary.md#L12-L14`](../../docs/results/main-20261208/summary.md#L12-L14): v2 절감률 4.6%(final), 5.9%(unseen), 5.6%(unseen_val); unseen_val RLOO-PPO 671.97 vs GBDT SA 712.12
  - [`docs/results/main-20261208/README.md#L3-L5`](../../docs/results/main-20261208/README.md#L3-L5): 4.6%/5.9%/5.6%; val 매장은 최종 설계·튜닝 미사용; 12월 4일 변경 전 train 매장 학습 매장 이후 2주·eval 매장 확인
  - [`docs/results/main-20261208/ordering_analysis.md#L40-L50`](../../docs/results/main-20261208/ordering_analysis.md#L40-L50): v2 학습 매장 이후 2주: 총 −33.7, overflow −16.8, order −10.1, spoilage −8.9, shortage +2.8 [−13.9, +19.6]
  - [`docs/results/main-20261208/ordering_analysis.md#L21`](../../docs/results/main-20261208/ordering_analysis.md#L21): >30 구간 n = 41, RL − GBDT +106.5 [+40.1, +172.9]
  - [`docs/results/main-20261208/ordering_analysis.md#L57`](../../docs/results/main-20261208/ordering_analysis.md#L57): 학습 매장 이후 2주 >30 시나리오 비율 0.080(41/512 = 8.0%)
  - [`docs/results/main-20261208/ordering_analysis.md#L60-L65`](../../docs/results/main-20261208/ordering_analysis.md#L60-L65): 상한 시 40 발주 비율 44.6% vs 65.7%
  - [`docs/results/main-20261208/README.md#L168-L184`](../../docs/results/main-20261208/README.md#L168-L184): v2 테스트 매장 매장+시드 resampling 구간 [−52.9, −27.9] (L182); 평가 날짜 고정(L184)
  - [`docs/results/v1-controls-20261208/README.md#L20-L23`](../../docs/results/v1-controls-20261208/README.md#L20-L23): v1 43~56일: −11.3 [−25.7, +3.1]
  - [`docs/results/main-20261208/store_cluster_intervals.json`](../../docs/results/main-20261208/store_cluster_intervals.json): 매장·시드 resampling 구간 54개 전체
  - [`docs/results/main-20261208/all_trials.csv`](../../docs/results/main-20261208/all_trials.csv): 결론의 테스트 매장 비용 항목 · 발주 횟수
  - [`docs/results/main-20261208/v2_order_cases.csv.gz`](../../docs/results/main-20261208/v2_order_cases.csv.gz): 테스트 매장 시나리오별 발주 기록
- 초안
  - [`docs/report/build_deck.py#L1072-L1096`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L1072-L1096): discussion_slide 함수(제목, 두 항목씩 4개 블록)

### 27. 부록 A: v2 RLOO-PPO의 학습률과 그룹 크기 선택

- 문서
  - [`docs/training.md#L184-L202`](../../docs/training.md#L184-L202): '## 알고리즘별 하이퍼파라미터 선택': 선택 절차, grid, 경계 확인, 선택값이 탐색 범위 내(L190), 625.87(L195), GBDT SA 기준 669.88(L202); 최종 평가는 선택값 사용
- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): s_hparam_rloo 빌더: grid 값, rank(cells) 표시, heat 색(진할수록 낮은 비용, '진한 칸일수록 비용이 낮음' 항목)
  - [`inventory_sim/rl/rollout.py#L86-L110`](../../inventory_sim/rl/rollout.py#L86-L110): GroupedBatchSampler: num_groups = batch_episodes // group_size(L104), 64/16 = 시나리오 4회, 64/4 = 16회 추출
- 실험 결과
  - [`docs/results/main-20261208/summary.md#L292-L349`](../../docs/results/main-20261208/summary.md#L292-L349): Hyperparameter sweep(v2 validation, 750 collection, 시드 42-44): rloo_ppo 16개 셀(L334-L349) grid 일치, 예: L334 3e-3/4 = 625.87 최저, L335 6e-3/4 = 627.91 2위, L347 5e-4/4 = 663.47
  - [`docs/results/main-20261208/README.md#L38-L60`](../../docs/results/main-20261208/README.md#L38-L60): '## 알고리즘별 hyperparameter': v2 validation 57~70일 시드 42~44, 750 collection(L40), 후보 grid lr {5e-4..6e-3} × group {2,4,8,16}(L40), 선택 3e-3/4 = 625.87(L44), 고정값 clip 0.2·entropy schedule 등(L51), RLOO-PPO grid 표(L55-L60)
  - [`docs/results/main-20261208/summary.md#L11`](../../docs/results/main-20261208/summary.md#L11): v2 validation GBDT SA 669.88 (4.89), 5-seed 평균(lead)
  - [`docs/results/main-20261208/README.md#L32`](../../docs/results/main-20261208/README.md#L32): 수집 750회(회당 에피소드 64개): 1 collection = 64 episode
  - [`docs/results/main-20261208/algo_settings.json#L3`](../../docs/results/main-20261208/algo_settings.json#L3): 채택 rloo_ppo learning_rate 0.003, group_size 4
  - [`docs/results/main-20261208/hparam_sweep_summary.json`](../../docs/results/main-20261208/hparam_sweep_summary.json): summary.md의 근거인 checkpoint별 sweep 비용 원자료
- 초안
  - [`docs/report/build_deck.py#L873-L906`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L873-L906): hparam_compare_slide 함수(제목, lead, 4×4 grid, 순위 표시 625.87 bold·627.91 underline, 왼쪽 항목 3개, 해석 항목)

### 28. 부록 B: v1 묶음 수집과 43~56일 추가 평가

- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): s_v1_controls 빌더
  - [`docs/results/v1-controls-20261208/summarize.py#L23-L91`](../../docs/results/v1-controls-20261208/summarize.py#L23-L91): print_grouped_results / store_cluster_interval / print_window_results; 재실행 시 슬라이드 수치 전체 재현
  - [`scripts/run_v1_controls.py#L1-L53`](../../scripts/run_v1_controls.py#L1-L53): 묶음·구간 job; lr 1.5e-3, group 8(L9), updates 750(L29), window train_35 → early_43(L45-L46)
  - [`inventory_sim/scenarios.py#L34-L35`](../../inventory_sim/scenarios.py#L34-L35): train_35(fit 35)와 early_43(train 매장, 43일) 단계
  - [`inventory_sim/rl/registry.py#L155-L190`](../../inventory_sim/rl/registry.py#L155-L190): grouped_collection=True일 때 비묶음 알고리즘의 시나리오 그룹 수집
- 실험 결과
  - [`docs/results/v1-controls-20261208/README.md#L3`](../../docs/results/v1-controls-20261208/README.md#L3): 초기 lr 1.5e-3, 750 collection, 시드 42~46(5개), 평가 시나리오 512개(lead·footer)
  - [`docs/results/v1-controls-20261208/README.md#L5-L14`](../../docs/results/v1-controls-20261208/README.md#L5-L14): 57~70일 묶음 수집: advantage·PPO 업데이트 유지, 시나리오/noise 그룹당 8 episode; PPO-GAE 682.2 → 692.4 +10.2 [+3.9, +16.4]; PPO-MC 692.7 → 705.0 +12.3 [−2.3, +26.8]; RLOO-PPO 668.0; 묶음 PPO-GAE − RLOO-PPO +24.4(= 692.4 − 668.0); 구성 요소별 효과 미분리
  - [`docs/results/v1-controls-20261208/README.md#L16-L25`](../../docs/results/v1-controls-20261208/README.md#L16-L25): 1~35일 학습 후 43~56일 평가, 311개 train 매장 시나리오, GBDT SA 686.5, RLOO-PPO 675.2 −11.3 [−25.7, +3.1], GRPO 684.5 −2.1 [−15.4, +11.3]; 시드 Welch와 매장 군집 분산 결합 구간; 둘 다 0 포함
  - [`docs/results/v1-controls-20261208/grouped_trials.csv`](../../docs/results/v1-controls-20261208/grouped_trials.csv): 시드별 묶음 수집 trial
  - [`docs/results/v1-controls-20261208/early_trials.csv`](../../docs/results/v1-controls-20261208/early_trials.csv): 시드별 43~56일 trial
  - [`docs/results/v1-controls-20261208/early_case_costs.csv.gz`](../../docs/results/v1-controls-20261208/early_case_costs.csv.gz): 매장 군집 구간용 사례별 비용
- 초안
  - [`docs/report/build_deck.py#L1036-L1069`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L1036-L1069): v1_controls_slide 함수(제목, lead, 소개 2개, 표 2개, 항목, 원자료 링크 footer)

### 29. 팀원 기여와 공개 자료

- 문서
  - [`README.md#L210-L218`](../../README.md#L210-L218): '## 팀원': 너굴맨 · 3명, 이름, 학번, 카드 항목과 일치하는 기여 내용
  - [`README.md#L180-L184`](../../README.md#L180-L184): <a id="model-evaluation"> anchor; 배포 모델 90개(알고리즘 6종 × 프리셋 3개 × 시드 5개), release final-models-20261208
- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): _G5_TEAM 리터럴; s_team 빌더와 링크 4개(REPO_URL, release tag URL, REPO_URL#model-evaluation, main-20261208 tree)
- 실험 결과
  - [`docs/results/main-20261208/README.md#L374`](../../docs/results/main-20261208/README.md#L374): GitHub Release final-models-20261208의 학습 모델 90개
- 초안
  - [`docs/report/build_deck.py#L37-L61`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L37-L61): TEAM_NAME 너굴맨과 TEAM_MEMBERS(학번, 이름, 항목)
  - [`docs/report/build_deck.py#L1099-L1111`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L1099-L1111): contribution_slide 함수(제목, lead, 팀원 카드 3개, 공개 자료 링크 줄)

### 30. 용어와 참고문헌

- 문서
  - [`docs/environment.md#L9-L10`](../../docs/environment.md#L9-L10): scenario = 매장 1개 × SKU 1개 × 연속 14일; episode = 해당 scenario에서 정책 1회 실행
  - [`docs/training.md#L143`](../../docs/training.md#L143): 1 collection = 정책 업데이트 전 64 episode 수집
  - [`README.md#L184`](../../README.md#L184): 모델은 학습 시드당 1개(6 × 3 × 5 = 90개)
  - [`docs/training.md#L222-L230`](../../docs/training.md#L222-L230): 참고문헌: PPO(Schulman 2017, 1707.06347), GAE(Schulman 2016, 1506.02438), Double DQN(van Hasselt 2016, 1509.06461), RLOO(Ahmadian 2024, 2402.14740), GRPO(Shao 2024, 2402.03300)
  - [`docs/data.md#L5-L13`](../../docs/data.md#L5-L13): FreshRetailNet-50K(Dingdong) Hugging Face URL
- 코드
  - [`docs/report/build_html_deck.py`](build_html_deck.py): s_references 빌더; 쪽 참조 '16쪽과 24쪽'; BUILDERS 순서: s_ci 16쪽(시드 Welch 구간), s_v1_controls 24쪽(시드 + 매장 군집 구간)
  - [`inventory_sim/rl/advantages.py#L77-L78`](../../inventory_sim/rl/advantages.py#L77-L78): RLOO/GRPO leave-one-out 그룹 baseline(정책 이름 정의)
- 실험 결과
  - [`docs/results/main-20261208/summary.md#L1`](../../docs/results/main-20261208/summary.md#L1): SD = 학습 시드 평균의 표준편차
  - [`docs/results/main-20261208/README.md#L353-L374`](../../docs/results/main-20261208/README.md#L353-L374): main 결과 폴더: 시도별 비용, 구간, ordering analysis
  - [`docs/results/v1-controls-20261208/README.md#L1-L25`](../../docs/results/v1-controls-20261208/README.md#L1-L25): v1 대조 실험: 묶음 수집, 추가 기간 평가
- 초안
  - [`docs/report/build_deck.py#L1114-L1136`](https://github.com/freshretail-inventory-rl/freshretail-inventory-rl/blob/66dc33e/docs/report/build_deck.py#L1114-L1136): references_slide 함수(제목, lead, 용어 정의 4개, 출처 링크 8개)
- 외부 자료
  - [huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K): 데이터셋 링크
  - [arxiv.org/abs/1707.06347](https://arxiv.org/abs/1707.06347): PPO 논문 링크
  - [arxiv.org/abs/1506.02438](https://arxiv.org/abs/1506.02438): GAE 논문 링크
  - [arxiv.org/abs/1509.06461](https://arxiv.org/abs/1509.06461): Double DQN 논문 링크
  - [arxiv.org/abs/2402.14740](https://arxiv.org/abs/2402.14740): RLOO(Back to Basics) 논문 링크
  - [arxiv.org/abs/2402.03300](https://arxiv.org/abs/2402.03300): GRPO(DeepSeekMath) 논문 링크

## 1차 검토 수정 내역

쪽 번호는 현재 판 기준이다. 이전 14 · 15쪽은 Main table(15쪽)로 통합됐다.

PowerPoint 초안을 옮긴 뒤 문체(SLOP·부차적 표현·과방어 표현)와 레이아웃(better-layout)을 점검해 고친 항목이다. 수치와 결과는 바꾸지 않았다.

| 슬라이드 | 구분 | 수정 내용 | 사유 |
|---|---|---|---|
| 전체(CSS) | 레이아웃 | .kpi .big에 color: var(--ink) 추가 | 위계 복구. .kpi .big에 색 지정이 없어 .kpi p의 muted가 상속돼 5쪽 KPI 숫자가 라벨과 같은 회색으로 보임(확인됨). 14쪽은 .g3-kpis3에서 따로 ink를 지정해 두 슬라이드의 KPI 컴포넌트 표현도 달랐음 |
| 3 | 문체 | 세 번째 카드 문장을 다른 카드와 같은 명사형 종결로 줄임 | 과방어(~수 있다 반복) · 문체 통일, 길이 감소 |
| 5 | 문체 | 문장형 제목을 명사형으로 변경 | 명사형 제목 |
| 5 | 문체 | 질문형 소제목을 명사형으로 변경 | 명사형 제목 · SLOP(질문형 소제목) |
| 7 | 문체 | 표에 이미 있는 WAPE 0.158 재진술 삭제 | 같은 수치 반복 진술 제거 |
| 9 | 문체 | '계수는 가정값이며, 결과는 이 비용 구조에서 얻었다' 삭제 | 과방어(지정 예시), 정보 없는 hedge 문장 |
| 10 | 문체 | 약어 CRN을 전체 이름으로 표기 | 약어·내부 표기 금지 |
| 10 | 문체 | 에포크·가치 함수·Huber 손실을 표와 같은 영어 용어로 통일 | 공식 영어 용어 유지(표의 epoch, critic, Huber TD loss와 일치) |
| 10 | 문체 | 영어 용어로 통일하고 '결과는 이 A2C 변형에 해당한다' 삭제 | 과방어(표의 'A2C (변형)'과 중복) · 공식 영어 용어 |
| 11 | 문체 | '엄밀한 최적 비용 하한으로 해석할 수 없다' 삭제 | 과방어(지정 예시), 재생 비용 정의와 다음 줄 재생 비용 − 목적값 차이가 같은 사실을 전달 |
| 12 | 문체 | lead와 표 1행이 이미 말한 설정 선택 문장 삭제 | 부차적 표현 · 동일 내용 반복 |
| 13 | 문체 | band 제목 '공정한 비교'를 '비교 조건'으로 변경 | SLOP(가치 판단형 과장 표현), 중립 명사구 |
| 14 | 문체 | 같은 슬라이드 Double DQN 표의 'cosine decay'와 용어 통일 | 공식 영어 용어 · 용어 일관성 |
| 15 | 문체 | 문장형 제목을 명사형으로 바꾸고 비교 대상 명시 | 명사형 제목 · 양측 수치(무엇 대비 5.6%인지) |
| 15 | 문체 | '20쪽에 있다' 안내 문장 삭제 | 메타 문장(불필요한 쪽 안내) |
| 15 | 문체 | 왼쪽/오른쪽 배치 설명 제거, 내용만 남긴 lead | 메타 문장(레이아웃 서술) |
| 15 | 문체 | 표 헤더에 대괄호 값의 의미 표기 | 수치 의미 명시(대괄호 구간 미표기) |
| 15 | 문체 | 두 문장을 A vs B 한 줄로 합치고, 첫 bullet과 중복되는 '구분해 읽는다' 문장 삭제 | 양측 수치 · 과방어(미래 수요 사용은 첫 bullet에 이미 명시) |
| 16 | 레이아웃 | 16쪽 표의 PPO-GAE와 PPO-MC 행 순서를 바꿔 왼쪽 forest 차트 순서와 맞춤 | 읽기 순서 일치. 같은 슬라이드에서 차트는 RLOO-PPO, GRPO, PPO-MC, PPO-GAE 순이고 표는 PPO-GAE, PPO-MC 순이라 나란히 읽을 때 행이 어긋남. 순위 표시는 값에서 다시 계산돼 그대로 유지됨(확인) |
| 16 | 문체 | 질문형 제목을 명사형으로 변경 | 명사형 제목 |
| 16 | 문체 | '비용 우위가 불확실했다'를 구간 사실 진술로 교체 | 과방어(지정 예시: 구간 진술로 충분) |
| 16 | 문체 | lead와 중복되는 구간 설명 문장 삭제 | 부차적 표현 · 반복 |
| 17 | 문체 | 질문형 제목을 명사형으로 바꾸고 핵심 발견(용량 추가 시 −22.8부터 구간이 음수)을 앞에 둠 | 명사형 제목 · 원인 먼저 |
| 17 | 문체 | 표 절감률 열(2.9~3.4%)을 다시 쓴 문장 삭제 | 같은 수치 반복 진술 제거 |
| 18 | 레이아웃 | 18쪽 학습 곡선 SVG 높이를 540에서 490으로 줄임 | 잘림·과밀 해소. 현재 .cols 내용이 상자보다 42px 넘쳐 범례(하단 935px)가 아래 각주(상단 923px)와 12px 겹침. 수정 후 cols 하단 885, 각주 915로 30px 간격 회복(실측) |
| 18 | 레이아웃 | 18쪽 오른쪽 가로 막대 SVG 높이를 540에서 490으로 줄여 왼쪽 차트와 맞춤 | 두 차트 높이를 같게 유지해 공통 하단선 정렬. 위 수정과 함께 적용해야 겹침이 사라짐 |
| 18 | 문체 | '이 실행에서' hedge 삭제, kicker와 중복되는 음영 설명 삭제 | 과방어 · 반복(음영 설명은 차트 kicker에 있음) |
| 20 | 레이아웃 | 17쪽 kicker와 목록을 하나의 div로 묶음(시작 태그) | 공간으로 묶기. 현재 kicker가 .body flex 자식이라 kicker와 목록 사이 48px가 표와 kicker 사이 50px와 거의 같아 제목이 내용에서 떨어져 보임. 묶으면 kicker→목록 18px로 다른 슬라이드와 같아짐(실측 확인) |
| 20 | 레이아웃 | 17쪽 kicker+목록 div의 닫는 태그 추가 | 앞 수정과 짝. 덱의 다른 kicker는 모두 div 안에 있어 컴포넌트 사용이 일관됨 |
| 20 | 문체 | 문장형 제목을 명사형으로 바꾸고 '컸다'를 표의 범위 수치로 대체 | 명사형 제목 · 수치 없는 모호한 요약 제거 |
| 20 | 문체 | lead의 구간 설명을 핵심만 남겨 단축 | lead는 핵심만, 부차적 표현 제거 |
| 20 | 문체 | 문장형 소제목을 명사구로 변경 | 명사형 제목 |
| 21 | 문체 | 질문형 제목을 결과 명사구로 변경(결론 25쪽의 감소 항목과 일치) | 명사형 제목 · 원인 먼저 |
| 21 | 문체 | 왼쪽/오른쪽 배치 서술 제거 | 메타 문장(레이아웃 서술) |
| 21 | 문체 | 괄호 순서 표기 대신 양측 이름을 수치 옆에 표기 | 양측 수치 · 괄호 부연 제거 |
| 24 | 레이아웃 | 23쪽 왼쪽 목록을 list sm으로 바꿈(28px→25px) | 컴포넌트 일관성. 바로 옆 오른쪽 목록과 다른 표 아래 주석 목록은 모두 list sm(25px)인데 이 목록만 28px로 더 커 보임. 20px 이상 유지 |
| 24 | 레이아웃 | 23쪽 왼쪽 표에 data tight 적용 | 나란한 두 표의 행 높이 일치. 왼쪽 61px, 오른쪽 tight 53px로 달라 같은 높이에서 시작한 두 표의 행선이 어긋남 |
| 24 | 문체 | 질문형 제목을 발견 중심 명사구로 변경 | 명사형 제목 · 원인 먼저 |
| 24 | 문체 | 왼쪽/오른쪽 배치 서술 제거 | 메타 문장(레이아웃 서술) |
| 24 | 문체 | '불확실하다'를 교란 요인이라는 사실 진술로 교체 | 과방어 → 한계를 사실로 짧게 진술 |
| 25 | 문체 | 모호한 '거의 같고' 삭제, 표가 보여주는 사실만 남김 | SLOP(수치 없는 모호한 요약) |
| 26 | 문체 | 절감률의 비교 대상 명시 | 양측 수치 |
| 26 | 문체 | 질문형 소제목을 명사구로 변경 | 명사형 제목 |
| 26 | 문체 | '근거는 약하다'를 구간 사실 진술로 교체 | 과방어(지정 예시) |
| 26 | 문체 | 양측 이름 명시, '~비교할 수 있다' 후속 실험 문장 삭제 | 양측 수치 · 부차적 표현(가정형 후속 과제) |
| 26 | 문체 | 소제목을 내용(단일 평가 기간)에 맞는 명사구로 단축 | 부차적 표현 · 소제목 명확화 |
| 26 | 문체 | 수치의 비교 대상 명시, 첫 bullet과 중복되는 '확인해야 한다' 삭제 | 양측 수치 · 과방어(한계는 첫 bullet에 이미 진술) |
| 27 | 문체 | lead와 표에 있는 625.87·시드 3개 재진술 삭제, 라벨을 내용에 맞게 변경 | 같은 수치 반복 진술 제거 · 라벨과 내용 불일치 해소 |
| 28 | 문체 | '어드밴티지'를 영어 용어로 표기 | 공식 영어 용어 유지(다른 슬라이드의 advantage와 통일) |
| 28 | 문체 | '불확실했다'를 구간 사실 진술로 교체 | 과방어(구간 진술로 충분) |
| 28 | 문체 | 비교 상대의 값(692.4, 표의 묶음 비용) 명시 | 양측 수치 |
| 28 | 문체 | 추측('기여했을 수 있다')과 한계 문장을 한 문장의 사실 진술로 압축 | 과방어 · 부차적 추측 제거, 한계는 유지 |
| 28 | 문체 | '비용 차이' 헤더에 차이의 방향(RL − GBDT) 표기 | 양측 수치(무엇과의 차이인지) |
| 28 | 문체 | 비교 대상 명시, '우위는 불확실하다' 삭제 | 과방어(구간 진술로 충분) · 양측 명시 |
| 30 | 문체 | 쪽 안내 대신 구간 종류를 직접 설명 | 메타 문장(쪽 안내) 제거 |
| 30 | 문체 | 억지 한국어 번역을 공식 영어 전체 이름으로 교체 | 공식 영어 용어 유지(번역 금지) |

## 2차 수정 내역: 논문 순서 재구성과 그림 추가

| 슬라이드 | 수정 내용 | 사유 |
|---|---|---|

2차 수정 당시의 쪽 번호다.

| 전체 | 장 구성을 주제 → 환경 → State · Action · Reward → 모델 → 학습 설정 → 주요 결과(Main table) → 추가 분석 → 결론으로 변경. 하이퍼파라미터 2장(13 · 14쪽)과 분할 · 지표 2장(11 · 12쪽)을 학습 설정 장으로 이동, RL 알고리즘(9쪽)을 비교 정책(10쪽) 앞으로 이동 | 논문 순서의 흐름(환경 → 모델 → 학습 설정 → main table → 추가 분석) |
| 15 | Main table 신설: v2 정책 13종 × 세 매장군(보류 매장 · 미래 기간 · 새 매장)의 평균 (SD), 열별 최저 굵게 · 두 번째 밑줄, 주황 상단선으로 강조. 이전 14쪽(RLOO-PPO와 GBDT 두 정책 표)과 15쪽(묶음 막대그래프)을 통합 | 기존 대표 표는 두 정책만 비교해 main table 역할을 하지 못했고, 막대그래프는 같은 수치의 반복 |
| 18 | 학습 곡선 오른쪽 막대그래프의 굵게 · 밑줄 제거 | 굵게 · 밑줄은 표에서만 순위 표시로 사용 |
| 18, 19, 20, 21, 22, 23, 24, 25, 26 | 제목을 '분석 N: 분석 이름'으로 바꾸고 발견 내용은 리드 문장으로 이동 | 어떤 분석인지 제목에서 바로 식별 |
| 18 | KL · clip fraction 문장을 18쪽으로 옮기고, RLOO-PPO가 수집 200회부터 GBDT Shelf-Aware보다 낮아진 해석 추가 | 학습 곡선 해석 보강, 진단 지표는 진단 슬라이드로 모음 |
| 19 | 분석 2 신설: fig2_ppo_policy_diagnostics.png와 experiments.md 3절의 해석(KL · clip fraction 감소, entropy 수렴, A2C, Double DQN 판촉 비율) | 팀원 피드백: 학습 진단 그래프 누락, 결과 해석 보강 |
| 22 | 분석 5 신설: fig6_episode_day_behavior_v2.png와 재고 상태별 판촉 실행률 표, 누적 · 일별 폐기량 해석. 이전 판촉 슬라이드의 관측 판촉 표를 이곳으로 이동 | 팀원 피드백: 일별 발주 · 폐기 그래프 누락, 판촉 해석(experiments.md 4절) 연결 |
| 23 | 판촉 슬라이드를 판촉 가정 변경 · 발주 기준점 변경만 남기고 결론을 리드로 제시 | 관측 판촉 행동은 21쪽으로 이동해 중복 제거 |
| 15, 16, 27 | Main table 리드에 '모든 열은 최종 평가 기간(78~91일), 검증 기간(57~70일) 제외'를 명시하고 열 이름에서 (val) · (eval)을 뺌. 16쪽 비용 차이 표에서 검증 기간 열을 삭제하고 열 순서를 Main table과 같게 맞춤 | val이 검증 기간으로 오해되는 표기 제거, 주요 결과 장에는 설정 선택에 쓰지 않은 평가 결과만 제시 |
| 15 | 표 위에 '최종 평가(테스트) · 78~91일 · 세 매장군' 표기, 리드에 '테스트 결과만 수록, 검증 기간 제외' 명시, 보류 매장 · 새 매장 정의를 데이터 분할 이름(val · eval) 대신 매장 수와 사용 이력으로 서술 | Main table이 검증 점수가 아닌 최종 평가 결과임을 표에서 바로 식별 |
| 전체(약 66곳) | 리드 · 목록 · 주석의 '~했다 / ~였다 / ~이다' 문장을 간결한 명사형으로 통일. 예: 4쪽 '팀이 Gymnasium 인터페이스에 맞춰 InventoryEnv를 구현했다. reset으로 …' → 'Gymnasium 인터페이스의 InventoryEnv 자체 구현. reset: 매장·상품 선택, step: 하루 운영' | 문장형 · 명사형 혼용 제거, SLOP 주어(팀이 ~)와 서술 축약 |
| 5, 11, 15, 16, 20~27 | 평가 매장군 명칭 변경: 보류 매장 → 테스트 매장, 학습 매장의 미래 기간 → 학습 매장 이후 2주, 새 매장 → 신규 매장. 11쪽을 '학습 · 검증 · 테스트 분할'로 재구성(역할 | 매장 | 기간 | 용도), 5쪽 데이터셋 분할 표의 사용 단계를 새 명칭으로 표기 | 데이터셋 분할 이름(val · eval)과 실제 역할이 어긋나 평가 구조가 직관적이지 않았음. 논문의 학습 · 검증 · 테스트 구조로 정리 |
| 15, 16, 17 | Main table을 테스트 매장 한 열로 축소하고 GBDT Shelf-Aware 대비 차이(학습 시드 Welch 95%)와 매장 · 시드 재표집 95% 구간 열 추가. 16쪽은 테스트 매장 forest plot과 해석만 남김. 학습 매장 이후 2주 · 신규 매장 결과는 '분석 1: 개발 중 평가한 두 매장군의 결과'(17쪽)로 이동, 이후 분석 번호 하나씩 증가. 11쪽 · 5쪽의 역할 표기를 '추가 테스트'에서 '개발 중 평가'로 변경 | 두 매장군은 12월 4일 이전 버전 평가 결과를 보고 정책을 수정해 독립 테스트가 아님. Main table에는 한 번도 보지 않은 테스트 매장만 수록 |
| 18 | 학습 곡선 y축을 600~850(50 간격)에서 620~780(20 간격)으로 좁힘. 정책별 선 모양(실선 · 점선)과 마커(원 · 사각 · 삼각 · 마름모) 구분, 수집 750회 끝점에 정책명과 값 표기, GBDT Shelf-Aware 기준선은 점선 | 주황 2종 · 회색 2종 선의 구별이 어렵고 비용 차이가 작게 보였음 |

## 3차 수정 내역: RL 논문 구성 조사 반영

참고 논문: PPO(Schulman 2017), RLOO(Ahmadian 2024), DeepSeekMath(Shao 2024), Gijsbrechts 2022(MSOM), Madeka 2022(Deep Inventory Management), Henderson 2018, Agarwal 2021(rliable), Patterson 2024. 쪽 번호는 현재 판 기준이다.

| 슬라이드 | 수정 내용 | 사유 |
|---|---|---|
| 4 | '연구 질문과 주요 결과' 슬라이드 신설: 질문 5개와 답, 근거 슬라이드 | 논문은 서론 끝에 기여와 주요 결과를 먼저 밝힘(PPO, RLOO, Madeka). 이후 분석이 어느 질문에 답하는지 연결 |
| 15 | Main table을 정책 × 환경(v0 · v1 · v2) 테스트 매장 비용으로 재구성. 규칙 기반 → 수요 예측 후 발주 → 강화학습 → 참고(Hindsight Oracle) 순서의 행 묶음 | RL 논문의 main table은 행 = 방법, 열 = 환경(설정)이고 기준선 위, 제안 방법 아래, oracle은 기준점으로 분리(Madeka Table 1, RLOO Table 1) |
| 16 | 학습 시드 Welch 구간과 매장 · 시드 재표집 구간을 forest plot 옆 표로 이동 | Main table은 한 지표(비용)에 집중, 불확실성은 별도 그림 · 표로 제시(Gijsbrechts Fig. 2, rliable interval plot) |
| 17 | 환경 요소별 차이(분석 1)를 표에서 95% 구간 interval plot으로 변경, 분석 순서의 처음으로 이동. v0 · v1 테스트 매장 표는 Main table로 통합 | ablation은 main result 바로 다음에 배치, 차이와 구간은 점과 막대로 표시(Agarwal 2021 Fig. 9) |
| 18, 19, 22 | 알고리즘별 색 · 선 모양 · 마커를 모든 그림에서 통일. 19쪽 · 22쪽의 팀 matplotlib 그림을 같은 원자료로 다시 그린 덱 그림으로 교체 | 원본 그림의 RLOO-PPO 색(파랑)이 덱(주황)과 달랐고 범례가 선을 가림. 같은 알고리즘은 모든 그림에서 같은 색(조사 결론 8) |
| 20, 21, 26 | 분석 4 · 5와 결론의 수치를 학습 매장 이후 2주에서 테스트 매장으로 교체: 총비용 차이 −40.1, 용량 초과비 −14.8, 폐기비 −12.1, 고정 발주비 −11.1, 발주 횟수 8.14 vs 9.07 | Main table과 같은 평가 집합으로 분석해야 해석이 이어짐. 고수요 시나리오의 비용 역전(+106.5)은 테스트 매장에서 +53.1 [−40.8, +147.0]으로 구간이 0 포함, 결론에서 제외 |
| 21 | 분석 5 제목을 'RLOO-PPO의 적은 발주 횟수와 비용 항목별 절감'으로 변경 | Madeka 2022의 핵심 그림처럼 이긴 이유(적게 발주하고 비용 절감)를 제목에 제시 |
| 23~25 | 개발 중 평가 매장군 · 판촉 가정 · 학습량과 시드를 분석 7~9(강건성)로 묶어 뒤로 이동 | 논문은 주 결과 → ablation → 행동 분석 → 민감도 순서 |
| 27, 28 | RLOO-PPO 학습률 · 그룹 크기 sweep(부록 A)과 v1 묶음 수집 · 43~56일 평가(부록 B)를 부록으로 이동 | 논문은 hyperparameter sweep과 보조 실험을 부록에 둠(PPO 부록 A, RLOO 부록 C, Patterson 2024) |
| 7, 9 | 수요 복원식과 일별 비용식을 LaTeX(`docs/report/equations/*.tex`)로 작성해 Tectonic으로 렌더링, 글자색 #111111 · 배경 #F0F0EC(패널 색)의 SVG로 삽입. `render.sh`로 재생성 | 일반 텍스트 수식(D̂ = Y + (1 − W)·λ)은 분수 · 첨자 · 지시함수가 논문 수식과 다르게 보임 |
| 4, 11, 15 | 정책 묶음 이름을 같은 층위의 공식 용어로 통일: Rule-based Heuristic · Supervised Learning (GBDT) · Reinforcement Learning · Oracle | '규칙 기반', '수요 예측 후 발주'가 'Reinforcement Learning'과 층위가 맞지 않았음 |
| 전체 | 줄바꿈 정리: 표 머리행 줄바꿈 금지(15쪽 v1 열), 알고리즘 · 정책 묶음 이름과 [하한, 상한] 구간은 줄 중간에서 끊지 않음, 짧은 마지막 줄을 줄이는 text-wrap: pretty, 4쪽 · 9쪽 · 14쪽 · 21쪽 · 24쪽 · 25쪽 · 26쪽 문구와 열 너비 조정 | 'v1 유통기한 · 발주비 · / 용량', 'Double / DQN', '[−40.8, / +147.0]'처럼 용어와 구간이 두 줄로 나뉨 |
