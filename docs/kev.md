# Kev-4B 연결과 스모크

실험 상태: 서버 연결·응답 검증용 스모크. 아래 절차는 전체 검증 성능 비교와 별개다.

`inventory_sim.kev_policy.KevPolicy`는 로컬 System One 서버를 호출한다. 공개 관측만
상태로 보내고, 발주량 `0..40`의 41개 선택지 중 확률이 가장 높은 행동을 사용한다.
마지막 이틀은 모델을 호출하지 않고 0을 반환한다. 잘못된 응답, 누락된 선택지,
비정상 확률, 상태 잘림은 실패로 처리하며 다른 정책으로 대체하지 않는다.

Kev는 별도 환경에 설치한다. 검증한 공식 코드 커밋은
`65b1e763943ace53fd3a4aae00d8d08dbd849772`, 체크포인트는
`jaredpalmer/kev-4b@6cfce5c2fa4b4bd64026336ab649c5ca78857d52`이다.
스모크 시작 시 서버의 체크포인트와 기반 모델이 이 설정과 일치하는지 검사한다.
실제 테스트의 snapshot ID와 패키지 버전은
`data/kev_smoke/provenance.json`에 기록한다. 가중치·원본 데이터·실행 결과는 Git에서 제외한다.

```bash
# 이 저장소와 같은 부모 디렉터리에 공식 런타임 설치
git clone https://github.com/jaredpalmer/kev.git ../kev-runtime
git -C ../kev-runtime checkout 65b1e763943ace53fd3a4aae00d8d08dbd849772
uv sync --directory ../kev-runtime --extra serve --no-dev
uv pip install --python ../kev-runtime/.venv/bin/python -r requirements.txt

# 터미널 1: GPU 0, 루프백 전용 서버. 첫 실행은 가중치를 다운로드한다.
CUDA_VISIBLE_DEVICES=0 HF_HOME="$PWD/../kev-runtime/.hf-cache" \
  KEV_CUDA_GRAPHS=0 KEV_FUSED=0 \
  ../kev-runtime/.venv/bin/python -m kev.serve \
  --run jaredpalmer/kev-4b@6cfce5c2fa4b4bd64026336ab649c5ca78857d52 \
  --device cuda --host 127.0.0.1 --port 18009

# 터미널 2: 합성 수요 3개, 정책별 동일 초기 상태·수요 경로
../kev-runtime/.venv/bin/python -m scripts.smoke_kev \
  --output data/kev_smoke/synthetic-new.json

# 49일 경계로 적합한 리플레이가 있을 때만 실제 검증 표본 사용
../kev-runtime/.venv/bin/python -m scripts.smoke_kev \
  --replay data/processed/inventory_replay_49.parquet --limit 3 --seed 42 \
  --output data/kev_smoke/validation-new.json
```

스모크는 CBS와 짝지어 비용을 계산하고, Kev의 에피소드를 한 번 더 실행해
발주 재현성을 확인한다. 전체 14일 비용, 12회 모델 호출, 마지막 이틀의 0 발주,
41개 확률의 유효성을 검사하고 상태·선택 확률·발주·일별 비용·호출 시간을 저장한다.
할인 값은 할인 후 가격 / 정가의 비율(1.0=할인 없음, 0.9=10% 할인)로 설명한다.
중간 실패 시 `*.failed.json`에 오류·실패 단계·그때까지의 결정을 보존한다.
합성 수요나 작은 검증 표본의 비용을 전체 정책 성능으로 해석하지 않는다.
