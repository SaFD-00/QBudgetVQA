# QBudgetVQA 재현

README의 설치와 자산 준비를 먼저 실행합니다. `prepare_assets.py`는 모델과 HR-Bench 4K 데이터 revision을 고정하고 parquet의 SHA-256을 확인합니다. `prepare_data.py`가 공식 800개 문항과 평가 이미지를 준비합니다. 측정은 Ubuntu, Python 3.12.3, RTX 5090, PyTorch 2.13.0+cu130, Transformers 4.57.1에서 BF16·SDPA·greedy로 수행했습니다.

## 공식 800개 문항 실행

| 조건 | 선택한 설정 | GPU 구성 |
| --- | --- | --- |
| 2K | [question_route_clean_balanced96_2k.yaml](../runs/source_snapshots/d30592b6549ab22ee6d5522fa0f7a11900639e9cd08885d1f1e30450ef5f488a/configs/question_route_clean_balanced96_2k.yaml) | RTX 5090 한 대, 단일 shard |
| 4K | [calibrated_clean_half_4k.yaml](../runs/source_snapshots/5175002a62f6e21d904bd8a6e0ea7ba6bb0253413a79b69d9765019bb7904844/configs/calibrated_clean_half_4k.yaml) | RTX 5090 두 대, 두 shard |

각 디렉터리 이름은 측정에 사용한 `src/`와 `prompts/`의 소스 지문입니다. 2K에서 두 GPU로 나누면 첫 shard의 평균이 2,049.145개로 실행기의 shard 예산을 넘습니다. 단일 shard는 800개 전체에 평균 한도 2,048개를 적용합니다. 4K 최종 수치는 같은 소스·설정·데이터의 앞선 전체 실행을 재검증한 값입니다.

```bash
ROOT="$(pwd -P)"
MANIFEST="$ROOT/data/hrbench/manifest.jsonl"
RUN_ROOT="$(mktemp -d "$ROOT/runs/reproduction.XXXXXX")"
SOURCE_2K="$ROOT/runs/source_snapshots/d30592b6549ab22ee6d5522fa0f7a11900639e9cd08885d1f1e30450ef5f488a"
SOURCE_4K="$ROOT/runs/source_snapshots/5175002a62f6e21d904bd8a6e0ea7ba6bb0253413a79b69d9765019bb7904844"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1

(
  cd "$SOURCE_2K"
  CUDA_VISIBLE_DEVICES=0 python -m src.run \
    --config configs/question_route_clean_balanced96_2k.yaml \
    --manifest "$MANIFEST" --run-dir "$RUN_ROOT/2k" --split all --shard 0/1
  python -m src.merge_results --run-dir "$RUN_ROOT/2k" --shards 1
  python -m src.evaluate --manifest "$MANIFEST" \
    --predictions "$RUN_ROOT/2k/merged.jsonl" --output "$RUN_ROOT/2k/metrics.json"
)

(
  cd "$SOURCE_4K"
  python scripts/run_two_gpu.py \
    --config configs/calibrated_clean_half_4k.yaml \
    --manifest "$MANIFEST" --run-dir "$RUN_ROOT/4k" --split all --gpus 0 1
)
```

## 계측과 검증

시각 토큰은 고정 processor의 실제 `image_grid_thw`에서 `T × H × W / merge_size²`로 계산합니다. 같은 질문의 네 선택지 순서는 독립적으로 실행합니다. 텍스트 전용 호출은 시각 토큰 0으로 기록하고 호출 횟수·텍스트 토큰·latency 집계에는 포함합니다. 두 최종 조건의 누적 시각 토큰은 각각 1,635,160개와 3,257,056개입니다. 실행기와 평가기는 `metrics.json`에 완전성·비용·목표 충족 여부를 남깁니다.

모델과 데이터 준비 없이 실행기·정책의 단위 테스트를 확인합니다.

```bash
python -m pytest -q
```

원 제출용 결과 검증은 수업 제출 묶음에 포함된 source ZIP과 results ZIP을 함께 풉니다. 해당 source ZIP의 `docs/submission-reproduction.md`에 저장된 결과를 GPU 실행 없이 재검증하는 절차가 있습니다.
