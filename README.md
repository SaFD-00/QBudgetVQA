# QBudgetVQA

2026-2학기 멀티모달인공지능특론 수업의 프로젝트입니다. 중간 과제에서 고정된 Qwen3-VL-2B-Instruct로 고해상도 이미지의 객관식 질문에 답하고, 문항당 평균 시각 토큰 예산 안에서 정확도를 높였습니다.

## 결과

공식 HR-Bench 4K의 200개 기본 질문을 네 가지 선택지 순서로 각각 평가했습니다. 예산별 800개 문항의 전체 모델 호출에서 소비한 시각 토큰을 합산했습니다.

| 예산 | 정답 / 전체 | 정확도 | 평균 시각 토큰 / 한도 | 호출 / 문항 | Global 대비 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2K | 544 / 800 | **68.00%** | 2,043.95 / 2,048 | 2 | +4.00%p |
| 4K | 573 / 800 | **71.625%** | 4,071.32 / 4,096 | 3 | +3.50%p |

두 설정 모두 과제의 주 정확도 목표인 68%와 71%를 충족했습니다. 같은 800개 문항에서 global baseline은 각각 64.00%와 68.125%였습니다. Single / cross-instance 정확도는 2K에서 73.00% / 63.00%, 4K에서 82.00% / 61.25%였습니다.

## 추론 레시피

- **2K** · 질문에 텍스트나 표지판 등의 읽기 단서가 있으면 전역 이미지에 최대 2,304개, 그 외에는 2,000개 시각 토큰을 배정합니다. 첫 호출은 최대 96개 텍스트 토큰의 관찰문을 생성합니다. 독립된 답변 줄을 제거한 뒤 텍스트 Reader가 A–D 중 하나를 선택합니다.
- **4K** · 최대 4,096개 시각 토큰으로 전역 이미지를 관찰합니다. 최대 160개 텍스트 토큰의 관찰문을 정리해 텍스트 Reader에 전달합니다. 관찰문을 `N/A`로 바꾼 별도 prior 호출을 수행하고, `argmax(reader_logits − 0.5 × prior_logits)`로 답을 고릅니다.

![개발 문항에서 전역 baseline과 2K Reader가 각각 B와 C를 예측한 실측 추론 예시](assets/vqa-example.png)

위 개발 사례에서 정답은 C였습니다. 그림은 보고서에 기록된 질문과 예측을 도식화했습니다. 다른 개발 사례에서는 작은 라벨의 문구를 읽지 못해 Reader가 오답으로 바뀌었습니다.

## 실험과 재현

같은 개발셋 160개에서 전역 관찰, 2×2 타일, 질문 기반 crop, 관찰문 기반 Reader와 prior 보정을 비교했습니다. 2K에서 초기 global은 113/160, 고정 해상도 clean96 Reader는 123/160, 선택한 질문별 해상도 Reader는 125/160이었습니다. 4K에서 clean160 Reader는 134/160, prior 보정 추가 설정은 135/160이었습니다. 개발 결과로 최종 설정을 고정한 뒤 공식 점수를 집계했습니다. 내부 640개 문항은 모델 개발 중 앞선 평가에서 이미 관측된 범위입니다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock
python scripts/prepare_assets.py
python scripts/prepare_data.py
```

[2K·4K 실행 절차와 고정 설정](docs/reproduction.md) · [측정 환경](docs/environment.json)

[HR-Bench](https://huggingface.co/datasets/DreamMr/HR-Bench) · [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
