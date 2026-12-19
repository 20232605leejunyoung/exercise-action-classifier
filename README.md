# 맨몸 운동 동작 분류 — Squat / Lunge / Jumping Jack

MediaPipe BlazePose 3D 키포인트로 **스쿼트 · 런지 · 점핑잭**을 구분하는 PyTorch 분류기 (AI·ML 기말 프로젝트).
스쿼트와 런지는 둘 다 "무릎을 굽혔다 펴는" 동작이라 헷갈리기 쉬운 쌍이고, 점핑잭은 팔·다리를 함께 쓰는 대조군이다.

- 학습·검증: [UCF101](https://www.crcv.ucf.edu/data/UCF101.php) (Soomro et al., 2012)의 `BodyWeightSquats`(112) · `Lunges`(127) · `JumpingJack`(123) 클립
- 테스트: 인터넷 공개 운동 영상 6개 (허리 디스크 부상으로 직접 촬영하지 못함, 학습·검증에 쓰지 않음)
- 최종 모델: 몸 기준 좌표 정규화 + 1D 시간 CNN (실험 E4) — 5겹 그룹 교차검증 영상 정확도 **0.959** (베이스라인 MLP 0.934)

## 1. 설치

Python **3.10** (수업 `environment.yml` 과 같은 버전)

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. 재실행 순서

레포에는 영상이 없고 **키포인트(npz)와 라벨(manifest)** 이 들어 있다. 따라서 3단계부터 바로 실행된다.

| 단계 | 명령 | 결과 |
|---|---|---|
| 0. 데이터 받기 *(선택)* | `python scripts/p0_download_ucf101_subset.py ucf_tmp BodyWeightSquats JumpingJack Lunges`<br>`python scripts/p0_prepare_ucf101.py ucf_tmp/UCF-101` | `data/raw_videos/<class>/*.avi`, `data/ucf101_manifest.csv` |
| 1. 키포인트 추출 *(선택)* | `python scripts/p1_1_extract_keypoints.py` | `data/raw_keypoints/<class>/*.npz` (포함됨) |
| 2. 실험 표 재현 | `python scripts/run_experiments.py` (전체 약 40분, CPU) / `python scripts/run_experiments.py E0 E4` | `results/experiments.csv`, `results/exp_*_confusion.png` |
| 3. **학습** | `python scripts/p3_train_final.py` | `checkpoints/final_model.pt`, `checkpoints/baseline_mlp.pt` (포함됨) |
| 4. 테스트 평가 | `python scripts/p1_1_extract_keypoints.py --split test`<br>`python scripts/p5_evaluate_test.py` | `results/test_predictions.csv`, `results/test_confusion_*.png` |
| 5. **데모** | `python scripts/p4_demo_video.py <영상.mp4>` 또는 `--all` | `data/output/demo/*_demo.mp4` |
| 6. 그림·보고서 | `python scripts/p6_make_figures.py`<br>`python report/build_report.py` | `results/figures/*.png`, `report/Final_Project_Report.pptx` |

- 테스트 영상은 `data/test_videos/<squat|lunge|jumping_jack>/` 에 두면 된다(폴더 이름 = 정답).
- 수업 기본 흐름(p1_2 → p2 → p3 → p4)과의 대응: 전처리·데이터셋 생성(p1_2, p2)은 `utils/action_lib.py` 의
  `body_frame`·`build_xy` 로, 학습(p3)은 `run_experiments.py`/`p3_train_final.py` 로, 예측(p4)은 `p4_demo_video.py` 로 옮겼다.
  수업 제공 원본 스크립트(`p1_create_raw_keypoints.py`, `p1_2_post_processing.py`, `p2_create_dataset.py`, `p3_train_mlp.py`, `p4_predict.py`)는 비교용으로 그대로 두었다.

## 3. 데이터

| | squat | lunge | jumping_jack |
|---|---|---|---|
| 클립 수 (UCF101) | 112 | 127 | 122 (+1 사람 미검출 제외) |
| 그룹(사람·장소) | 25 | 25 | 25 |
| 클립 길이 중앙값 (프레임, 25 fps) | 115 | 249 | 85 |
| 1회 반복 주기 중앙값 (프레임) | 41 | 74 | 29 |

- **분할**: 같은 그룹 = 같은 사람·장소·촬영 세션이므로 **그룹 단위** 5겹 교차검증(g01-05, g06-10, …).
- **입력 텐서**: `(N, 30, 99)` — 30프레임(1.2초) 창, stride 15, 33관절 × xyz.

## 4. 실험 결과 (5겹 그룹 CV × 시드 2, 영상 단위 정확도)

| ID | 바꾼 것 | 정확도 | 판단 |
|---|---|---|---|
| E0 | 제공 베이스라인 MLP (raw xyz) | 0.934 ± 0.036 | 기준 |
| E1 | + 몸 기준 좌표 정규화 | 0.934 ± 0.049 | 스쿼트↑ 점핑잭↓, 유지 |
| E2 | + 클래스 가중치 | 0.928 ± 0.045 | 효과 없음 → 되돌림 |
| E3 | 창 30 → 60 (MLP) | 0.904 ± 0.075 | 악화 → 되돌림 |
| **E4** | **MLP → 1D 시간 CNN** | **0.959 ± 0.036** | **최종** |
| E5 | E4 + 창 60 | 0.954 ± 0.038 | 효과 없음 |
| E6 | E4 + 좌우 반전 증강 | 0.958 ± 0.043 | 효과 없음 |
| E7 | E4 + 관절 visibility 입력 | 0.957 ± 0.030 | 오답이 다른 클래스로 이동 |
| E8 | E4 + 저역통과 필터 6 Hz (과제 2 후처리) | 0.956 ± 0.030 | 효과 없음 |
| A1 | E4 에서 정규화 제거 (ablation) | 0.925 ± 0.037 | 정규화가 CNN 에서 +3.4%p |

가장 자주 헷갈린 쌍은 **jumping_jack → lunge / squat**. 실패 영상을 다시 보면 대부분 MediaPipe 가 운동하는 사람이 아닌
**옆에 서 있는 사람을 추적**한 경우였다(g06, g08). 자세한 분석은 보고서 참고.

## 5. 테스트 (처음 보는 영상 6개)

허리 디스크 부상으로 직접 촬영할 수 없어, 학습·검증·설정 선택에 쓰지 않은 인터넷 공개 운동 영상 6개 (UCF101 에 없는 사람·장소·카메라). 영상 파일은 레포에 넣지 않고 키포인트만 넣었다.

| 영상 | 정답 | 최종 E4 | 베이스라인 E0 |
|---|---|---|---|
| squat_front | squat | squat (1.00) | squat (1.00) |
| squat_side | squat | squat (1.00) | squat (1.00) |
| lunge_front | lunge | lunge (1.00) | lunge (1.00) |
| lunge_side | lunge | lunge (1.00) | lunge (1.00) |
| jumping_jack_front | jumping_jack | jumping_jack (0.86) | jumping_jack (0.86) |
| jumping_jack_variants | jumping_jack | **squat (0.65)** | **squat (0.90)** |

- 영상 정확도: 최종 5/6, 베이스라인 5/6 (창 단위 0.76 vs 0.70)
- 실패 1개는 점핑잭 변형 8가지를 이어 붙인 영상 — 기본형·4번 변형만 맞히고 나머지는 스쿼트로 예측 (`results/figures/fig_test_failure.png`)
- 데모: `python scripts/p4_demo_video.py --all` → `python scripts/p7_make_demo_montage.py` (`data/output/demo/final_demo.mp4`)

테스트 영상 출처:
- 추가 예정 (영상 URL)

## 폴더 구조

```
data/raw_keypoints/<class>/*.npz   UCF101 키포인트 (BlazePose world landmark, 수업 제공 형식)
data/test_keypoints/<class>/*.npz  테스트 영상 키포인트
data/ucf101_manifest.csv           클립 ↔ 클래스 ↔ 그룹
utils/action_lib.py                전처리·특징·모델·학습/평가
scripts/                           p0 ~ p6, run_experiments.py
checkpoints/                       학습된 모델
results/                           실험 표·혼동 행렬·그림
```

## 출처

- K. Soomro, A. R. Zamir, M. Shah, *UCF101: A Dataset of 101 Human Actions Classes From Videos in The Wild*, CRCV-TR-12-01, 2012.
- MediaPipe Pose (BlazePose), Google.
