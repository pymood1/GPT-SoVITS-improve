# 자체 모델 배포 및 연구 브랜치 정책

프로젝트 자체 모델 버전은 공식 GPT-SoVITS V2/V5dev 및 연구 실험 번호(v23, v24 등)와 별개입니다.

## Main — Stable V1

기존 비공개 `V5dev-practical-private.zip`을 자체 실사용 V1으로 지정합니다.

| 항목 | 값 |
|---|---|
| 검증된 런타임 | `530c5feff4ac39c30b2da30bf7298f1e77b3060b` |
| 고정 소스 브랜치 | `release/v1-runtime` (SHA로 검증) |
| 기존 GPU 검증 | [Actions 45733209444](https://github.com/pymood1/GPT-SoVITS-improve/actions/runs/45733209444) |
| 비공개 패키지 | [Kaggle output](https://www.kaggle.com/code/pymood1/gpt-sovits-research-45733209444/output) |
| 크기 | 234,376,105 bytes (14 files) |
| 기존 검증 | baseline 3/3, Mean 3/3; CER 1.61% / 0.00% (작은 smoke test) |
| 기본값 | S1v3, V5dev rank32 LoRA 0.75, FP32, 48kHz, 32 steps, CFG 1.30, Mean OFF (선택 시 0.5) |

Main은 기존 안정 WebUI/학습 트리를 유지하며 아래 고정 런타임 실행기를 통해 V1을 제공합니다. 연구 브랜치 전체를 병합하지 않습니다. 원본 ZIP은 개인 음성 및 전사문을 포함하므로 공개 GitHub에 업로드하지 않습니다.

### 실행

기존 ZIP을 개인 환경에 풀고, main에서 다음 명령을 사용합니다. Kaggle에서는 런타임을 /kaggle/tmp 아래 두고 ZIP 및 추출 파일을 비공개 경로에 둡니다.

```bash
python tools/launch_practical.py --bundle /path/to/V5dev-practical --runtime /kaggle/tmp/gsv-practical-v1 --prepare-only
```

고정 런타임에 필요한 Python/CUDA 환경 및 공식 pretrained assets를 설치한 뒤:

```bash
python tools/launch_practical.py --bundle /path/to/V5dev-practical --runtime /kaggle/tmp/gsv-practical-v1
```

기존 검증 런타임의 tools/practical_v5.py가 manifest의 파일 해시를 검사하고 추론합니다. 기본은 로컬 WebUI이며 공개 터널은 명시적 --share에서만 사용합니다. 새 실행기는 별도 GPU 재검증 대상이며 V1 패키지 자체를 수정하지 않습니다.

## Research — V2 개발

- `research/grokking-gpt-sovits-20261121`: 기반 연구 및 이전 실험.
- `research/s1-next-distillation-20261126`: 현재 S1/S2 연구(v24까지); 모든 실험 커밋, 워크플로, 결과 분석은 여기 또는 별도 research 브랜치에 유지.
- `release/v1-runtime`: V1 원본 소스 보존. 연구 커밋 금지. SHA 고정.
- `main`: 안정 배포 진입점. 검증되지 않은 연구 모델, 실험 요청, 비공개 가중치/음성은 병합 금지.

V2는 V1과 동일한 레퍼런스/문장/조건에서 직접 비교하고, 실제 청감상 노이즈와 아티팩트, 화자 재현, 내용 정확도 및 실행 가능성이 개선된 경우에만 별도 비공개 ZIP으로 승격합니다. 수치만으로 자동 승격하지 않습니다. V2 검증/패키징은 별도 브랜치에서 수행하고 통과 후 main의 배포 포인터를 PR로 갱신합니다. V1 SHA와 원본 ZIP은 롤백 기준으로 보존합니다.
