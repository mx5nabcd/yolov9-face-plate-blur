# YOLOv9 기반 얼굴·번호판 블러 처리

녹화 영상에서 얼굴과 차량 번호판을 검출하고 해당 영역에만 블러를 적용하는 모델을 공동 연구했습니다. GELAN-C에 두 클래스를 학습시켰으며, 공개한 ONNX 모델로 사진이나 영상을 CPU에서 처리할 수 있습니다. [제1저자 논문 · 인공지능융합기술연구, 2024](https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART003146887)

| 입력 | 모델 출력 |
| :---: | :---: |
| ![시연용 합성 거리 사진](examples/street.jpg) | ![얼굴과 번호판에 블러를 적용한 모델 출력](examples/street-blurred.jpg) |

왼쪽은 시연을 위해 생성한 합성 이미지입니다. 오른쪽은 모델이 얼굴과 번호판을 각각 한 개씩 찾아 20×20 평균 블러를 적용한 결과입니다.

## 구현 및 평가

입력의 종횡비를 유지해 640×640으로 변환하고, 클래스별로 겹치는 탐지 상자를 제거합니다. 남은 상자를 원본 좌표로 복원해 해당 영역에만 OpenCV 블러를 적용합니다. 간판처럼 번호판과 형태가 비슷한 물체를 오탐하는 사례도 관찰했습니다.

| 평가 대상 | mAP@0.50 | mAP@0.50:0.95 |
| --- | ---: | ---: |
| 논문에 보고한 테스트 결과 | **0.886** | **0.544** |
| GELAN-C 최고 체크포인트 · 검증 | 0.913 | — |
| GELAN-C 마지막 에포크 · 검증 | 0.91502 | 0.59291 |

### 얼굴과 번호판의 탐지 성능

![검증 데이터에서 얼굴·번호판의 정밀도–재현율 곡선](results/PR_curve.png)

| 클래스 | 검증 이미지 수 | 검증 정답 상자 수 | AP@0.50 |
| --- | ---: | ---: | ---: |
| 얼굴 | 24 | 213 | 0.848 |
| 번호판 | 6 | 20 | 0.978 |

곡선은 최고 체크포인트를 검증한 결과입니다. 이 검증셋에서는 번호판의 AP가 더 높았지만, 번호판이 등장하는 이미지는 6장이었습니다.

### 학습 경과

![50에포크 동안의 학습·검증 손실과 정밀도, 재현율, mAP 변화](results/results.png)

640×640 이미지로 50에포크 학습했습니다. 마지막 에포크에 두 클래스의 검증 정밀도는 0.86045, 재현율은 0.90924였습니다. [에포크별 수치](results/results.csv) · [학습 데이터와 실험 설정](docs/experiments.md) · [모델 입출력 사양](models/README.md)

## 실행 방법

Python 3.12 환경에서 아래 명령을 실행합니다. ONNX 모델과 예시 이미지가 저장소에 포함되어 있습니다.

```shell
python -m pip install -r requirements.txt
python blur.py examples/street.jpg outputs/street-blurred.jpg --show-boxes
```

영상 파일을 입력하면 원래 프레임률을 유지한 무음 MP4를 저장합니다. `--show-boxes`를 생략하면 블러만 표시합니다. 탐지 신뢰도 기준은 `--conf`(기본 0.25), 클래스별 NMS 기준은 `--iou`(기본 0.45)로 조정합니다.

```shell
python blur.py inputs/drive.mp4 outputs/drive-blurred.mp4
```

탐지 모델은 [YOLOv9](https://github.com/WongKinYiu/yolov9/tree/aa38db1c98f6852109c43f905487571735525ca4)을 기반으로 합니다. [원본 라이선스](LICENSE-YOLOv9.md) · [학습 데이터 출처](docs/experiments.md#데이터)
