# 얼굴·번호판 탐지 실험

## 탐지 성능

| 평가 대상 | mAP@0.50 | mAP@0.50:0.95 |
| --- | ---: | ---: |
| 논문 표 2의 테스트 결과 | 0.886 | 0.544 |
| GELAN-C 최고 체크포인트의 검증 결과 | 0.913 | — |

검증 데이터에서 클래스별 AP@0.50은 얼굴 **0.848**, 번호판 **0.978**이었습니다. 번호판이 포함된 검증 이미지는 6장으로, 번호판에 대한 결과를 해석할 때 이 표본 크기를 고려해야 합니다. [검증 PR 곡선](../results/PR_curve.png) · [에포크별 학습 로그](../results/results.csv) · [논문](https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART003146887)

![50에포크 동안의 GELAN-C 학습 손실 및 검증 성능](../results/results.png)

## 데이터

얼굴과 번호판의 바운딩 박스를 YOLO 형식으로 학습했습니다. 다음은 GELAN-C 학습 자료의 실제 분할입니다. 논문 본문에 기재된 분할과는 차이가 있습니다.

| 분할 | 전체 이미지 | 얼굴 포함 이미지 | 번호판 포함 이미지 | 얼굴 상자 | 번호판 상자 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 학습 | 850 | 573 | 277 | 5,942 | 309 |
| 검증 | 30 | 24 | 6 | 213 | 20 |
| 테스트 | 47 | 24 | 23 | 185 | 24 |
| **합계** | **927** | **621** | **306** | **6,340** | **353** |

원본은 brackets의 [Faces v3](https://universe.roboflow.com/brackets/faces-zdvjg/dataset/3)와 Arvind Kumar의 [ANPR2 v8](https://universe.roboflow.com/arvind-kumar-wjygd/anpr2-syxl7/dataset/8)입니다. 두 자료를 얼굴(0)과 번호판(1)으로 구성한 [vtec의 flpb 데이터셋](https://universe.roboflow.com/vtec/flpb)을 사용했습니다. 데이터 배포본의 라이선스는 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)입니다.

## GELAN-C 학습 설정

640×640 입력, 배치 크기 8, 50에포크로 학습했습니다. SGD를 사용했고 초기 학습률은 0.01입니다. CUDA 장치에서 다시 학습하려면 다음 명령으로 학습 코드를 준비합니다.

```shell
git clone https://github.com/WongKinYiu/yolov9.git yolov9
git -C yolov9 checkout --detach aa38db1c98f6852109c43f905487571735525ca4
```

[원본 설치 안내](https://github.com/WongKinYiu/yolov9/tree/aa38db1c98f6852109c43f905487571735525ca4#installation)에 따라 학습 환경을 구성합니다. 데이터의 `train/`, `valid/`, `test/`를 `data/flpb/` 아래에 두고, [사전 학습 가중치](https://github.com/WongKinYiu/yolov9/releases/download/v0.1/gelan-c.pt)를 `yolov9/gelan-c.pt`에 저장합니다.

```shell
cd yolov9
python train.py --weights gelan-c.pt --cfg models/detect/gelan-c.yaml --data ../data/flpb.yaml --hyp data/hyps/hyp.scratch-high.yaml --img 640 --batch-size 8 --epochs 50 --optimizer SGD --workers 8 --device 0 --seed 0 --name flpb-gelan-c
```
