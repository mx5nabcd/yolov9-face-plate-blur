# 실험 기록과 재현 조건

유영준·배지원·장소연·김웅식, 「YOLOv9을 이용한 얼굴 및 번호판 블러 처리 모델」, 『인공지능융합기술연구』 4권 3호, 85–91쪽, 2024.

## 학습 결과

논문에 실린 학습 곡선은 YOLOv9 저장소의 **GELAN-C**로 얼굴과 번호판을 학습한 `exp19`와 일치한다. 2024년 7월 16일에 저장된 실험으로, 입력은 640×640, 배치 크기는 8, 학습 기간은 50에포크다. 초기 가중치는 `gelan-c.pt`, 최적화 알고리즘은 SGD, 초기 학습률은 0.01이다.

| 측정 대상 | mAP50 | mAP50–95 | 근거 |
| --- | ---: | ---: | --- |
| 논문 표 2에서 보고한 테스트 결과 | 0.886 | 0.544 | 논문 90쪽. 두 값을 함께 확인할 수 있는 당시 테스트 로그는 발견되지 않았다. |
| 최고 가중치의 검증 PR 곡선 | 0.913 | — | 그림 3의 범례와 일치한다. AP50은 얼굴 0.848, 번호판 0.978이다. [PR 곡선](../results/PR_curve.png) |
| 마지막 에포크의 검증 결과 | 0.91502 | 0.59291 | CSV의 마지막 행(`epoch=49`). 이 행의 precision은 0.86045, recall은 0.90924다. [50에포크 원본 로그](../results/results.csv) |

검증 PR 곡선은 학습 종료 후 코드가 최고 가중치로 검증셋을 한 번 더 평가해 만든다. CSV에는 에포크별 값이 남는다. 논문 그림 2는 아래 원본 그래프에서 `dfl_loss` 두 칸을 제외한 여덟 곡선과 일치한다. 논문에서 ‘Test Dataset Prediction’으로 표기한 그림 4는 같은 실험의 검증 배치 출력 `val_batch0_pred.jpg` 일부와 일치한다. [학습 코드](https://github.com/WongKinYiu/yolov9/blob/aa38db1c98f6852109c43f905487571735525ca4/train.py)

![GELAN-C의 50에포크 학습 및 검증 손실, precision, recall, mAP 변화](../results/results.png)

## 데이터

보관된 합본 `flpb`는 이미지마다 YOLO 형식의 라벨 파일 한 개를 갖는다. 클래스 번호는 얼굴이 0(`face`), 번호판이 1(`license`)이다. 아래의 ‘장’은 해당 클래스가 있는 이미지 수이고 ‘개’는 바운딩 박스 수다.

| 분할 | 전체 이미지 | 얼굴 이미지 | 번호판 이미지 | 얼굴 박스 | 번호판 박스 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 학습 | 850장 | 573장 | 277장 | 5,942개 | 309개 |
| 검증 | 30장 | 24장 | 6장 | 213개 | 20개 |
| 테스트 | 47장 | 24장 | 23장 | 185개 | 24개 |
| 합계 | **927장** | **621장** | **306장** | **6,340개** | **353개** |

논문 89쪽에는 얼굴 620장, 번호판 307장으로 적혀 있다. 본문의 분할은 700 / 200 / 127장으로, 합계가 1,027장이다. 위 표는 현재 보관본의 이미지와 라벨을 직접 센 값이다.

보관된 내보내기 설명서는 세 자료의 라이선스를 CC BY 4.0으로 표기한다. 얼굴 원본은 [brackets / Faces v3](https://universe.roboflow.com/brackets/faces-zdvjg/dataset/3), 번호판 원본은 [Arvind Kumar / ANPR2 v8](https://universe.roboflow.com/arvind-kumar-wjygd/anpr2-syxl7/dataset/8)이다. 합본 폴더 이름에는 `v2i`가 들어가고, 동봉 설명서에는 2024년 4월 6일 내보낸 `v1`이라고 적혀 있다. [vtec / flpb 합본](https://universe.roboflow.com/vtec/flpb) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## 녹화 영상 실험과 블러 구현

4월 실행 메모에는 YOLOv9-C를 `train_dual.py`로 200에포크 학습하는 명령이 있다. 실제 `runs/train/exp/results.csv`에는 에포크 0부터 40까지 41개 결과가 남았다. 메모에는 같은 입력 영상에 `best.pt`와 `last.pt`를 각각 적용하는 추론 명령도 있다. 두 명령의 탐지 신뢰도 임곗값은 0.1이다.

당시 구현은 `detect_dual.py`에서 탐지 좌표를 원본 프레임 크기로 복원하고, 각 상자 안의 픽셀에 OpenCV의 20×20 평균 블러를 적용한다. 수정 전후를 비교할 수 있도록 원본 커밋을 기준으로 패치를 보관했다. [연구 당시 블러 구현](../historical/detect_dual.patch)

| 논문 그림 | 가장 가까운 보관 출력 | 프레임 시점 |
| --- | --- | ---: |
| 그림 5 · 주차장 | `runs/detect/exp17/lp.mp4` | 약 9.0초 |
| 그림 6 · 야간 거리 | `runs/detect/exp14/2.mp4` | 약 6.3초 |
| 그림 7 · 상점가 | `runs/detect/exp16/4.mp4` | 약 7.3초 |

세 장면은 배경, 박스 위치, 라벨 표시를 대조해 찾았다. 이 영상들의 저장일은 2024년 4월 19일로, 7월의 GELAN-C 학습보다 앞선다. 각 영상에 사용한 가중치는 실행 기록으로 특정하기 어렵다. 논문은 녹화 영상에서 블러를 확인했고, 실시간 스트리밍은 후속 적용 대상으로 제안했다.

## GELAN-C 학습 설정 재구성

아래는 보관된 `opt.yaml`과 `hyp.yaml`에서 복원한 명령이다. 학습에는 CUDA 장치와 당시 YOLOv9 학습 코드의 PyTorch 환경이 필요하다. 당시의 정확한 패키지 버전과 난수 상태는 확인되지 않아 같은 결과값까지 보장하기는 어렵다. [원본 커밋의 설치 안내](https://github.com/WongKinYiu/yolov9/tree/aa38db1c98f6852109c43f905487571735525ca4#installation)

1. 이 저장소의 루트에서 원본 코드를 가져온다.

   ```shell
   git clone https://github.com/WongKinYiu/yolov9.git yolov9
   git -C yolov9 checkout --detach aa38db1c98f6852109c43f905487571735525ca4
   ```

2. 합본의 `train`, `valid`, `test`를 `data/flpb/` 아래에 두고 각 분할의 `images/`와 `labels/` 구조를 유지한다. 사전 학습 가중치 `gelan-c.pt`는 방금 받은 `yolov9/`에 둔다. [분할 설정](../data/flpb.yaml) · [원본 GELAN-C 가중치](https://github.com/WongKinYiu/yolov9/releases/download/v0.1/gelan-c.pt)

3. 원본 코드 폴더에서 학습한다. 아래의 `flpb-gelan-c`는 이 실행에 부여할 출력 폴더 이름이다.

   ```shell
   cd yolov9
   python train.py --weights gelan-c.pt --cfg models/detect/gelan-c.yaml --data ../data/flpb.yaml --hyp data/hyps/hyp.scratch-high.yaml --img 640 --batch-size 8 --epochs 50 --optimizer SGD --workers 8 --device 0 --seed 0 --name flpb-gelan-c
   ```

같은 원본 폴더에서 초기 YOLOv9-C 시연 코드 변경을 확인하려면 `git apply --check ../historical/detect_dual.patch`를 사용한다. GELAN-C 학습에는 이 패치를 적용할 필요가 없다.
