# YOLOv9을 이용한 얼굴 및 번호판 블러 처리

거리 영상에서 카메라 앞을 지나는 사람의 얼굴과 차량 번호판을 찾아 블러 처리하는 컴퓨터 비전 프로젝트다. 2024년 건양대학교 인공지능학과 공동 연구에서 얼굴·번호판 두 클래스를 학습하고 녹화 영상에 적용했다. 이 저장소에서는 당시 학습한 GELAN-C 모델을 CPU에서 바로 실행할 수 있다. [논문 보기 · KCI](https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART003146887)

| 입력 | 모델 출력 |
| :---: | :---: |
| ![가상의 인물과 번호판이 보이는 예시 입력](examples/street.jpg) | ![얼굴과 번호판에 블러를 적용하고 탐지 상자를 표시한 결과](examples/street-blurred.jpg) |

왼쪽은 시연용으로 생성한 사진이다. 오른쪽은 이 저장소의 모델이 얼굴 한 개와 번호판 한 개를 찾아 각 영역에 20×20 평균 블러를 적용한 결과다. 상자의 숫자는 해당 탐지의 신뢰도다. [예시 이미지 생성 기록](examples/README.md)

## 실행

Python 3.12 환경에서 다음 두 줄로 위 결과를 재현할 수 있다. 추론에 필요한 ONNX 모델이 저장소에 들어 있다.

```shell
python -m pip install -r requirements.txt
python blur.py examples/street.jpg outputs/street-blurred.jpg --show-boxes
```

녹화 영상은 첫 번째 경로에 원하는 파일을 지정한다. 기본 출력에는 블러만 적용되며, MP4는 입력의 프레임률을 사용해 무음으로 저장된다.

```shell
python blur.py inputs/drive.mp4 outputs/drive-blurred.mp4
```

`--show-boxes`를 붙이면 검출 위치와 신뢰도를 확인할 수 있다. `--conf`는 탐지 신뢰도 하한(기본 0.25), `--iou`는 같은 클래스에서 겹치는 상자를 정리하는 기준(기본 0.45)이다. [추론 코드](blur.py) · [모델 사양 및 검증](models/README.md)

## 연구 결과

| 구분 | 결과 | 해석 |
| --- | --- | --- |
| 논문 표 2 · 테스트 | mAP50 **0.886**, mAP50–95 **0.544** | 논문에 보고된 수치다. 해당 측정의 원본 테스트 로그는 보관 자료에서 확인되지 않았다. |
| 보관 모델 · 검증 | mAP50 **0.913** | GELAN-C 최고 가중치의 검증 결과다. 얼굴 AP50은 **0.848**, 번호판 AP50은 **0.978**이다. [PR 곡선](results/PR_curve.png) |

GELAN-C는 이미지 640×640, 배치 8로 50에포크 학습했다. 보관 데이터는 학습 850장, 검증 30장, 테스트 47장으로 총 927장이다. 검증셋 중 번호판 이미지는 6장이다. 논문에도 간판처럼 번호판과 모양이 비슷한 물체를 오탐하는 사례가 등장한다. [학습 곡선](results/results.png) · [에포크별 수치](results/results.csv) · [데이터 집계와 논문 대조](docs/experiments.md)

## 구현과 자료

- **연구 당시 구현**은 YOLOv9의 탐지 상자를 원본 프레임 좌표로 복원한 뒤 OpenCV로 그 영역에만 블러를 적용한다. 논문의 거리 영상과 대응하는 4월 시연 기록, 7월의 GELAN-C 학습 기록을 각각 정리했다. [당시 코드 변경분](historical/detect_dual.patch) · [실험 및 학습 재현 문서](docs/experiments.md)
- **포트폴리오 실행 코드**는 7월 실험의 가중치를 ONNX로 읽는다. 프레임의 종횡비를 유지해 640×640 입력을 만들고, 얼굴과 번호판별로 중복 탐지를 제거한 뒤 원래 해상도에서 블러를 적용한다. [구현](blur.py)
- **논문**은 유영준·배지원·장소연·김웅식의 「YOLOv9을 이용한 얼굴 및 번호판 블러 처리 모델」, 『인공지능융합기술연구』 4권 3호, 85–91쪽에 게재되었다. 연구에서 검증한 범위는 녹화 영상이며, 실시간 스트리밍은 후속 적용 대상으로 제안했다. [KCI 서지 정보](https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART003146887)
- **코드와 데이터 출처**는 WongKinYiu의 YOLOv9 구현과 Roboflow의 얼굴·번호판 데이터다. 원본 코드의 GPLv3 전문과 데이터별 출처를 함께 제공한다. [YOLOv9 원본 커밋](https://github.com/WongKinYiu/yolov9/tree/aa38db1c98f6852109c43f905487571735525ca4) · [원본 라이선스](LICENSE-YOLOv9.md) · [데이터 출처](docs/experiments.md#데이터)
