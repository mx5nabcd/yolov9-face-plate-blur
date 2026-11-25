# GELAN-C 얼굴·번호판 탐지 모델

저장소의 `blur.py`가 [gelan-c-face-license.onnx](gelan-c-face-license.onnx)를 기본으로 읽습니다. OpenCV DNN으로 CPU에서 실행할 수 있습니다. 설치와 시연 명령은 [프로젝트 README](../README.md)에 있습니다.

| 항목 | 값 |
| --- | --- |
| 학습 기록 | 2024년 7월 `runs/train/exp19`, GELAN-C, 50에포크, 배치 8 |
| 변환 원본 | `exp19/weights/best_striped.pt` (학습용 옵티마이저를 제거한 best 체크포인트) |
| 원본 SHA-256 | `23b8d496cac5fbbe180b048f001b5aa23870572cb084bdbfc90a11441e55e95a` |
| ONNX SHA-256 | `2ed82146ba2c5ea2006c51afc0a31c9a22290c59c94ce000238c277eb2b1b296` |
| 배포 파일 | 51,466,736바이트 (49.08 MiB), ONNX opset 12 |

## 입력과 출력

입력 `images`는 `float32[1, 3, 640, 640]`입니다. CLI는 프레임의 종횡비를 유지해 리사이즈하고 남은 영역을 회색(114)으로 채웁니다. 채널 순서는 RGB이고 각 픽셀값을 255로 나눕니다.

출력 `predictions`는 `float32[1, 6, 8400]`입니다. 8,400개 후보마다 앞의 네 값은 **640×640 입력 위의 중심 x, 중심 y, 너비, 높이**이고, 뒤의 두 값은 차례로 `face`와 `license`의 점수입니다. [추론 코드](../blur.py)는 점수 필터링과 클래스별 NMS를 적용하고, 선택한 상자를 원래 프레임 좌표로 되돌려 20×20 평균 블러를 적용합니다.

## 변환 검증

보관된 테스트 분할의 47장 각각에 동일한 RGB 입력을 주고, PyTorch 2.9.1 원본 모델과 OpenCV 4.9.0의 ONNX 모델이 출력한 8,400개 후보를 NMS 전에 모두 비교했습니다. CPU에서 좌표의 최대 절대차는 **0.00828픽셀 미만**, 클래스 점수의 최대 절대차는 **0.0000264 미만**이었습니다. 이 비교는 파일 변환 뒤 예측값이 얼마나 보존됐는지를 측정합니다. 논문의 탐지 성능은 [프로젝트 README](../README.md)에서 확인할 수 있습니다.

## 변환 방법

원본 체크포인트에서 GELAN-C의 단일 탐지 헤드(`DDetect`)를 평가 모드로 내보냈습니다. 추론 연산은 FP32로 유지하고, 저장 용량을 줄이기 위해 FP16으로 저장했다가 FP32로 되돌려도 모든 값이 일치하는 가중치 배열 602개만 변환했습니다. 그래프에 추가한 `Cast` 연산이 이 가중치를 연산 전에 FP32로 복원합니다. 기반 코드는 [YOLOv9 커밋 aa38db1](https://github.com/WongKinYiu/yolov9/tree/aa38db1c98f6852109c43f905487571735525ca4)에 있습니다.

<details>
<summary>원본 체크포인트에서 같은 입력·출력 형식으로 내보내기</summary>

위 커밋의 YOLOv9 작업 폴더에서 실행합니다. 이 예제에는 원본 `best_striped.pt`, YOLOv9의 의존성, PyTorch 2.9.1과 호환되는 torchvision, `onnx`가 필요합니다. 변환용 패키지는 저장소에 포함된 모델로 시연할 때에는 설치할 필요가 없습니다.

```python
import hashlib
import io
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

checkpoint = Path("best_striped.pt").read_bytes()
expected = "23b8d496cac5fbbe180b048f001b5aa23870572cb084bdbfc90a11441e55e95a"
if hashlib.sha256(checkpoint).hexdigest() != expected:
    raise ValueError("The checkpoint does not match the exp19 archive.")

model = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=False)["model"]
model = model.float().eval()
model.model[-1].export = True
image = torch.zeros(1, 3, 640, 640)
with torch.inference_mode():
    model(image)  # 640×640 입력의 앵커 좌표를 고정
    torch.onnx.export(
        model, image, "gelan-fp32.onnx", dynamo=False, opset_version=12,
        do_constant_folding=False, input_names=["images"], output_names=["predictions"],
    )

graph_model = onnx.load("gelan-fp32.onnx")
graph = graph_model.graph
casts = []
for tensor in graph.initializer:
    if tensor.data_type != TensorProto.FLOAT or len(tensor.raw_data) < 512:
        continue
    values = numpy_helper.to_array(tensor)
    half = values.astype(np.float16)
    if np.array_equal(values, half.astype(np.float32)):
        name = tensor.name
        tensor.CopyFrom(numpy_helper.from_array(half, name + "_fp16"))
        casts.append(helper.make_node("Cast", [tensor.name], [name], to=TensorProto.FLOAT))

original_nodes = list(graph.node)
del graph.node[:]
graph.node.extend(casts + original_nodes)
onnx.checker.check_model(graph_model)
onnx.save(graph_model, "gelan-c-face-license.onnx")
```

위 SHA-256은 이 저장소에 실린 파일의 식별값입니다. 그래프 노드 이름, 메타데이터, 내보내기 도구 버전에 따라 같은 예측을 내는 파일의 해시도 달라질 수 있습니다.

</details>
