# 시연 이미지

`street.jpg`는 포트폴리오에서 모델을 시험할 수 있도록 OpenAI ImageGen으로 만든 가상의 인물과 차량 사진이다. 생성된 1536×1024 이미지를 종횡비를 유지해 1024×683 JPEG로 저장했다. [입력](street.jpg)

`street-blurred.jpg`는 아래 명령으로 만든 모델의 실제 출력이다. 신뢰도 0.25에서 얼굴과 번호판을 각 한 개 검출했다. [출력](street-blurred.jpg)

```shell
python blur.py examples/street.jpg outputs/street-blurred.jpg --show-boxes
```

<details>
<summary>입력 이미지 생성 프롬프트</summary>

A natural landscape-format daylight photograph of a fictional Korean adult wearing a dark green jacket standing beside the front of a parked silver sedan on a quiet city street. Medium-wide eye-level view. Show the person's entire sharply focused front-facing face at the left and the front grille, headlights and large rectangular white number plate reading 'DEMO 428' in black on the right, prominently within the frame. Both subjects at comparable depth, realistic proportions, attractive simple composition, warm sunlight, neutral architecture. No other people, logos, signs, overlays, privacy blur or watermarks. A single clean input photograph for a computer-vision test.

</details>
