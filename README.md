# DNTR · 미소 객체 검출 모델의 학습과 평가

스마트팩토리 프로젝트에서 [DNTR](https://github.com/hoiliu-0801/DNTR)의 특징 피라미드와 Transformer 기반 검출기를 살펴보기 위한 작업 공간입니다. 데이터 설정부터 학습과 평가까지 [MMDetection](https://github.com/open-mmlab/mmdetection) 기반 구현을 따라갈 수 있습니다.

## 코드 읽는 순서

| 단계 | 파일 | 확인할 내용 |
| --- | --- | --- |
| 데이터 | [AI-TOD 설정](mmdet-dntr/configs/_base_/datasets/aitod_detection.py) | 이미지 및 주석 디렉터리, 전처리 |
| 모델 | [DNTR 설정](mmdet-dntr/configs/aitod-dntr/aitod_DNTR_mask.py) | 기본 설정 상속, 백본과 검출 헤드 |
| 학습 | [train.py](mmdet-dntr/tools/train.py) | 모델 설정, 저장 위치, 체크포인트 |
| 평가 | [test.py](mmdet-dntr/tools/test.py) | 가중치 로딩과 경계 상자 평가 |

## 실행

[하위 프로젝트의 환경 안내](mmdet-dntr/README.md)를 참고해 MMDetection 2.x와 호환되는 PyTorch·MMCV 환경을 준비합니다. AI-TOD 데이터와 가중치는 별도로 내려받아야 합니다.

```sh
cd mmdet-dntr
python -m pip install -e .
python tools/train.py configs/aitod-dntr/aitod_DNTR_mask.py --work-dir work_dirs/dntr
```

이미 가중치가 있다면 학습을 건너뛰고 다음 명령의 가중치 경로를 실제 파일로 교체합니다.

```sh
python tools/test.py configs/aitod-dntr/aitod_DNTR_mask.py work_dirs/dntr/latest.pth --eval bbox
```

여러 크기의 표본을 반복 평가하는 스크립트는 [onlydntr](https://github.com/skku970412/onlydntr)에서, AI-TODv2의 50장 평가 기록은 [별도 실험 저장소](https://github.com/skku970412/dntr_doligo_doligo)에서 볼 수 있습니다.

## 원 논문의 비교 자료

아래 표는 [DNTR 원본 구현](https://github.com/hoiliu-0801/DNTR)에 수록된 수치입니다. 이 저장소에서 실행한 평가와 구분해 보세요.

<details>
<summary>AI-TOD와 VisDrone의 원 논문 성능표</summary>

표 1. **학습 데이터:** AI-TOD trainval, **평가 데이터:** AI-TOD test, 36 epoch (FRCN은 Faster R-CNN, DR은 DetectoRS).

|Method | Backbone | mAP | AP<sub>50</sub> | AP<sub>75</sub> |AP<sub>vt</sub> | AP<sub>t</sub>  | AP<sub>s</sub>  | AP<sub>m</sub> |
|:---:|:---:|:---:|:---:|:---:|:---:|:---: |:---: |:---: |
FRCN | R-50 | 11.1 | 26.3 | 7.6 | 0.0 | 7.2 | 23.3 | 33.6 | 
ATSS | R-50 | 12.8 | 30.6 | 8.5 | 1.9 | 11.6 | 19.5 | 29.2 | 
ATSS w/ DN-FPN | R-50 | 17.9 | 41.0 | 12.9 | 3.7 | 16.4 | 25.3 | 35.0 |
NWD-RKA | R-50 | 23.4 | 53.5 | 16.8 | 8.7 | 23.8 | 28.5 | 36.0 |
DNTR | R-50 | 26.2 | **56.7** | 20.2 | 12.8 | 26.4 | 31.0 | 37.0 | 
DNTR (New) | R-50 | **27.2** | 56.3 | **21.8** | **15.2** | **27.4** | **31.9** | **38.5** |

표 2. **학습 데이터:** VisDrone train, **검증 데이터:** VisDrone val, 12 epoch 기준.

|Method | Backbone |AP| AP<sub>50</sub> | AP<sub>75</sub> |
|:---:|:---:|:---:|:---:|:---:|
DNTR | R-50 | 34.4 | 57.9 | 35.3 |
UFPMP w/o DN-FPN| R-50 | 36.6 | 62.4 | 36.7 |
UFPMP w/ DN-FPN | R-50 | **37.8** | **62.7** | **38.6** |

</details>

[논문](https://arxiv.org/abs/2406.05755) · [모델 구조 PDF](dnfpn_v2.pdf) · [데이터 안내](https://drive.google.com/drive/folders/1CowS5BrujefWQxxlmOFfUuLOfUUm8w6U?usp=sharing) · [사전 학습 가중치](https://drive.google.com/drive/folders/1i0mYPQ3Cz_k4iAIvSwecwpWMX_wivxzY)

<details>
<summary>DNTR 및 DQ-DETR 인용 정보</summary>

```bibtex
@ARTICLE{10518058,
  author={Liu, Hou-I and Tseng, Yu-Wen and Chang, Kai-Cheng and Wang, Pin-Jyun and Shuai, Hong-Han and Cheng, Wen-Huang},
  journal={IEEE Transactions on Geoscience and Remote Sensing}, 
  title={A DeNoising FPN With Transformer R-CNN for Tiny Object Detection}, 
  year={2024},
  volume={62},
  number={},
  pages={1-15},
}

@InProceedings{huang2024dq,
author={Huang, Yi-Xin and Liu, Hou-I and Shuai, Hong-Han and Cheng, Wen-Huang},
title={DQ-DETR: DETR with Dynamic Query for Tiny Object Detection},
booktitle={European Conference on Computer Vision},
pages={290--305},
year={2025},
organization={Springer}
}
```

</details>
