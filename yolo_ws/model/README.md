여기에 `best.pt` 를 두고 Jetson 에서 `../train/export_engine.sh` 로 변환합니다 (`../README.md`).

- `best.pt`: 지금 모델 (2026-12-01, tofu_v3 v7, fliplr=0, 19 클래스)
- `best.names`: `best.pt` 의 클래스 이름 (순서 = 클래스 번호). `yolo_seg.py`, `drive_collect.py` 가 읽음. 모델을 바꾸면 같이 바꾸기
- `best.engine` (ROS yolo_node), `best.onnx` (yolo_seg.py / drive_collect.py) 는 Jetson 에서 만들고 git 에 올리지 않습니다
  (`*.engine` 은 Jetson/TensorRT 버전에 묶임)

예전 모델은 `../../models_old/`.
