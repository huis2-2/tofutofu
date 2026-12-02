#!/usr/bin/env bash
# Jetson Orin Nano 에서 실행: best.pt → TensorRT FP16 엔진 (ROS yolo_node)
#                              + best.onnx (OpenCV DNN 용: yolo_seg.py, drive_collect.py)
# 사용법: ./export_engine.sh [model_dir]
set -euo pipefail
dir="${1:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../model" && pwd)}"
cd "$dir"
yolo export model=best.pt format=engine half=True imgsz=640 device=0 simplify=True workspace=2
# 엔진 변환이 중간 산물로 남긴 onnx 를 OpenCV DNN 이 읽기 쉬운 설정으로 다시 만든다
yolo export model=best.pt format=onnx imgsz=640 opset=12 simplify=True
ls -lh best.engine best.onnx best.names
