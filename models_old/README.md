# models_old — 예전 모델 (사용 안 함)

| 파일 | 학습 | 비고 |
|---|---|---|
| `best.pt` | 2026-11-26, tofu_v3 v4 | 좌우 뒤집기 증강 켬 (A/B 혼동 위험), `parking_obstacle` 없음 |
| `old_20261124/best.pt` | 2026-11-24 | |

지금 쓰는 모델은 `yolo_ws/model/best.pt` (2026-12-01, tofu_v3 v7, fliplr=0).
ROS `yolo_node`, `yolo_seg.py`, `drive_collect.py` 모두 `yolo_ws/model/` 을 씁니다.
