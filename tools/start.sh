#!/usr/bin/env bash
# 대회 출발: launch 를 wait_start:=true 로 미리 띄워 두고(모델 로딩 끝날 때까지),
# 차를 출발선에 내려놓은 뒤 이 스크립트 → 바로 출발 (규칙 1번: 내려놓고 5초 안에 출발)
#   ./tools/start.sh        출발
#   ./tools/start.sh stop   정지 (mux 비활성)
set -e
[[ -n "$ROS_DISTRO" ]] || source /opt/ros/jazzy/setup.bash
val=true
[[ "$1" == "stop" ]] && val=false
ros2 topic pub --once /mux/enable std_msgs/msg/Bool "{data: $val}"
