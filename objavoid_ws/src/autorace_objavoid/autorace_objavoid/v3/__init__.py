"""장애물 회피 v3: LiDAR+카메라 퓨전 장애물 추적 → 5차 다항식 경로 후보 + DP → PD 추종.

ROS 와 무관한 모듈들 (pose, road, tracker, planner, controller, mission). node.py 만 ROS 를 쓴다.
설계는 Werling et al., "Optimal Trajectory Generation for Dynamic Street Scenarios in a Frenet Frame" (ICRA 2010)
의 프레네 좌표 + 다항식 궤적 생성 아이디어를 우리 센서(LiDAR /scan, 카메라 YOLO, LiDAR odom)에 맞게 새로 구현한 것.
"""
