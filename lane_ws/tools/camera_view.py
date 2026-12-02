#!/usr/bin/env python3
"""카메라 화면만 띄워 보기 (calibrate 스크립트와 같은 설정: MJPG 640x480).

  python3 camera_view.py            # q 또는 ESC 로 종료
  python3 camera_view.py --device /dev/video1

화면 위: fps / 마지막 프레임 이후 시간. 프레임이 1초 넘게 안 오면 터미널에 기록.
"""

import argparse
import time

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='/dev/video0')
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1000)  # 멈추면 10초 대신 1초 만에 알 수 있게
    if not cap.isOpened():
        print('카메라를 못 엶:', args.device, '(다른 프로그램이 쓰는 중인지 fuser -v', args.device, ')')
        return

    t_start = time.time()
    last = time.time()
    n = 0
    fps = 0.0
    t_fps = time.time()
    while True:
        ok, frame = cap.read()
        now = time.time()
        if not ok:
            print(f'[{time.strftime("%H:%M:%S")}] 프레임 없음 {now - last:.1f}s 째 (카메라 멈춤?)')
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break
            continue
        if now - last > 1.0:
            print(f'[{time.strftime("%H:%M:%S")}] 복구: {now - last:.1f}s 동안 끊겼었음')
        last = now
        n += 1
        if now - t_fps >= 1.0:
            fps = n / (now - t_fps)
            n = 0
            t_fps = now
        cv2.putText(frame, f'{frame.shape[1]}x{frame.shape[0]}  {fps:.0f} fps  {now - t_start:.0f}s',
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow('camera', frame)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
