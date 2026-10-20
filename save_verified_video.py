# save_verified_video.py

import os
import time
import cv2
import numpy as np

# 기존 스크립트에서 파이프라인, 디버그 렌더러, 기본 설정을 임포트
from verify_video_edge import CONFIG, TactilePipeline, draw_debug, summarize


def run_and_save(video_path: str, output_path: str = "output_verified.mp4"):
    cfg = CONFIG.copy()
    cfg["SOURCE"] = video_path
    cfg["DEBUG_SHOW"] = True

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[오류] 입력 영상을 열 수 없습니다: {video_path}")
        return

    # 원본 비디오 속성 추출
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or np.isnan(fps):
        fps = 30.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ret, first_frame = cap.read()
    if not ret:
        print("[오류] 첫 프레임을 읽을 수 없습니다.")
        cap.release()
        return

    # draw_debug()에서 출력하는 해상도 계산 (DISP_H = 540 기준 비율 유지)
    disp_h = 540
    fh, fw = first_frame.shape[:2]
    s = disp_h / fh
    disp_w = int(fw * s)

    # 비디오 라이터(VideoWriter) 설정 (mp4v 코덱 사용)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (disp_w, disp_h))

    # 파이프라인 초기화 및 프레임별 탐지 주기(Stride) 설정
    pipe = TactilePipeline(cfg)
    step = fps / cfg["DETECT_PER_SEC"]
    next_detect_idx = 0.0

    # 첫 프레임 처리
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_idx = 0
    last_res = None

    win_name = "Saving Verified Video"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    print(f"[시작] '{video_path}' 처리 및 저장 시작 -> '{output_path}'")
    print(f"[정보] 해상도: {disp_w}x{disp_h} | FPS: {fps:.1f} | 총 프레임: {total_frames}")

    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 초당 탐지 주기(예: 4Hz)에 도달했을 때만 딥러닝 추론 및 기하 분석 수행
        if frame_idx >= next_detect_idx:
            last_res = pipe.process(frame)
            next_detect_idx += step

            msg = summarize(last_res)
            print(f"[{frame_idx:05d}/{total_frames}] {msg}")

        # 분석 결과 오버레이 합성 프레임 생성
        if last_res is not None:
            vis_frame = draw_debug(frame, last_res)
        else:
            vis_frame = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)

        # 1. 파일에 프레임 쓰기
        out.write(vis_frame)

        # 2. 실시간 모니터링 화면 출력
        cv2.imshow(win_name, vis_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("\n[알림] 사용자에 의해 저장이 중단되었습니다.")
            break

        frame_idx += 1

    # 자원 해제
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    elapsed = time.time() - start_time
    print(f"\n[완료] 총 소요 시간: {elapsed:.1f}초")
    print(f"[저장 완료] 결과 파일: {os.path.abspath(output_path)}")


if __name__ == "__main__":
    # 처리할 입력 동영상 경로와 저장할 파일명 설정
    INPUT_VIDEO = "test_video/test_walking_30fps_5.mp4"
    OUTPUT_VIDEO = "test_video/output_walking_5_verified.mp4"

    run_and_save(INPUT_VIDEO, OUTPUT_VIDEO)