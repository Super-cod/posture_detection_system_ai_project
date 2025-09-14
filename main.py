import cv2
import time
import math as m
import mediapipe as mp

def findDistance(x1, y1, x2, y2):
    dist = m.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    return dist

def findAngle(x1, y1, x2, y2):
    theta = m.atan2(abs(x2 - x1), abs(y1 - y2))
    degree = int(180 / m.pi) * theta
    return degree

def sendWarning():
    print("⚠️  WARNING: Bad posture detected for too long!")

good_frames = 0
bad_frames = 0
font = cv2.FONT_HERSHEY_SIMPLEX
blue = (255, 127, 0)
red = (50, 50, 255)
green = (127, 255, 0)
dark_blue = (127, 20, 0)
light_green = (127, 233, 100)
yellow = (0, 255, 255)
pink = (255, 0, 255)
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def initialize_webcam(camera_index=0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Error: Could not open webcam {camera_index}")
        for i in range(1, 4):
            print(f"Trying camera index {i}...")
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                print(f"Successfully opened camera {i}")
                break
        else:
            print("No webcam found!")
            return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap

if __name__ == "__main__":
    print("🎥 Starting Real-time Posture Detection...")
    print("📋 Instructions:")
    print("   - Sit in front of your webcam")
    print("   - Position yourself so your side profile is visible")
    print("   - Press 'q' to quit")
    print("   - Press 's' to save current frame")
    print("=" * 50)
    cap = initialize_webcam(0)
    if cap is None:
        exit()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"📊 Webcam initialized: {width}x{height} @ {fps} FPS")
    save_recording = False
    if save_recording:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_filename = f'posture_session_{timestamp}.mp4'
        video_writer = cv2.VideoWriter(output_filename, fourcc, fps, (width, height))
        print(f"💾 Recording will be saved as: {output_filename}")
    frame_count = 0
    start_time = time.time()
    print("\n🚀 Starting detection... Position yourself for side view!")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame from webcam")
            break
        frame_count += 1
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)
        display_frame = frame.copy()
        lm = results.pose_landmarks
        lmPose = mp_pose.PoseLandmark
        if lm is None:
            cv2.putText(display_frame, 'No person detected - Position yourself in frame', 
                       (10, 50), font, 0.7, red, 2)
            cv2.putText(display_frame, 'Show your side profile to the camera', 
                       (10, 80), font, 0.6, red, 2)
        else:
            l_shldr_x = int(lm.landmark[lmPose.LEFT_SHOULDER].x * w)
            l_shldr_y = int(lm.landmark[lmPose.LEFT_SHOULDER].y * h)
            r_shldr_x = int(lm.landmark[lmPose.RIGHT_SHOULDER].x * w)
            r_shldr_y = int(lm.landmark[lmPose.RIGHT_SHOULDER].y * h)
            l_ear_x = int(lm.landmark[lmPose.LEFT_EAR].x * w)
            l_ear_y = int(lm.landmark[lmPose.LEFT_EAR].y * h)
            l_hip_x = int(lm.landmark[lmPose.LEFT_HIP].x * w)
            l_hip_y = int(lm.landmark[lmPose.LEFT_HIP].y * h)
            offset = findDistance(l_shldr_x, l_shldr_y, r_shldr_x, r_shldr_y)
            if offset < 100:
                cv2.putText(display_frame, f'✓ Aligned ({int(offset)})', 
                           (w - 180, 30), font, 0.7, green, 2)
                alignment_color = green
            else:
                cv2.putText(display_frame, f'⚠ Turn sideways ({int(offset)})', 
                           (w - 200, 30), font, 0.7, red, 2)
                alignment_color = red
            neck_inclination = findAngle(l_shldr_x, l_shldr_y, l_ear_x, l_ear_y)
            torso_inclination = findAngle(l_hip_x, l_hip_y, l_shldr_x, l_shldr_y)
            cv2.circle(display_frame, (l_shldr_x, l_shldr_y), 8, yellow, -1)
            cv2.circle(display_frame, (l_ear_x, l_ear_y), 8, yellow, -1)
            cv2.circle(display_frame, (l_shldr_x, l_shldr_y - 100), 6, yellow, -1)
            cv2.circle(display_frame, (r_shldr_x, r_shldr_y), 8, pink, -1)
            cv2.circle(display_frame, (l_hip_x, l_hip_y), 8, yellow, -1)
            cv2.circle(display_frame, (l_hip_x, l_hip_y - 100), 6, yellow, -1)
            angle_text = f'Neck: {int(neck_inclination)}° | Torso: {int(torso_inclination)}°'
            if neck_inclination < 40 and torso_inclination < 10:
                bad_frames = 0
                good_frames += 1
                posture_status = "✓ GOOD POSTURE"
                status_color = light_green
                line_color = green
                cv2.putText(display_frame, posture_status, (10, 30), font, 1.0, status_color, 3)
                cv2.putText(display_frame, angle_text, (10, 60), font, 0.6, status_color, 2)
                cv2.line(display_frame, (l_shldr_x, l_shldr_y), (l_ear_x, l_ear_y), line_color, 4)
                cv2.line(display_frame, (l_shldr_x, l_shldr_y), (l_shldr_x, l_shldr_y - 100), line_color, 4)
                cv2.line(display_frame, (l_hip_x, l_hip_y), (l_shldr_x, l_shldr_y), line_color, 4)
                cv2.line(display_frame, (l_hip_x, l_hip_y), (l_hip_x, l_hip_y - 100), line_color, 4)
            else:
                good_frames = 0
                bad_frames += 1
                posture_status = "⚠ BAD POSTURE"
                status_color = red
                line_color = red
                cv2.putText(display_frame, posture_status, (10, 30), font, 1.0, status_color, 3)
                cv2.putText(display_frame, angle_text, (10, 60), font, 0.6, status_color, 2)
                cv2.line(display_frame, (l_shldr_x, l_shldr_y), (l_ear_x, l_ear_y), line_color, 4)
                cv2.line(display_frame, (l_shldr_x, l_shldr_y), (l_shldr_x, l_shldr_y - 100), line_color, 4)
                cv2.line(display_frame, (l_hip_x, l_hip_y), (l_shldr_x, l_shldr_y), line_color, 4)
                cv2.line(display_frame, (l_hip_x, l_hip_y), (l_hip_x, l_hip_y - 100), line_color, 4)
            good_time = (1 / fps) * good_frames
            bad_time = (1 / fps) * bad_frames
            if good_frames > bad_frames:
                time_text = f'Good Posture: {round(good_time, 1)}s'
                time_color = green
            else:
                time_text = f'Bad Posture: {round(bad_time, 1)}s'
                time_color = red
            cv2.putText(display_frame, time_text, (10, h - 60), font, 0.8, time_color, 2)
            if bad_time > 10:
                cv2.putText(display_frame, '🔔 POSTURE ALERT!', (10, h - 30), font, 0.8, red, 2)
                if int(bad_time) % 5 == 0:
                    sendWarning()
        if frame_count % 30 == 0:
            current_time = time.time()
            actual_fps = frame_count / (current_time - start_time)
            cv2.putText(display_frame, f'FPS: {actual_fps:.1f}', (w - 100, h - 20), 
                       font, 0.5, yellow, 1)
        cv2.putText(display_frame, "Press 'q' to quit | 's' to save frame", 
                   (10, h - 20), font, 0.5, yellow, 1)
        if save_recording:
            video_writer.write(display_frame)
        cv2.imshow('Real-time Posture Detection', display_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n👋 Quitting...")
            break
        elif key == ord('s'):
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f'posture_snapshot_{timestamp}.jpg'
            cv2.imwrite(filename, display_frame)
            print(f"📸 Frame saved as: {filename}")
    total_time = time.time() - start_time
    total_good_time = (1 / fps) * good_frames
    total_bad_time = (1 / fps) * bad_frames
    print("\n📊 Session Summary:")
    print(f"   Total session time: {total_time:.1f}s")
    print(f"   Good posture time: {total_good_time:.1f}s ({(total_good_time/total_time)*100:.1f}%)")
    print(f"   Bad posture time: {total_bad_time:.1f}s ({(total_bad_time/total_time)*100:.1f}%)")
    print(f"   Total frames processed: {frame_count}")
    cap.release()
    if save_recording:
        video_writer.release()
        print(f"💾 Recording saved as: {output_filename}")
    cv2.destroyAllWindows()
    print("✅ Cleanup complete!")
