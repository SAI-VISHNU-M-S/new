import cv2
import mediapipe as mp
import numpy as np
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    """Calculates the angle between three points (Shoulder, Elbow, Wrist)."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle

def detect_shot_type(avg_angle):
    """Classifies the shot based on elbow extension logic."""
    if avg_angle > 158:
        return "Cover / Straight Drive"
    elif 140 <= avg_angle <= 158:
        return "Defensive Stroke"
    else:
        return "Pull / Cut Shot"

def process_video(video_path, output_path, report_path):
    """Processes video, draws skeletal overlay, and calculates biomechanics."""
    cap = cv2.VideoCapture(video_path)
    
    # Get video properties
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = int(cap.get(cv2.CAP_PROP_FPS))
    if fps == 0: fps = 30 # Fallback for certain metadata-less videos

    # --- CRITICAL FIX FOR WEB PLAYBACK ---
    # 'avc1' is the H.264 codec required by Chrome, Safari, and Mobile Browsers
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Fallback logic if avc1 fails to initialize on your specific Linux setup
    if not out.isOpened():
        print("AVC1 Codec failed, falling back to MP4V (Note: May not play in browser)")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    angles = []
    frames_processed = 0
    
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frames_processed += 1
            # Convert BGR to RGB for MediaPipe
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image)
            # Convert back to BGR for OpenCV Writing
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            if results.pose_landmarks:
                # Draw skeleton on frame
                mp_drawing.draw_landmarks(
                    image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(0,0,255), thickness=2, circle_radius=2)
                )
                
                landmarks = results.pose_landmarks.landmark
                try:
                    # MediaPipe Landmarks: 11=Shoulder, 13=Elbow, 15=Wrist
                    s = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
                    e = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
                    w = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x, landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
                    
                    angle = calculate_angle(s, e, w)
                    if 10 < angle < 180:
                        angles.append(angle)
                except Exception:
                    pass
            
            out.write(image)
            
    cap.release()
    out.release()
    
    # Metrics Calculation
    avg_angle = int(np.mean(angles)) if angles else 0
    shot_name = detect_shot_type(avg_angle)
    
    # Threshold logic: Drives require higher extension (>145) to be 'Compact'
    threshold = 145 if "Drive" in shot_name else 120
    is_compact = avg_angle > threshold
    
    feedback = [
        f"Detected Shot: {shot_name}",
        f"Average Elbow Extension: {avg_angle}°",
        f"Posture Status: {'COMPACT' if is_compact else 'COLLAPSED'}",
        f"Total Frames Analyzed: {frames_processed}"
    ]

    if not is_compact:
        feedback.append("CORRECTION: Your lead arm is 'winging'. Tuck the elbow closer to the body line.")
    else:
        feedback.append("COACHING: Excellent form. You are maintaining professional body-line compactness.")

    generate_pdf(report_path, feedback, avg_angle, frames_processed)
    return bool(is_compact), feedback

def generate_pdf(path, feedback, avg_angle, frames):
    """Generates the technical PDF report."""
    try:
        c = canvas.Canvas(path, pagesize=letter)
        c.setFont("Helvetica-Bold", 20)
        c.drawString(100, 750, "Cricket AI: Biomechanical Report")
        c.setFont("Helvetica", 12)
        c.drawString(100, 720, f"Analysis Scope: {frames} frames")
        c.drawString(100, 700, f"Average Posture Angle: {avg_angle}°")
        
        y = 650
        c.setFont("Helvetica-Bold", 14)
        c.drawString(100, y, "Coaching Corrections & Insights:")
        y -= 30
        c.setFont("Helvetica", 11)
        for item in feedback:
            c.drawString(110, y, f"• {item}")
            y -= 25
        c.save()
    except Exception as e:
        print(f"PDF Error: {e}")