
from flask import Flask, render_template, Response, jsonify
from flask_cors import CORS
import cv2
import threading
import time

app = Flask(__name__)
CORS(app)

# Global variables
camera_lock = threading.Lock()
detection_state = {
    'status': 'awake',
    'ratio': 0,
    'blink_count': 0,
    'alert_active': False,
    'closed_duration': 0,
    'face_detected': True
}

# Import your drowsiness detection module
try:
    # Assuming your code is in drowsiness_detector.py
    # We'll extract the detection logic as a reusable function
    from drowsiness_detector import DrowsinessDetector
    detector = DrowsinessDetector()
except ImportError:
    print("Note: Create a drowsiness_detector.py with your detection class")
    detector = None

def generate_frames():
    """Generator function for video streaming"""
    global detection_state
    
    if detector is None:
        # Fallback if detector module not found
        cap = cv2.VideoCapture(0)
        while True:
            success, frame = cap.read()
            if not success:
                break
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    else:
        # Use your detector
        for frame, state in detector.process_video_stream():
            detection_state.update(state)
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def get_status():
    """API endpoint for detection status"""
    return jsonify(detection_state)

@app.route('/stats')
def get_stats():
    """API endpoint for detection statistics"""
    stats = {
        'total_blinks': detection_state['blink_count'],
        'current_status': detection_state['status'],
        'alert_active': detection_state['alert_active'],
        'face_detected': detection_state['face_detected']
    }
    return jsonify(stats)

if __name__ == '__main__':
    print("Starting Drowsiness Detection Web Server...")
    print("Open http://localhost:5000 in your browser")
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)