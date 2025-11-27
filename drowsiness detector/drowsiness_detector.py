"""
drowsiness_detector.py - Wrapper class for web integration
Save this file alongside your Flask app
"""

import cv2
import cvzone
from cvzone.FaceMeshModule import FaceMeshDetector
import time
import numpy as np
import threading

try:
    import pyaudio
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False

class AlarmSound:
    def __init__(self):
        self.is_playing = False
        
    def play_alarm(self, duration=0.5, frequency=1000):
        if not AUDIO_AVAILABLE or self.is_playing:
            return
            
        self.is_playing = True
        
        def _play():
            try:
                p = pyaudio.PyAudio()
                sample_rate = 44100
                t = np.linspace(0, duration, int(sample_rate * duration))
                wave = np.sin(2 * np.pi * frequency * t) * 0.3
                wave += np.sin(2 * np.pi * frequency * 1.5 * t) * 0.3
                wave = (wave * 32767).astype(np.int16)
                
                stream = p.open(format=pyaudio.paInt16,
                              channels=1,
                              rate=sample_rate,
                              output=True)
                
                stream.write(wave.tobytes())
                stream.stop_stream()
                stream.close()
                p.terminate()
            except Exception as e:
                print(f"Audio error: {e}")
            finally:
                self.is_playing = False
        
        thread = threading.Thread(target=_play)
        thread.daemon = True
        thread.start()
    
    def play_warning(self):
        self.play_alarm(duration=0.2, frequency=800)
    
    def play_alert(self):
        self.play_alarm(duration=0.5, frequency=1200)


class DrowsinessDetector:
    def __init__(self):
        self.detector = FaceMeshDetector(maxFaces=1)
        self.cap = None
        
        # Eye landmarks
        self.leftEyeLandmarks = [22, 23, 24, 26, 110, 157, 158, 159, 160, 161, 130, 243]
        self.rightEyeLandmarks = [362, 385, 386, 387, 388, 263, 374, 380, 381, 382]
        
        # Parameters
        self.BLINK_THRESHOLD = 28
        self.DROWSY_TIME = 2.0
        self.WARNING_TIME = 1.0
        
        # State
        self.closed_start_time = None
        self.is_drowsy = False
        self.blink_count = 0
        self.last_blink_time = 0
        self.last_warning_beep = 0
        self.last_alert_beep = 0
        
        self.alarm = AlarmSound()
        
    def initialize_camera(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    def process_frame(self, frame):
        """Process a single frame and return annotated frame with state"""
        frame, faces = self.detector.findFaceMesh(frame, draw=False)
        
        state = {
            'status': 'no_face',
            'ratio': 0,
            'blink_count': self.blink_count,
            'alert_active': False,
            'closed_duration': 0,
            'face_detected': False
        }
        
        if faces:
            state['face_detected'] = True
            face = faces[0]
            
            # Draw landmarks
            for i in self.leftEyeLandmarks:
                cv2.circle(frame, face[i], 2, (255, 0, 255), cv2.FILLED)
            for i in self.rightEyeLandmarks:
                cv2.circle(frame, face[i], 2, (0, 255, 255), cv2.FILLED)
            
            # Calculate eye ratios
            topLeft = face[159]
            bottomLeft = face[23]
            leftLeft = face[130]
            rightLeft = face[243]
            lengthVerLeft, _ = self.detector.findDistance(topLeft, bottomLeft)
            lengthHorLeft, _ = self.detector.findDistance(leftLeft, rightLeft)
            ratioLeft = int((lengthVerLeft / lengthHorLeft) * 100)
            cv2.line(frame, topLeft, bottomLeft, (0, 255, 0), 2)
            cv2.line(frame, leftLeft, rightLeft, (0, 255, 0), 2)
            
            topRight = face[386]
            bottomRight = face[374]
            leftRight = face[362]
            rightRight = face[263]
            lengthVerRight, _ = self.detector.findDistance(topRight, bottomRight)
            lengthHorRight, _ = self.detector.findDistance(leftRight, rightRight)
            ratioRight = int((lengthVerRight / lengthHorRight) * 100)
            cv2.line(frame, topRight, bottomRight, (0, 255, 0), 2)
            cv2.line(frame, leftRight, rightRight, (0, 255, 0), 2)
            
            ratio = (ratioLeft + ratioRight) // 2
            state['ratio'] = ratio
            
            # Detection logic
            if ratio < self.BLINK_THRESHOLD:
                if self.closed_start_time is None:
                    self.closed_start_time = time.time()
                    if time.time() - self.last_blink_time > 0.3:
                        self.blink_count += 1
                        state['blink_count'] = self.blink_count
                        self.last_blink_time = time.time()
                else:
                    elapsed = time.time() - self.closed_start_time
                    state['closed_duration'] = elapsed
                    
                    if elapsed >= self.WARNING_TIME and elapsed < self.DROWSY_TIME:
                        state['status'] = 'warning'
                        cv2.putText(frame, "WARNING: Eyes Closing", (50, 100),
                                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 3)
                        cv2.circle(frame, (30, 30), 15, (0, 165, 255), -1)
                        
                        if time.time() - self.last_warning_beep > 0.5:
                            self.alarm.play_warning()
                            self.last_warning_beep = time.time()
                    
                    elif elapsed >= self.DROWSY_TIME:
                        state['status'] = 'drowsy'
                        state['alert_active'] = True
                        self.is_drowsy = True
                        
                        cv2.putText(frame, "DROWSINESS ALERT!", (50, 100),
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
                        cv2.putText(frame, "WAKE UP!", (50, 150),
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                        cv2.circle(frame, (30, 30), 20, (0, 0, 255), -1)
                        
                        if time.time() - self.last_alert_beep > 0.8:
                            self.alarm.play_alert()
                            self.last_alert_beep = time.time()
            else:
                if self.closed_start_time is not None:
                    if self.is_drowsy:
                        self.is_drowsy = False
                    self.closed_start_time = None
                
                state['status'] = 'awake'
                cv2.putText(frame, "AWAKE", (50, 100),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                cv2.circle(frame, (30, 30), 15, (0, 255, 0), -1)
            
            # Display info
            cv2.putText(frame, f"EAR: {ratio}", (480, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Blinks: {self.blink_count}", (480, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        else:
            cv2.putText(frame, "NO FACE DETECTED", (50, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            self.closed_start_time = None
        
        return frame, state
    
    def process_video_stream(self):
        """Generator that yields processed frames for Flask streaming"""
        self.initialize_camera()
        
        while True:
            success, frame = self.cap.read()
            if not success:
                break
            
            frame, state = self.process_frame(frame)
            yield frame, state
    
    def release(self):
        """Release camera resources"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None