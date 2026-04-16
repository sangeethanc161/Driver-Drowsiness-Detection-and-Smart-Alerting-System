import cv2
from ultralytics import YOLO
import numpy as np
from threading import Thread, Lock
import time

class ThreadedCamera:
    def __init__(self, ip_address):
        self.capture = cv2.VideoCapture(f"http://{ip_address}:8080/video")
        # Attempt to reduce buffer size for lower latency
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        self.thread = None
        self.status = False
        self.frame = None
        self.lock = Lock()
        self.running = True
        self.start()

    def start(self):
        self.thread = Thread(target=self.update)
        self.thread.daemon = True  # Dies when main thread dies
        self.thread.start()

    def update(self):
        while self.running:
            if self.capture.isOpened():
                ret, frame = self.capture.read()
                if ret:
                    with self.lock:
                        self.status = True
                        self.frame = frame.copy()
                else:
                    self.status = False
                    print("Warning: Could not read frame from camera")
                    time.sleep(0.1)
            else:
                time.sleep(0.1)

    def read(self):
        with self.lock:
            if self.frame is not None:
                return self.status, self.frame.copy()
            else:
                return False, None

    def stop(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join()
        self.capture.release()

def main():
    ip_address = "192.168.137.75"
    print(f"Connecting to camera at {ip_address}:8080...")
    
    try:
        threaded_camera = ThreadedCamera(ip_address)
    except Exception as e:
        print(f"Error initializing camera: {e}")
        return

    try:
        # Load the YOLOv8 TFLite model
        model = YOLO('best-fp16.tflite')
        print("Model loaded successfully")
        # Note: The input size is likely fixed within the TFLite model itself.
        # YOLOv8 often trains with square images like 320x320 or 640x640.
        # If the model was exported for 320, we need to ensure the input matches.
        
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Make sure 'best-fp16.tflite' exists and TensorFlow is installed if needed.")
        threaded_camera.stop()
        return

    time.sleep(2) # Wait for camera to initialize

    frame_count = 0
    start_time = time.time()
    print("Starting detection. Press 'q' to quit.")

    while True:
        status, frame = threaded_camera.read()
        
        if not status or frame is None:
            print("Error: Could not read frame from camera")
            time.sleep(0.1)
            continue

        try:
            # Perform detection with the expected input size (likely 320 for your model)
            # The imgsz parameter tells YOLOv8 how to pre-process the image before TFLite inference
            results = model(frame, imgsz=320, verbose=False) # Try imgsz=320 based on previous error
            
            # Visualize the results on the frame
            annotated_frame = results[0].plot()
            
            # Calculate and display FPS
            frame_count += 1
            elapsed_time = time.time() - start_time
            if elapsed_time > 0:
                fps = frame_count / elapsed_time
                cv2.putText(annotated_frame, f'FPS: {fps:.1f}', 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Display the resulting frame
            cv2.imshow('Detection', annotated_frame)
            
        except Exception as e:
            # The error might be a more specific TensorFlow Lite error code
            # or an internal error from the interpreter
            print(f"Error during detection: {e}")
            # You might want to try different imgsz values if 320 doesn't work
            # Common values are 192, 256, 320, 416, 512, 640
            # Example: results = model(frame, imgsz=640, verbose=False)
            continue # Continue the loop even if detection fails

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Quitting...")
            break

    threaded_camera.stop()
    cv2.destroyAllWindows()
    print("Resources released.")

if __name__ == "__main__":
    main()