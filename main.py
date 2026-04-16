import cv2
from ultralytics import YOLO
import requests
import numpy as np
from threading import Thread
import time

class ThreadedCamera:
    def __init__(self, ip_address):
        self.capture = cv2.VideoCapture(f"http://{ip_address}:8080/video")
        self.thread = None
        self.status = False
        self.frame = None
        self.start()

    def start(self):
        self.thread = Thread(target=self.update)
        self.thread.start()

    def update(self):
        while True:
            if self.capture.isOpened():
                (self.status, self.frame) = self.capture.read()
            time.sleep(0.01)  # Add small delay to prevent excessive CPU usage

    def read(self):
        return self.status, self.frame

    def stop(self):
        self.capture.release()
        if self.thread.is_alive():
            self.thread.join()

# Initialize the camera
threaded_camera = ThreadedCamera("192.168.137.75")

# Load the YOLOv8 model (replace 'model.pt' with your model file path)
model = YOLO('v8m_drowsy_detect_model.pt')

# Wait for camera to initialize
time.sleep(2)

while True:
    # Capture frame-by-frame
    status, frame = threaded_camera.read()
    
    if not status:
        print("Error: Could not read frame from camera")
        break

    # Perform detection
    results = model(frame)

    # Visualize the results on the frame
    annotated_frame = results[0].plot()

    # Display the resulting frame
    cv2.imshow('Detection', annotated_frame)

    # Break the loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
threaded_camera.stop()
cv2.destroyAllWindows()