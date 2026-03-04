import tkinter as tk
from tkinter import filedialog
import cv2
import numpy as np

# fully-supervised detector based on a vision transformers

# Initialize tkinter for file dialog
root = tk.Tk()
root.withdraw()

def open_file_dialog():
    file_path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4")])
    return file_path

# Prompt the user to select a video file
print("Select MP4 Video File:")
video_file_path = open_file_dialog()

# Load the video
cap = cv2.VideoCapture(video_file_path)
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()


from Vision_Transformers import Test
model = Test()



# Process each frame from the video
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("End of video reached or error occurred.")
        break

    # Resize frame for processing
    new_size = (256, 256)
    resized_frame = cv2.resize(frame, new_size)

    results = model.predict(source=resized_frame, save=False)
    result = results[0]

    # Original frame dimensions
    original_height, original_width = resized_frame.shape[:2]
    scale_x = new_size[0] / original_width
    scale_y = new_size[1] / original_height

    # Process each detected box
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        conf = box.conf[0]  # Confidence score
        cls = int(box.cls[0])  # Class ID
        
        # Adjust bounding box coordinates
        x1_resized = int(x1 * scale_x)
        y1_resized = int(y1 * scale_y)
        x2_resized = int(x2 * scale_x)
        y2_resized = int(y2 * scale_y)
        
        # Draw the bounding box
        cv2.rectangle(resized_frame, (x1_resized, y1_resized), (x2_resized, y2_resized), (0, 0, 255), 2)
        label = f"{result.names[cls]}"
        cv2.putText(resized_frame, label, (x1_resized, y1_resized - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    # Display the processed frame
    cv2.imshow('Detected Objects', resized_frame)

    # Exit if 'q' is pressed
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()










