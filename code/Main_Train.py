import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

"----------------------- Read the Data  ---------------------------" 


def load_data(image_folder, annotation_folder):
    images = []
    labels = []
    original_width = 0
    original_height = 0
    
    for filename in os.listdir(image_folder):
        if filename.endswith(".png") or filename.endswith(".jpg"):
            img_path = os.path.join(image_folder, filename)
            img = cv2.imread(img_path)
            
            # Set original dimensions
            if original_width == 0 and original_height == 0:
                original_height, original_width = img.shape[:2]
            
            img = cv2.resize(img, (256, 256))  # Resize to model input size
            images.append(img)

            # Load YOLO format annotations
            label_path = os.path.join(annotation_folder, f"{os.path.splitext(filename)[0]}.txt")
            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    bboxes = f.readlines()
                labels.append(bboxes)
            else:
                labels.append([])  # No annotations

    return np.array(images), labels, original_width, original_height

# Calculate maximum number of boxes per image
def calculate_max_boxes(labels):
    max_boxes = 0
    for bboxes in labels:
        max_boxes = max(max_boxes, len(bboxes))
    return max_boxes

def preprocess_labels(labels, max_boxes, original_width, original_height, num_classes=11):
    processed_labels = []
    scale_x = 256 / original_width  # Scale factor for x
    scale_y = 256 / original_height  # Scale factor for y

    # Initialize the one-hot encoder with known categories (range of class IDs)
    onehot_encoder = OneHotEncoder(sparse_output=False, categories=[list(range(num_classes))], handle_unknown='ignore')
    
    # Fit the one-hot encoder once with the full range of class IDs
    onehot_encoder.fit(np.array(list(range(num_classes))).reshape(-1, 1))

    for bboxes in labels:
        processed = []
        for bbox in bboxes:
            parts = bbox.strip().split()
            class_id = int(parts[0])
            x_center, y_center, width, height = map(float, parts[1:])
            
            # Apply scaling to the bounding box coordinates
            x_center *= scale_x
            y_center *= scale_y
            width *= scale_x
            height *= scale_y
            
            # One-hot encode the class ID using the pre-fitted encoder
            class_onehot = onehot_encoder.transform([[class_id]])[0]
            
            # Concatenate the one-hot encoded class ID with the scaled bounding box coordinates
            processed.append(np.concatenate((class_onehot, [x_center], [y_center], [width], [height])))

        # Pad the processed list with zeros for coordinates and one-hot encoded zeros for class IDs
        while len(processed) < max_boxes:
            padding = np.concatenate((np.zeros(num_classes), [0], [0], [0], [0]))  # Adjust padding to match expected format
            processed.append(padding)

        processed_labels.append(np.array(processed[:max_boxes]))  # Trim if necessary

    return np.array(processed_labels)



"----------------------- Read the Data ---------------------------" 

# Define training parameters
image_folder = 'Dataset/images'
annotation_folder = 'Dataset/labels'  # Adjust as needed

# Load dataset
images, labels, original_width, original_height = load_data(image_folder, annotation_folder)

# Calculate the maximum number of boxes
MAX_BOXES = calculate_max_boxes(labels)

# Preprocess labels with calculated MAX_BOXES and scaling
labels = preprocess_labels(labels, MAX_BOXES, original_width, original_height)

# Normalize images
images = images / 255.0

# Print shapes to verify
print("Images shape:", images.shape)
print("Labels shape:", labels.shape)


labels_class=labels[:,:,:11]
labels_bbox=labels[:,:,11:]





"----------------------- Split Train and Test Data ---------------------------"

# Split the dataset into training and testing sets
X_train, X_test, y_train_class, y_test_class, y_train_bbox, y_test_bbox = train_test_split(
    images, 
    labels_class, 
    labels_bbox, 
    test_size=0.2,  # Adjust the test size as needed (e.g., 0.2 for 20% test set)
    random_state=42,  # For reproducibility
)

# np.save('Features/X_train.npy', X_train)
# np.save('Features/X_test.npy', X_test)
# np.save('Features/y_train_class.npy', y_train_class)
# np.save('Features/y_test_class.npy', y_test_class)
# np.save('Features/y_train_bbox.npy', y_train_bbox)
# np.save('Features/y_test_bbox.npy', y_test_bbox)

# Load the training and testing data
X_train = np.load('Features/X_train.npy')
X_test = np.load('Features/X_test.npy')
y_train_class = np.load('Features/y_train_class.npy')
y_test_class = np.load('Features/y_test_class.npy')
y_train_bbox = np.load('Features/y_train_bbox.npy')
y_test_bbox = np.load('Features/y_test_bbox.npy')



"""========================================================================
            Fully-supervised detector based on a vision transformers
   ========================================================================"""   

from Vision_Transformers import Train
model = Train(X_train,y_train_class,y_train_bbox)
# model.save('Features/vision_transformer_model') 







