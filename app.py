import os
import torch
import cv2
import numpy as np
from flask import Flask, request, render_template, redirect, url_for
from PIL import Image
import json
import base64
from io import BytesIO

app = Flask(__name__)

# Initialize YOLOv8 model for object detection
try:
    from ultralytics import YOLO
    yolo_model = YOLO('yolov8n.pt')  # Using the nano version for speed
except Exception as e:
    print(f"Error loading YOLOv8 model: {e}")
    yolo_model = None

# Initialize SuryaOCR
try:
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor
    from surya.detection import DetectionPredictor
    
    # Initialize predictors
    foundation_predictor = FoundationPredictor()
    recognition_predictor = RecognitionPredictor(foundation_predictor)
    detection_predictor = DetectionPredictor()
except Exception as e:
    print(f"Error loading SuryaOCR: {e}")
    foundation_predictor, recognition_predictor, detection_predictor = None, None, None

def get_entities_from_image(image_path):
    """Detect objects in image using YOLOv8"""
    try:
        if yolo_model is None:
            return [], None
            
        # Run YOLOv8 detection
        results = yolo_model(image_path)
        
        # Extract predictions
        detected_objects = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get box coordinates
                    coords = box.xyxy[0].cpu().numpy()
                    # Get class label
                    class_id = int(box.cls[0].cpu().item())
                    class_name = yolo_model.names[class_id]
                    # Get confidence
                    confidence = float(box.conf[0].cpu().item())
                    
                    # Only include high confidence detections
                    if confidence > 0.5:
                        detected_objects.append({
                            'box': coords.tolist(),
                            'label': class_name,
                            'score': confidence
                        })
        
        # Load image for processing
        image = Image.open(image_path).convert("RGB")
        return detected_objects, image
    except Exception as e:
        print(f"Error in object detection: {e}")
        return [], None

def extract_text_from_image(image_path):
    """Extract text from image using SuryaOCR"""
    try:
        if foundation_predictor is None or recognition_predictor is None or detection_predictor is None:
            return [], []
        
        # Load image
        image = Image.open(image_path)
        
        # Perform OCR
        predictions = recognition_predictor([image], det_predictor=detection_predictor)
        
        # Extract text and filter for potential book titles
        extracted_texts = []
        book_titles = []
        
        for page in predictions:
            for line in page.text_lines:
                text = line.text
                confidence = line.confidence
                bbox = line.bbox
                
                if confidence > 0.5:  # Confidence threshold
                    extracted_texts.append({
                        'text': text.strip(),
                        'confidence': confidence,
                        'bbox': [bbox[0], bbox[1], bbox[2], bbox[3]]
                    })
                    
                    # Simple heuristic for book titles:
                    # Look for text that might be titles (longer than 3 words, contains uppercase, etc.)
                    words = text.strip().split()
                    if (len(words) >= 2 and len(words) <= 10 and 
                        any(c.isupper() for c in text) and 
                        len(text.strip()) > 3):
                        book_titles.append(text.strip())
        
        return extracted_texts, book_titles
    except Exception as e:
        print(f"Error in OCR processing: {e}")
        return [], []

def draw_bounding_boxes(image, detected_objects, ocr_results=None):
    """Draw bounding boxes on the image and return as base64 string"""
    # Convert PIL image to OpenCV format
    image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    # Draw object detection bounding boxes (green)
    for obj in detected_objects:
        box = obj['box']
        label = obj['label']
        score = obj['score']
        
        # Convert box coordinates to integers
        x1, y1, x2, y2 = map(int, box)
        
        # Draw rectangle
        cv2.rectangle(image_cv, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw label
        label_text = f"{label}: {score:.2f}"
        cv2.putText(image_cv, label_text, (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Draw OCR bounding boxes (blue) if available
    if ocr_results:
        for result in ocr_results:
            bbox = result['bbox']
            text = result['text']
            confidence = result['confidence']
            
            # Convert bbox to integers
            x1, y1, x2, y2 = map(int, bbox)
            
            # Draw rectangle
            cv2.rectangle(image_cv, (x1, y1), (x2, y2), (255, 0, 0), 2)
            
            # Draw text if it's short enough
            if len(text) <= 20:
                cv2.putText(image_cv, text, (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    
    # Convert back to RGB
    image_cv = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
    
    # Convert to base64 for displaying in HTML
    pil_image = Image.fromarray(image_cv)
    buffered = BytesIO()
    pil_image.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    
    return img_str

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'photo' not in request.files:
            return render_template('index.html', error='No file selected')
        
        file = request.files['photo']
        
        # If the user does not select a file, the browser submits an
        # empty file without a filename.
        if file.filename == '':
            return render_template('index.html', error='No file selected')
        
        # Save the uploaded file temporarily
        if file:
            filename = 'temp_upload.jpg'
            file_path = os.path.join('/tmp', filename)
            file.save(file_path)
            
            # Process the image to get entities
            try:
                # Object detection with YOLOv8
                detected_objects, original_image = get_entities_from_image(file_path)
                
                # OCR extraction with SuryaOCR
                ocr_results, book_titles = extract_text_from_image(file_path)
                
                # Draw bounding boxes on the image
                if original_image:
                    image_with_boxes = draw_bounding_boxes(original_image, detected_objects, ocr_results)
                    # Extract just the labels for the list
                    labels = [obj['label'] for obj in detected_objects]
                else:
                    image_with_boxes = None
                    labels = []
                
                # Clean up the temporary file
                os.remove(file_path)
                
                # Return the result page with entities and image
                return render_template('result.html', 
                                     entities=labels, 
                                     image_data=image_with_boxes,
                                     objects=detected_objects,
                                     ocr_results=ocr_results,
                                     book_titles=book_titles)
            except Exception as e:
                # Clean up the temporary file
                if os.path.exists(file_path):
                    os.remove(file_path)
                return render_template('index.html', error=f"Error processing image: {str(e)}")
        
        return render_template('index.html')
    
    # GET request
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)