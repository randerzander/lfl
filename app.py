import os
import torch
import cv2
import numpy as np
from flask import Flask, request, render_template, redirect, url_for, jsonify
from flask import copy_current_request_context
from PIL import Image
import json
import base64
from io import BytesIO
import torchvision.transforms as transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
# Remove BLIP imports since we're using a different VLM
# Add the required imports for your caption function
from transformers import AutoProcessor, AutoModelForImageTextToText
import time
import logging
import re
import threading
import uuid
from werkzeug.local import LocalProxy
from openai import OpenAI

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# In-memory storage for async tasks (in production, you'd use Redis or a database)
async_tasks = {}

# Initialize OpenAI client
try:
    logger.info("Initializing OpenAI client...")
    openai_client = OpenAI(base_url="http://localhost:8080/v1/", api_key="dummy-key")
    logger.info("OpenAI client initialized successfully")
except Exception as e:
    logger.error(f"Error initializing OpenAI client: {e}")
    openai_client = None

# Initialize torchvision model for object detection
try:
    logger.info("Loading object detection model...")
    # Use pre-trained Faster R-CNN model
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    detection_model = fasterrcnn_resnet50_fpn(weights=weights)
    detection_model.eval()
    # Get COCO class names
    class_names = weights.meta["categories"]
    logger.info("Object detection model loaded successfully")
except Exception as e:
    logger.error(f"Error loading detection model: {e}")
    detection_model = None
    class_names = []

# Initialize SuryaOCR
try:
    logger.info("Loading SuryaOCR...")
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor
    from surya.detection import DetectionPredictor
    
    # Initialize predictors
    foundation_predictor = FoundationPredictor()
    recognition_predictor = RecognitionPredictor(foundation_predictor)
    detection_predictor = DetectionPredictor()
    logger.info("SuryaOCR loaded successfully")
except Exception as e:
    logger.error(f"Error loading SuryaOCR: {e}")
    foundation_predictor, recognition_predictor, detection_predictor = None, None, None

def is_point_in_box(point, box):
    """Check if a point is inside a bounding box"""
    x, y = point
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2

def is_box_inside(parent_box, child_box):
    """Check if child_box is inside parent_box"""
    px1, py1, px2, py2 = parent_box
    cx1, cy1, cx2, cy2 = child_box
    return px1 <= cx1 and py1 <= cy1 and px2 >= cx2 and py2 >= cy2

def get_entities_from_image(image_path):
    """Detect objects in image using torchvision Faster R-CNN"""
    try:
        logger.info(f"Detecting objects in image: {image_path}")
        if detection_model is None:
            logger.warning("Detection model not available")
            return [], None
            
        # Load image
        image = Image.open(image_path).convert("RGB")
        
        # Preprocess image
        transform = transforms.Compose([
            transforms.ToTensor()
        ])
        input_tensor = transform(image)
        
        # Run detection
        with torch.no_grad():
            predictions = detection_model([input_tensor])
        
        # Extract predictions
        detected_objects = []
        pred = predictions[0]
        
        for i in range(len(pred['boxes'])):
            # Get box coordinates
            box = pred['boxes'][i].cpu().numpy()
            # Get class label
            class_id = int(pred['labels'][i].cpu().item())
            if class_id < len(class_names):
                class_name = class_names[class_id]
            else:
                class_name = f"Class {class_id}"
            # Get confidence
            confidence = float(pred['scores'][i].cpu().item())
            
            # Only include high confidence detections
            if confidence > 0.5:
                detected_objects.append({
                    'box': box.tolist(),
                    'label': class_name,
                    'score': confidence
                })
        
        logger.info(f"Detected {len(detected_objects)} objects")
        return detected_objects, image
    except Exception as e:
        logger.error(f"Error in object detection: {e}")
        return [], None

def extract_text_from_image(image_path):
    """Extract text from image using SuryaOCR"""
    try:
        logger.info(f"Extracting text from image: {image_path}")
        if foundation_predictor is None or recognition_predictor is None or detection_predictor is None:
            logger.warning("SuryaOCR not available")
            return []
        
        # Load image
        image = Image.open(image_path)
        
        # Perform OCR
        predictions = recognition_predictor([image], det_predictor=detection_predictor)
        
        # Extract text
        extracted_texts = []
        
        for page in predictions:
            for line in page.text_lines:
                text = line.text
                confidence = line.confidence
                bbox = line.bbox
                
                if confidence > 0.3:  # Lower threshold for more inclusive text detection
                    extracted_texts.append({
                        'text': text.strip(),
                        'confidence': confidence,
                        'bbox': [bbox[0], bbox[1], bbox[2], bbox[3]]
                    })
        
        logger.info(f"Extracted {len(extracted_texts)} text elements")
        return extracted_texts
    except Exception as e:
        logger.error(f"Error in OCR processing: {e}")
        return []

def caption(img, prompt="Describe this image."):
    """Your original caption function using LFM2-VL-1.6B model"""
    logger.info(f"Generating caption with prompt: {prompt}")
    image_input = img.convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt}
            ],
        },
    ]
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {DEVICE}")

    # Model ID (update to latest if needed)
    model_id = "LiquidAI/LFM2-VL-1.6B"
    logger.info("Loading processor...")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    logger.info("Loading model...")
    model = AutoModelForImageTextToText.from_pretrained(model_id, trust_remote_code=True).to(DEVICE)

    logger.info("Processing input...")
    prompt_input = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt_input, images=[image_input], return_tensors="pt").to(DEVICE)
    prompt_length = inputs['input_ids'].shape[1]

    logger.info("Generating caption...")
    t0 = time.time()
    generated_ids = model.generate(**inputs, max_new_tokens=200)
    caption = processor.decode(generated_ids[0][prompt_length:], skip_special_tokens=True)
    t1 = time.time()
    logger.info(f"Time taken for caption generation: {t1 - t0} seconds")
    logger.info(f"Generated caption: {caption}")
    return caption

def caption_bounding_box(image, bounding_box, ocr_texts=[]):
    """Use your preferred LFM2-VL-1.6B model to caption a specific bounding box region to extract book title and author"""
    try:
        logger.info(f"Captioning bounding box: {bounding_box}")
        # Convert bounding box coordinates to integers
        x1, y1, x2, y2 = map(int, bounding_box)
        
        # Crop the image to the bounding box
        cropped_image = image.crop((x1, y1, x2, y2))
        
        # Create a prompt that includes OCR text to help guide the VLM
        ocr_text_str = ""
        if ocr_texts:
            # Combine OCR texts with confidence scores
            ocr_lines = [f"- {text['text']} (confidence: {text['confidence']:.2f})" for text in ocr_texts[:10]]  # Limit to top 10
            ocr_text_str = "\nOCR text detected in this book area:\n" + "\n".join(ocr_lines)
        
        # Use your preferred model with a specific prompt for book titles and authors
        prompt = f"What is the title and author of this book? Be concise and only provide the title and author.{ocr_text_str}"
        caption_text = caption(cropped_image, prompt)
        
        logger.info(f"Bounding box caption result: {caption_text}")
        return caption_text
    except Exception as e:
        logger.error(f"Error in captioning: {e}")
        return f"Error generating caption: {str(e)}"

def extract_title_author_from_caption(caption_text):
    """Extract title and author from VLM caption"""
    # Simple extraction - in a real app, you might want more sophisticated parsing
    # Look for patterns like "Title by Author" or "Title, Author"
    title = ""
    author = ""
    
    if " by " in caption_text:
        parts = caption_text.split(" by ")
        title = parts[0].strip()
        author = parts[1].strip() if len(parts) > 1 else ""
    elif ", " in caption_text:
        parts = caption_text.split(", ")
        title = parts[0].strip()
        author = parts[1].strip() if len(parts) > 1 else ""
    else:
        # If we can't parse, use the whole caption as title
        title = caption_text.strip()
        
    return title, author

def search_book_info(title, author=""):
    """Search for book information using DuckDuckGo with improved query format"""
    try:
        # Create search query in the format: "book, author {author}, title {title}"
        if author and title:
            query = f"book, author {author}, title {title}"
        elif author:
            query = f"book, author {author}"
        elif title:
            query = f"book, title {title}"
        else:
            query = "book"
            
        logger.info(f"Searching for book info with query: {query}")
        
        # Use DuckDuckGo search
        results = []
        with DDGS() as ddgs:
            # Search for book information
            search_results = ddgs.text(query, max_results=10)
            
            # Extract relevant information
            for result in search_results:
                title_result = result.get('title', '')
                snippet = result.get('body', '')
                url = result.get('href', '')
                
                # Look for book-related keywords in the result
                if any(keyword in title_result.lower() or keyword in snippet.lower() 
                       for keyword in ['book', 'isbn', 'author', 'publisher', 'edition', 'publication', 'library']):
                    results.append({
                        'title': title_result,
                        'snippet': snippet,
                        'url': url,
                        'query_used': query  # Include the query used for this search
                    })
        
        # If we didn't find book-specific results, try a broader search
        if not results:
            with DDGS() as ddgs:
                search_results = ddgs.text(query, max_results=5)
                for result in search_results:
                    title_result = result.get('title', '')
                    snippet = result.get('body', '')
                    url = result.get('href', '')
                    results.append({
                        'title': title_result,
                        'snippet': snippet,
                        'url': url,
                        'query_used': query  # Include the query used for this search
                    })
        
        logger.info(f"Found {len(results)} search results")
        return results[:5]  # Return top 5 results
    except Exception as e:
        logger.error(f"Error searching for book info: {e}")
        return []

def extract_book_metadata_from_results(search_results):
    """Extract detailed book metadata from search results"""
    metadata_list = []
    
    for result in search_results:
        # Try to extract metadata from the result
        metadata = {
            'title': result.get('title', ''),
            'url': result.get('url', ''),
            'description': result.get('snippet', ''),
            'author': '',
            'publisher': '',
            'year': '',
            'isbn': '',
            'query_used': result.get('query_used', '')  # Include the query used
        }
        
        # Try to extract author, publisher, year from snippet using regex
        snippet = result.get('snippet', '').lower()
        
        # Look for author patterns
        author_patterns = [
            r'by ([a-z\.\-\s]+?)(?:\s+(?:published|published by|isbn|pages|edition))',
            r'author: ([a-z\.\-\s]+?)(?:\s+(?:published|publisher|isbn|pages|edition))',
            r'written by ([a-z\.\-\s]+?)(?:\s+(?:published|publisher|isbn|pages|edition))'
        ]
        
        for pattern in author_patterns:
            match = re.search(pattern, snippet)
            if match:
                metadata['author'] = match.group(1).strip().title()
                break
        
        # Look for publisher patterns
        publisher_patterns = [
            r'published by ([a-z\.\-\s]+?)(?:\s+(?:in|on|isbn|pages|edition))',
            r'publisher: ([a-z\.\-\s]+?)(?:\s+(?:in|on|isbn|pages|edition))'
        ]
        
        for pattern in publisher_patterns:
            match = re.search(pattern, snippet)
            if match:
                metadata['publisher'] = match.group(1).strip().title()
                break
        
        # Look for year patterns (4 digits between 1800-2099)
        year_match = re.search(r'\b(1[89]|20)\d{2}\b', snippet)
        if year_match:
            metadata['year'] = year_match.group(0)
        
        # Look for ISBN patterns
        isbn_match = re.search(r'(?:isbn:?\s*)?(\d{3}-?\d{1}-?\d{3}-?\d{5}-?\d|\d{1}-?\d{3}-?\d{5}-?\d{3}-?\d)', snippet)
        if isbn_match:
            metadata['isbn'] = isbn_match.group(1)
        
        metadata_list.append(metadata)
    
    return metadata_list

def extract_potential_titles(ocr_results):
    """Extract potential book titles from OCR results"""
    potential_titles = []
    
    for result in ocr_results:
        text = result['text']
        # Simple heuristic for book titles:
        # Look for text that might be titles (longer than 3 words, contains uppercase, etc.)
        words = text.strip().split()
        if (len(words) >= 2 and len(words) <= 15 and 
            any(c.isupper() for c in text) and 
            len(text.strip()) > 3):
            potential_titles.append(text.strip())
    
    logger.info(f"Extracted {len(potential_titles)} potential titles")
    return potential_titles

def create_search_query_from_ocr(ocr_results):
    """Create a search query from OCR results"""
    if not ocr_results:
        return ""
    
    # Sort OCR results by confidence and take top results
    sorted_results = sorted(ocr_results, key=lambda x: x['confidence'], reverse=True)
    
    # Take the highest confidence texts and combine them
    # Limit to top 5 results to avoid overly long queries
    top_texts = [result['text'] for result in sorted_results[:5]]
    
    # Join them with spaces to form a search query
    search_query = " ".join(top_texts)
    
    # Limit query length to avoid issues with search APIs
    if len(search_query) > 100:
        search_query = search_query[:100]
    
    logger.info(f"Created search query: {search_query}")
    return search_query

def crop_image_to_base64(image, bounding_box):
    """Crop image to bounding box and convert to base64"""
    try:
        # Convert bounding box coordinates to integers
        x1, y1, x2, y2 = map(int, bounding_box)
        
        # Crop the image to the bounding box
        cropped_image = image.crop((x1, y1, x2, y2))
        
        # Convert to base64 for displaying in HTML
        buffered = BytesIO()
        cropped_image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return img_str
    except Exception as e:
        logger.error(f"Error cropping image: {e}")
        return ""

def extract_book_info_with_llm(ocr_texts, vlm_caption, search_results):
    """Use OpenAI LLM to extract refined book information from OCR, caption, and search results"""
    try:
        logger.info("Extracting book info with LLM")
        
        if openai_client is None:
            logger.warning("OpenAI client not available")
            return None
            
        # Format OCR texts
        ocr_text_str = ""
        if ocr_texts:
            ocr_lines = [f"- {text['text']}" for text in ocr_texts[:10]]  # Limit to top 10
            ocr_text_str = "OCR Text:\n" + "\n".join(ocr_lines)
        
        # Format VLM caption
        caption_str = f"VLM Caption: {vlm_caption}" if vlm_caption else ""
        
        # Format search results
        search_str = ""
        if search_results:
            search_items = []
            for i, result in enumerate(search_results[:5]):  # Limit to top 5
                item = f"Search Result {i+1}:\n"
                if result.get('title'):
                    item += f"  Title: {result['title']}\n"
                if result.get('snippet'):
                    item += f"  Description: {result['snippet']}\n"
                search_items.append(item)
            search_str = "Search Results:\n" + "\n".join(search_items)
        
        # Create the prompt
        prompt = f"""Based on the following information, please extract the most accurate book title, author, and description.

{ocr_text_str}

{caption_str}

{search_str}

Please respond in the following JSON format:
{{
  "title": "Book Title",
  "author": "Author Name",
  "description": "Brief description of the book"
}}

If you cannot determine any of these fields, leave them as empty strings.
"""
        
        logger.info(f"Sending prompt to LLM: {prompt[:200]}...")
        
        # Call the LLM
        response = openai_client.chat.completions.create(
            model="gpt-3.5-turbo",  # This is just a placeholder, local LLM will be used
            messages=[
                {"role": "system", "content": "You are a helpful assistant that extracts book information from provided text."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=300
        )
        
        # Extract the response
        content = response.choices[0].message.content
        logger.info(f"LLM response: {content}")
        
        # Try to parse the JSON response
        import json
        try:
            # Find the JSON part in the response
            start = content.find('{')
            end = content.rfind('}') + 1
            if start >= 0 and end > start:
                json_str = content[start:end]
                book_info = json.loads(json_str)
                return book_info
            else:
                logger.warning("Could not find JSON in LLM response")
                return None
        except json.JSONDecodeError as e:
            logger.error(f"Error parsing LLM JSON response: {e}")
            return None
            
    except Exception as e:
        logger.error(f"Error in LLM book info extraction: {e}")
        return None

def process_book_objects_async(task_id, detected_objects, ocr_results, original_image):
    """Process book objects asynchronously"""
    try:
        logger.info(f"Starting async processing for task {task_id}")
        async_tasks[task_id]['status'] = 'processing'
        async_tasks[task_id]['progress'] = 0
        async_tasks[task_id]['completed_books'] = []  # Track completed books
        
        # Filter for objects that might be books (book, magazine, etc.)
        book_like_objects = [obj for obj in detected_objects if obj['label'].lower() in ['book', 'magazine', 'notebook', 'journal']]
        
        # If no book-like objects found, consider any rectangular object as a potential book
        if not book_like_objects:
            # Filter for objects that are typically rectangular and might contain text
            book_like_objects = [obj for obj in detected_objects if obj['label'].lower() in [
                'book', 'magazine', 'notebook', 'journal', 'laptop', 'tv', 'cell phone', 'remote', 
                'keyboard', 'mouse', 'bookshelf', 'clock', 'vase', 'bottle', 'cup', 'bowl', 
                'dining table', 'refrigerator', 'oven', 'toaster', 'sink', 'bed', 'toilet', 
                'microwave', 'suitcase', 'handbag', 'backpack', 'umbrella'
            ]]
        
        # Extract potential titles from OCR results
        potential_titles = extract_potential_titles(ocr_results)
        
        # Create a search query from all OCR text
        search_query = create_search_query_from_ocr(ocr_results)
        logger.info(f"Global search query created: '{search_query}' (length: {len(search_query)})")
        
        book_objects = []
        total_books = len(book_like_objects)
        
        # Create book objects
        for i, obj in enumerate(book_like_objects):
            logger.info(f"Processing book-like object: {obj['label']}")
            async_tasks[task_id]['progress'] = int((i / total_books) * 100)
            
            # Find OCR results that are inside this object's bounding box
            contained_texts = []
            obj_box = obj['box']
            
            for text_result in ocr_results:
                text_box = text_result['bbox']
                # Check if text box is inside the object box
                if is_box_inside(obj_box, text_box):
                    contained_texts.append(text_result)
            
            # Use VLM to caption the bounding box with OCR context
            vlm_caption = ""
            if original_image:
                vlm_caption = caption_bounding_box(original_image, obj['box'], contained_texts)
            
            # Extract title and author from VLM caption
            title, author = extract_title_author_from_caption(vlm_caption)
            
            # Search for book information using title and author with improved query format
            search_results = []
            book_metadata = []
            if title or author:
                search_results = search_book_info(title, author)
                book_metadata = extract_book_metadata_from_results(search_results)
            
            # Use LLM to extract refined book information
            llm_book_info = extract_book_info_with_llm(contained_texts, vlm_caption, search_results)
            
            # Use LLM results as primary information if available
            final_title = llm_book_info.get('title', '') if llm_book_info else title
            final_author = llm_book_info.get('author', '') if llm_book_info else author
            final_description = llm_book_info.get('description', '') if llm_book_info else ''
            
            # Crop the book image
            book_image_base64 = ""
            if original_image:
                book_image_base64 = crop_image_to_base64(original_image, obj['box'])
            
            # Create book object
            logger.info(f"Creating book object {i} with search_query: '{search_query}' (length: {len(search_query)})")
            book_obj = {
                'id': i,  # Add an ID for tracking
                'bounding_box': obj['box'],
                'label': obj['label'],
                'confidence': obj['score'],
                'contained_texts': contained_texts,
                'vlm_caption': vlm_caption,
                'title': final_title,
                'author': final_author,
                'description': final_description,
                'search_query': search_query,
                'search_results': search_results,
                'book_metadata': book_metadata,
                'book_image': book_image_base64
            }
            logger.info(f"Book object {i} search_query after creation: '{book_obj['search_query']}' (length: {len(book_obj['search_query'])})")
            
            book_objects.append(book_obj)
            
            # Save this book result to a local file
            logger.info(f"Saving book object {i} to file with search_query: '{book_obj['search_query']}' (length: {len(book_obj['search_query'])})")
            book_result_file = f"/home/dev/projects/lfl/book_results/{task_id}_book_{i}.json"
            with open(book_result_file, 'w') as f:
                json.dump(book_obj, f)
            logger.info(f"Book object {i} saved to file {book_result_file}")
            
            # Add to completed books list
            async_tasks[task_id]['completed_books'].append(book_obj)
        
        # If no book objects were created, create a general object for any remaining text
        if not book_objects and (ocr_results or potential_titles):
            logger.info("Creating fallback book object")
            # Create a single book object containing all text if no suitable objects found
            if detected_objects:
                # Use the largest detected object as the container
                largest_obj = max(detected_objects, key=lambda x: (x['box'][2] - x['box'][0]) * (x['box'][3] - x['box'][1]))
                vlm_caption = ""
                if original_image:
                    # Find OCR results that are inside the largest object's bounding box
                    contained_texts = []
                    obj_box = largest_obj['box']
                    for text_result in ocr_results:
                        text_box = text_result['bbox']
                        if is_box_inside(obj_box, text_box):
                            contained_texts.append(text_result)
                    vlm_caption = caption_bounding_box(original_image, largest_obj['box'], contained_texts)
                
                # Extract title and author from VLM caption
                title, author = extract_title_author_from_caption(vlm_caption)
                
                # Search for book information using title and author with improved query format
                search_results = []
                book_metadata = []
                if title or author:
                    search_results = search_book_info(title, author)
                    book_metadata = extract_book_metadata_from_results(search_results)
                
                # Use LLM to extract refined book information
                llm_book_info = extract_book_info_with_llm(contained_texts, vlm_caption, search_results)
                
                # Use LLM results as primary information if available
                final_title = llm_book_info.get('title', '') if llm_book_info else title
                final_author = llm_book_info.get('author', '') if llm_book_info else author
                final_description = llm_book_info.get('description', '') if llm_book_info else ''
                
                # Crop the book image
                book_image_base64 = ""
                if original_image:
                    book_image_base64 = crop_image_to_base64(original_image, largest_obj['box'])
                    
                book_obj = {
                    'id': 0,  # Single fallback book
                    'bounding_box': largest_obj['box'],
                    'label': largest_obj['label'],
                    'confidence': largest_obj['score'],
                    'contained_texts': ocr_results,
                    'vlm_caption': vlm_caption,
                    'title': final_title,
                    'author': final_author,
                    'description': final_description,
                    'search_query': search_query,
                    'search_results': search_results,
                    'book_metadata': book_metadata,
                    'book_image': book_image_base64
                }
                book_objects.append(book_obj)
                
                # Save this book result to a local file
                book_result_file = f"/home/dev/projects/lfl/book_results/{task_id}_book_0.json"
                with open(book_result_file, 'w') as f:
                    json.dump(book_obj, f)
                
                # Add to completed books list
                async_tasks[task_id]['completed_books'].append(book_obj)
            else:
                # Create a dummy book object containing all text
                # Calculate bounding box that encompasses all text
                if ocr_results:
                    all_boxes = [text['bbox'] for text in ocr_results]
                    min_x = min(box[0] for box in all_boxes)
                    min_y = min(box[1] for box in all_boxes)
                    max_x = max(box[2] for box in all_boxes)
                    max_y = max(box[3] for box in all_boxes)
                    
                    # Crop the book image
                    book_image_base64 = ""
                    if original_image:
                        book_image_base64 = crop_image_to_base64(original_image, [min_x, min_y, max_x, max_y])
                    
                                    # Use LLM to extract refined book information
                llm_book_info = extract_book_info_with_llm(ocr_results, "", [])
                
                # Use LLM results as primary information if available
                final_title = llm_book_info.get('title', '') if llm_book_info else ""
                final_author = llm_book_info.get('author', '') if llm_book_info else ""
                final_description = llm_book_info.get('description', '') if llm_book_info else ""
                
                book_obj = {
                    'id': 0,  # Single fallback book
                    'bounding_box': [min_x, min_y, max_x, max_y],
                    'label': 'Document',
                    'confidence': 1.0,
                    'contained_texts': ocr_results,
                    'vlm_caption': "",
                    'title': final_title,
                    'author': final_author,
                    'description': final_description,
                    'search_query': search_query,
                    'search_results': [],
                    'book_metadata': [],
                    'book_image': book_image_base64
                }
                book_objects.append(book_obj)
                    
                                    # Save this book result to a local file
                book_result_file = f"/home/dev/projects/lfl/book_results/{task_id}_book_0.json"
                with open(book_result_file, 'w') as f:
                    json.dump(book_obj, f)
                
                # Add to completed books list
                async_tasks[task_id]['completed_books'].append(book_obj)
        
        logger.info(f"Created {len(book_objects)} book objects")
        async_tasks[task_id]['status'] = 'completed'
        async_tasks[task_id]['progress'] = 100
        async_tasks[task_id]['result'] = {
            'book_objects': book_objects,
            'entities': [obj['label'] for obj in detected_objects]
        }
    except Exception as e:
        logger.error(f"Error in async processing: {str(e)}")
        async_tasks[task_id]['status'] = 'error'
        async_tasks[task_id]['error'] = str(e)

def draw_detection_boxes(image, detected_objects):
    """Draw only object detection bounding boxes and return as base64 string"""
    logger.info("Drawing detection boxes...")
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
    
    # Convert back to RGB
    image_cv = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
    
    # Convert to base64 for displaying in HTML
    pil_image = Image.fromarray(image_cv)
    buffered = BytesIO()
    pil_image.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    
    return img_str

def draw_ocr_boxes(image, ocr_results):
    """Draw only OCR bounding boxes and return as base64 string"""
    logger.info("Drawing OCR boxes...")
    # Convert PIL image to OpenCV format
    image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    # Draw OCR bounding boxes (blue)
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

def draw_book_boxes(image, detected_objects, ocr_results, book_objects):
    """Draw book object bounding boxes and return as base64 string"""
    logger.info("Drawing book boxes...")
    # Convert PIL image to OpenCV format
    image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    # Draw object detection bounding boxes (light green) - faded
    for obj in detected_objects:
        box = obj['box']
        # Convert box coordinates to integers
        x1, y1, x2, y2 = map(int, box)
        # Draw rectangle with transparency
        cv2.rectangle(image_cv, (x1, y1), (x2, y2), (0, 255, 0), 1)
    
    # Draw OCR bounding boxes (light blue) - faded
    for result in ocr_results:
        bbox = result['bbox']
        # Convert bbox to integers
        x1, y1, x2, y2 = map(int, bbox)
        # Draw rectangle with transparency
        cv2.rectangle(image_cv, (x1, y1), (x2, y2), (255, 0, 0), 1)
    
    # Draw book object bounding boxes (red) - prominent
    for book in book_objects:
        box = book['bounding_box']
        label = book['label']
        
        # Convert box coordinates to integers
        x1, y1, x2, y2 = map(int, box)
        
        # Draw rectangle
        cv2.rectangle(image_cv, (x1, y1), (x2, y2), (0, 0, 255), 3)
        
        # Draw label
        label_text = f"Book: {label}"
        cv2.putText(image_cv, label_text, (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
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
    logger.info("Serving index page")
    return render_template('index.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        logger.info("Processing file upload")
        if 'photo' not in request.files:
            logger.warning("No file selected in upload")
            return render_template('index.html', error='No file selected')
        
        file = request.files['photo']
        
        # If the user does not select a file, the browser submits an
        # empty file without a filename.
        if file.filename == '':
            logger.warning("Empty filename in upload")
            return render_template('index.html', error='No file selected')
        
        # Save the uploaded file temporarily
        if file:
            filename = 'temp_upload.jpg'
            file_path = os.path.join('/tmp', filename)
            file.save(file_path)
            logger.info(f"File saved to {file_path}")
            
            # Process the image to get entities
            try:
                # Object detection with torchvision
                detected_objects, original_image = get_entities_from_image(file_path)
                
                # OCR extraction with SuryaOCR
                ocr_results = extract_text_from_image(file_path)
                
                # Draw separate bounding boxes on the images (these are fast)
                detection_image = None
                ocr_image = None
                book_image = None
                
                if original_image:
                    detection_image = draw_detection_boxes(original_image, detected_objects)
                    ocr_image = draw_ocr_boxes(original_image, ocr_results)
                    # We'll draw the book image later when we have the book objects
                
                # Clean up the temporary file
                os.remove(file_path)
                logger.info("Temporary file cleaned up")
                
                # Create a task ID for async processing
                task_id = str(uuid.uuid4())
                async_tasks[task_id] = {
                    'status': 'pending',
                    'progress': 0,
                    'result': None,
                    'error': None
                }
                
                # Start async processing in a separate thread
                thread = threading.Thread(
                    target=process_book_objects_async,
                    args=(task_id, detected_objects, ocr_results, original_image)
                )
                thread.start()
                
                # Return the initial page with task ID for polling
                logger.info("Returning async processing page")
                return render_template('async_result.html',
                                     task_id=task_id,
                                     detection_image=detection_image,
                                     ocr_image=ocr_image,
                                     entities=[obj['label'] for obj in detected_objects])
            except Exception as e:
                logger.error(f"Error processing image: {str(e)}")
                # Clean up the temporary file
                if os.path.exists(file_path):
                    os.remove(file_path)
                return render_template('index.html', error=f"Error processing image: {str(e)}")
        
        return render_template('index.html')
    
    # GET request
    logger.info("Serving upload page (GET request)")
    return render_template('index.html')

@app.route('/task_status/<task_id>')
def task_status(task_id):
    """Check the status of an async task"""
    if task_id in async_tasks:
        task = async_tasks[task_id]
        response = {
            'status': task['status'],
            'progress': task['progress'],
            'result': task['result'],
            'error': task['error']
        }
        
        # Include completed books if available
        if 'completed_books' in task:
            response['completed_books'] = task['completed_books']
            
        return jsonify(response)
    else:
        return jsonify({'status': 'not_found'}), 404

@app.route('/final_results/<task_id>')
def final_results(task_id):
    """Display the final results page"""
    if task_id in async_tasks and async_tasks[task_id]['status'] == 'completed':
        task = async_tasks[task_id]
        result = task['result']
        
        # Draw the book image now that we have the book objects
        book_image = None
        # Note: We don't have original_image stored in the task, so we can't draw the book image here
        # In a real application, you would store the original image or recreate it from the file
        
        return render_template('result.html',
                             book_image=book_image,
                             book_objects=result['book_objects'],
                             entities=result['entities'])
    else:
        return "Task not found or not completed", 404

if __name__ == '__main__':
    logger.info("Starting Flask application")
    app.run(debug=True, host='0.0.0.0', port=5000)