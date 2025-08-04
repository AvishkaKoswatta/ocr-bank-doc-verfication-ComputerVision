import cv2
import numpy as np
import pytesseract
import torch
from PIL import Image
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.crnn_model import load_pretrained_model, CharacterEncoder

class OCREngine:
    """Dual OCR engine using Tesseract and custom CRNN"""
    
    def __init__(self, crnn_model_path=None, use_gpu=False):
        self.device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
        
        # Initialize Tesseract
        self.tesseract_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz .,/-:()$'
        
        # Initialize CRNN model
        self.crnn_model = None
        self.char_encoder = None
        if crnn_model_path and os.path.exists(crnn_model_path):
            try:
                self.crnn_model, self.char_encoder = load_pretrained_model(crnn_model_path, self.device)
                self.crnn_model.to(self.device)
                print("CRNN model loaded successfully")
            except Exception as e:
                print(f"Failed to load CRNN model: {e}")
        else:
            print("No CRNN model path provided or file not found. Using Tesseract only.")
    
    def extract_text_tesseract(self, image, return_confidence=True):
        """Extract text using Tesseract OCR"""
        try:
            if isinstance(image, np.ndarray):
                pil_image = Image.fromarray(image)
            else:
                pil_image = image
            
            if return_confidence:
                # Get detailed data with confidence scores
                data = pytesseract.image_to_data(pil_image, config=self.tesseract_config, output_type=pytesseract.Output.DICT)
                
                # Filter out empty detections and low confidence
                filtered_text = []
                confidences = []
                
                for i in range(len(data['text'])):
                    text = data['text'][i].strip()
                    conf = float(data['conf'][i])
                    
                    if text and conf > 30:  # Filter low confidence
                        filtered_text.append(text)
                        confidences.append(conf)
                
                full_text = ' '.join(filtered_text)
                avg_confidence = np.mean(confidences) if confidences else 0
                
                return {
                    'text': full_text,
                    'confidence': avg_confidence,
                    'word_confidences': confidences,
                    'method': 'tesseract'
                }
            else:
                text = pytesseract.image_to_string(pil_image, config=self.tesseract_config)
                return {
                    'text': text.strip(),
                    'confidence': None,
                    'method': 'tesseract'
                }
                
        except Exception as e:
            print(f"Tesseract OCR failed: {e}")
            return {'text': '', 'confidence': 0, 'method': 'tesseract'}
    
    def extract_text_crnn(self, image):
        """Extract text using custom CRNN model"""
        if self.crnn_model is None:
            return {'text': '', 'confidence': 0, 'method': 'crnn'}
        
        try:
            # Preprocess image for CRNN
            processed_image = self.preprocess_for_crnn(image)
            
            # Convert to tensor
            if isinstance(processed_image, np.ndarray):
                tensor_image = torch.from_numpy(processed_image).float()
            else:
                tensor_image = torch.tensor(np.array(processed_image)).float()
            
            # Add batch dimension and normalize
            tensor_image = tensor_image.unsqueeze(0).unsqueeze(0) / 255.0
            tensor_image = tensor_image.to(self.device)
            
            # Inference
            with torch.no_grad():
                output = self.crnn_model(tensor_image)
                decoded_text = self.char_encoder.decode_prediction(output)
                
                # Calculate confidence (simplified)
                probs = torch.exp(output)
                max_probs = torch.max(probs, dim=2)[0]
                confidence = torch.mean(max_probs).item() * 100
                
                return {
                    'text': decoded_text[0] if decoded_text else '',
                    'confidence': confidence,
                    'method': 'crnn'
                }
                
        except Exception as e:
            print(f"CRNN OCR failed: {e}")
            return {'text': '', 'confidence': 0, 'method': 'crnn'}
    
    def preprocess_for_crnn(self, image, target_height=32, target_width=128):
        """Preprocess image for CRNN input"""
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Resize while maintaining aspect ratio
        h, w = image.shape
        aspect_ratio = w / h
        
        if aspect_ratio > target_width / target_height:
            # Image is wider
            new_width = target_width
            new_height = int(target_width / aspect_ratio)
        else:
            # Image is taller
            new_height = target_height
            new_width = int(target_height * aspect_ratio)
        
        resized = cv2.resize(image, (new_width, new_height))
        
        # Pad to target size
        pad_height = target_height - new_height
        pad_width = target_width - new_width
        
        top_pad = pad_height // 2
        bottom_pad = pad_height - top_pad
        left_pad = pad_width // 2
        right_pad = pad_width - left_pad
        
        padded = cv2.copyMakeBorder(resized, top_pad, bottom_pad, left_pad, right_pad, 
                                  cv2.BORDER_CONSTANT, value=255)
        
        return padded
    
    def extract_text_hybrid(self, image):
        """Extract text using both Tesseract and CRNN, return best result"""
        tesseract_result = self.extract_text_tesseract(image, return_confidence=True)
        
        results = [tesseract_result]
        
        if self.crnn_model is not None:
            crnn_result = self.extract_text_crnn(image)
            results.append(crnn_result)
        
        # Choose best result based on confidence and text length
        best_result = max(results, key=lambda x: (x['confidence'] or 0) * (len(x['text']) > 0))
        
        # Return all results for comparison
        return {
            'best_result': best_result,
            'all_results': results
        }
    
    def extract_from_regions(self, image, regions):
        """Extract text from multiple regions in an image"""
        results = []
        
        for i, region in enumerate(regions):
            if isinstance(region, tuple) and len(region) == 4:
                # Region is (x, y, w, h)
                x, y, w, h = region
                roi = image[y:y+h, x:x+w]
            else:
                # Region is already cropped image
                roi = region
            
            if roi.size > 0:
                result = self.extract_text_hybrid(roi)
                result['region_id'] = i
                result['bbox'] = region if isinstance(region, tuple) else None
                results.append(result)
        
        return results
    
    def batch_extract(self, images):
        """Extract text from multiple images"""
        results = []
        
        for i, image in enumerate(images):
            try:
                result = self.extract_text_hybrid(image)
                result['image_id'] = i
                results.append(result)
            except Exception as e:
                print(f"Failed to process image {i}: {e}")
                results.append({
                    'image_id': i,
                    'best_result': {'text': '', 'confidence': 0, 'method': 'failed'},
                    'all_results': []
                })
        
        return results

def test_ocr_engine():
    """Test the OCR engine with sample images"""
    ocr = OCREngine()
    
    # Create a test image with text
    test_image = np.ones((100, 400, 3), dtype=np.uint8) * 255
    cv2.putText(test_image, "Account: 1234567890", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(test_image, "Amount: $1,250.00", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    # Test OCR
    result = ocr.extract_text_hybrid(test_image)
    print("OCR Test Results:")
    print(f"Best result: {result['best_result']}")
    print(f"All results: {result['all_results']}")

if __name__ == "__main__":
    test_ocr_engine()