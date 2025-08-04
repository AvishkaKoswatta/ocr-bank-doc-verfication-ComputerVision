import cv2
import numpy as np
from PIL import Image
import os

class DocumentPreprocessor:
    def __init__(self):
        self.kernel = np.ones((3,3), np.uint8)
    
    def preprocess_image(self, image_path, output_path=None):
        """Complete preprocessing pipeline for document images"""
        # Read image
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
        else:
            image = image_path
            
        if image is None:
            raise ValueError("Could not load image")
        
        # Apply preprocessing steps
        processed = self.deskew_image(image)
        processed = self.enhance_contrast(processed)
        processed = self.denoise_image(processed)
        processed = self.binarize_image(processed)
        
        # Save if output path provided
        if output_path:
            cv2.imwrite(output_path, processed)
        
        return processed
    
    def deskew_image(self, image):
        """Correct skewed documents using Hough line detection"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        # Detect lines
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
        
        if lines is not None:
            # Calculate average angle
            angles = []
            for rho, theta in lines[:min(10, len(lines)), 0]:
                angle = np.degrees(theta) - 90
                angles.append(angle)
            
            if angles:
                median_angle = np.median(angles)
                
                # Rotate image if angle is significant
                if abs(median_angle) > 0.5:
                    return self.rotate_image(image, median_angle)
        
        return image
    
    def rotate_image(self, image, angle):
        """Rotate image by given angle"""
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        
        # Get rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Calculate new dimensions
        cos = np.abs(rotation_matrix[0, 0])
        sin = np.abs(rotation_matrix[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        
        # Adjust rotation matrix for new center
        rotation_matrix[0, 2] += (new_w / 2) - center[0]
        rotation_matrix[1, 2] += (new_h / 2) - center[1]
        
        # Apply rotation
        rotated = cv2.warpAffine(image, rotation_matrix, (new_w, new_h), 
                                flags=cv2.INTER_CUBIC, 
                                borderMode=cv2.BORDER_REPLICATE)
        
        return rotated
    
    def enhance_contrast(self, image):
        """Enhance image contrast using CLAHE"""
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        
        # Merge channels and convert back
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        return enhanced
    
    def denoise_image(self, image):
        """Remove noise using bilateral filter"""
        return cv2.bilateralFilter(image, 9, 75, 75)
    
    def binarize_image(self, image):
        """Convert to binary image using adaptive thresholding"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Adaptive thresholding
        binary = cv2.adaptiveThreshold(blurred, 255, 
                                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY, 11, 2)
        
        return binary
    
    def detect_text_regions(self, image):
        """Detect text regions using MSER"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Create MSER detector
        mser = cv2.MSER_create()
        regions, _ = mser.detectRegions(gray)
        
        # Create bounding boxes
        boxes = []
        for region in regions:
            x, y, w, h = cv2.boundingRect(region.reshape(-1, 1, 2))
            # Filter by size
            if w > 10 and h > 10 and w < gray.shape[1]//2:
                boxes.append((x, y, w, h))
        
        return boxes
    
    def crop_text_regions(self, image, boxes, padding=5):
        """Extract text regions as separate images"""
        regions = []
        for x, y, w, h in boxes:
            # Add padding
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.shape[1], x + w + padding)
            y2 = min(image.shape[0], y + h + padding)
            
            region = image[y1:y2, x1:x2]
            if region.size > 0:
                regions.append(region)
        
        return regions

def preprocess_batch(input_dir, output_dir):
    """Preprocess all images in a directory"""
    preprocessor = DocumentPreprocessor()
    
    os.makedirs(output_dir, exist_ok=True)
    
    for filename in os.listdir(input_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tiff', '.bmp')):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, f"processed_{filename}")
            
            try:
                preprocessor.preprocess_image(input_path, output_path)
                print(f"Processed: {filename}")
            except Exception as e:
                print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    # Example usage
    preprocessor = DocumentPreprocessor()
    
    # Test with a sample image
    sample_image = "data/raw_images/sample_bank_doc.jpg"
    if os.path.exists(sample_image):
        processed = preprocessor.preprocess_image(sample_image)
        cv2.imshow("Original vs Processed", processed)
        cv2.waitKey(0)
        cv2.destroyAllWindows()