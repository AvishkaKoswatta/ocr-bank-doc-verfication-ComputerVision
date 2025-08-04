from flask import Flask, render_template, request, jsonify, redirect, url_for
import os
import sys
import cv2
import numpy as np
from PIL import Image
import json
from werkzeug.utils import secure_filename
import base64
import io

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import DocumentPreprocessor
from src.ocr_engine import OCREngine
from src.spell_correction import SpellCorrector
from src.verification import DocumentVerifier

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'web_app/static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize components
preprocessor = DocumentPreprocessor()
ocr_engine = OCREngine()
spell_corrector = SpellCorrector()
document_verifier = DocumentVerifier()

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def image_to_base64(image_path):
    """Convert image to base64 for display in web interface"""
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
    except:
        return None

@app.route('/')
def index():
    """Main upload page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and processing"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        try:
            # Save uploaded file
            filename = secure_filename(file.filename)
            timestamp = str(int(time.time()))
            filename = f"{timestamp}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Process the document
            result = process_document(filepath)
            result['filename'] = filename
            result['original_image'] = image_to_base64(filepath)
            
            return jsonify(result)
            
        except Exception as e:
            return jsonify({'error': f'Processing failed: {str(e)}'}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/process_url', methods=['POST'])
def process_url():
    """Process document from URL (for demo purposes)"""
    try:
        data = request.get_json()
        image_url = data.get('url', '')
        
        if not image_url:
            return jsonify({'error': 'No URL provided'}), 400
        
        # For demo, create a sample document
        result = create_demo_result()
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'URL processing failed: {str(e)}'}), 500

def process_document(image_path):
    """Complete document processing pipeline"""
    try:
        # Step 1: Preprocess image
        print("Step 1: Preprocessing image...")
        processed_image = preprocessor.preprocess_image(image_path)
        
        # Save preprocessed image for display
        processed_path = image_path.replace('.', '_processed.')
        cv2.imwrite(processed_path, processed_image)
        
        # Step 2: OCR text extraction
        print("Step 2: Extracting text with OCR...")
        ocr_result = ocr_engine.extract_text_hybrid(processed_image)
        
        # Step 3: Spell correction
        print("Step 3: Applying spell correction...")
        corrected_text, spell_confidence = spell_corrector.correct_text(
            ocr_result['best_result']['text']
        )
        
        # Step 4: Extract structured fields
        print("Step 4: Extracting structured fields...")
        extracted_fields = document_verifier.extract_fields(corrected_text)
        
        # Step 5: Correct extracted fields
        corrected_fields = spell_corrector.correct_extracted_fields(extracted_fields)
        
        # Step 6: Verify document
        print("Step 5: Verifying document...")
        verification_result = document_verifier.verify_document(
            {k: v['corrected'] for k, v in corrected_fields.items()},
            document_type='generic'
        )
        
        # Compile results
        result = {
            'success': True,
            'processing_steps': {
                'preprocessing': {
                    'status': 'completed',
                    'processed_image': image_to_base64(processed_path)
                },
                'ocr': {
                    'status': 'completed',
                    'raw_text': ocr_result['best_result']['text'],
                    'confidence': ocr_result['best_result']['confidence'],
                    'method': ocr_result['best_result']['method'],
                    'all_results': ocr_result['all_results']
                },
                'spell_correction': {
                    'status': 'completed',
                    'corrected_text': corrected_text,
                    'confidence': spell_confidence
                },
                'field_extraction': {
                    'status': 'completed',
                    'fields': corrected_fields
                },
                'verification': {
                    'status': 'completed',
                    'result': verification_result,
                    'report': document_verifier.generate_verification_report(verification_result)
                }
            },
            'summary': {
                'document_valid': verification_result['is_valid'],
                'overall_confidence': verification_result['overall_confidence'],
                'extracted_fields_count': len(extracted_fields),
                'validation_errors': len(verification_result['validation_errors']),
                'warnings': len(verification_result['warnings'])
            }
        }
        
        return result
        
    except Exception as e:
        print(f"Error processing document: {e}")
        return {
            'success': False,
            'error': str(e),
            'processing_steps': {}
        }

def create_demo_result():
    """Create a demo result for testing the interface"""
    return {
        'success': True,
        'filename': 'demo_document.jpg',
        'processing_steps': {
            'preprocessing': {
                'status': 'completed',
                'processed_image': None
            },
            'ocr': {
                'status': 'completed',
                'raw_text': 'Account Number: 1234567890 Account Holder: John Doe Balance: $1,250.00 Date: 12/15/2024',
                'confidence': 85.5,
                'method': 'tesseract',
                'all_results': [
                    {'text': 'Account Number: 1234567890 Account Holder: John Doe Balance: $1,250.00 Date: 12/15/2024', 'confidence': 85.5, 'method': 'tesseract'}
                ]
            },
            'spell_correction': {
                'status': 'completed',
                'corrected_text': 'Account Number: 1234567890 Account Holder: John Doe Balance: $1,250.00 Date: 12/15/2024',
                'confidence': 0.95
            },
            'field_extraction': {
                'status': 'completed',
                'fields': {
                    'account_number': {'original': '1234567890', 'corrected': '1234567890', 'confidence': 1.0},
                    'account_holder': {'original': 'John Doe', 'corrected': 'John Doe', 'confidence': 1.0},
                    'amount': {'original': '$1,250.00', 'corrected': '$1,250.00', 'confidence': 1.0},
                    'date': {'original': '12/15/2024', 'corrected': '12/15/2024', 'confidence': 1.0}
                }
            },
            'verification': {
                'status': 'completed',
                'result': {
                    'document_type': 'generic',
                    'is_valid': True,
                    'overall_confidence': 0.92,
                    'fields': {
                        'account_number': {'value': '1234567890', 'is_valid': True, 'confidence': 1.0, 'message': 'Valid account number format'},
                        'account_holder': {'value': 'John Doe', 'is_valid': True, 'confidence': 0.8, 'message': 'Field present'},
                        'amount': {'value': '$1,250.00', 'is_valid': True, 'confidence': 1.0, 'message': 'Valid amount'},
                        'date': {'value': '12/15/2024', 'is_valid': True, 'confidence': 1.0, 'message': 'Valid date'}
                    },
                    'missing_required_fields': [],
                    'validation_errors': [],
                    'warnings': []
                },
                'report': 'Document Verification Report\n========================================\nDocument Type: generic\nOverall Valid: ✓\nOverall Confidence: 0.92\n\nField Validation Results:\n------------------------------\n✓ account_number: 1234567890\n   Confidence: 1.00\n   Message: Valid account number format\n\n✓ account_holder: John Doe\n   Confidence: 0.80\n   Message: Field present\n\n✓ amount: $1,250.00\n   Confidence: 1.00\n   Message: Valid amount\n\n✓ date: 12/15/2024\n   Confidence: 1.00\n   Message: Valid date'
            }
        },
        'summary': {
            'document_valid': True,
            'overall_confidence': 0.92,
            'extracted_fields_count': 4,
            'validation_errors': 0,
            'warnings': 0
        }
    }

@app.route('/result/<filename>')
def show_result(filename):
    """Show processing results"""
    return render_template('result.html', filename=filename)

@app.route('/api/demo')
def demo_endpoint():
    """API endpoint for demo data"""
    return jsonify(create_demo_result())

import time

if __name__ == '__main__':
    print("Starting OCR Document Verification Web App...")
    print("Visit http://localhost:5000 to access the application")
    app.run(debug=True, host='0.0.0.0', port=5000)