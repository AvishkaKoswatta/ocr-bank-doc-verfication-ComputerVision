#!/usr/bin/env python3
"""
OCR Document Verification Pipeline - Main Entry Point

This script demonstrates the complete end-to-end pipeline for OCR-based document verification.
It can be run in different modes: CLI processing, web app, or training.
"""

import os
import sys
import argparse
import cv2
import numpy as np
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))

from src.preprocessing import DocumentPreprocessor
from src.ocr_engine import OCREngine
from src.spell_correction import SpellCorrector
from src.verification import DocumentVerifier
from src.dataset_loader import DocumentDatasetLoader

def setup_directories():
    """Create necessary directories"""
    directories = [
        'data/raw_images',
        'data/processed_images', 
        'data/extracted_text',
        'models',
        'web_app/static/uploads'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("✓ Directory structure created")

def process_single_document(image_path, output_dir=None):
    """Process a single document through the complete pipeline"""
    print(f"\n🔄 Processing document: {image_path}")
    print("=" * 60)
    
    # Initialize components
    preprocessor = DocumentPreprocessor()
    ocr_engine = OCREngine()
    spell_corrector = SpellCorrector()
    verifier = DocumentVerifier()
    
    try:
        # Step 1: Preprocessing
        print("📷 Step 1: Image preprocessing...")
        processed_image = preprocessor.preprocess_image(image_path)
        
        if output_dir:
            processed_path = os.path.join(output_dir, f"processed_{os.path.basename(image_path)}")
            cv2.imwrite(processed_path, processed_image)
            print(f"   Saved processed image: {processed_path}")
        
        # Step 2: OCR
        print("👁️  Step 2: OCR text extraction...")
        ocr_result = ocr_engine.extract_text_hybrid(processed_image)
        raw_text = ocr_result['best_result']['text']
        ocr_confidence = ocr_result['best_result']['confidence']
        ocr_method = ocr_result['best_result']['method']
        
        print(f"   Method: {ocr_method}")
        print(f"   Confidence: {ocr_confidence:.1f}%")
        print(f"   Raw text preview: {raw_text[:100]}...")
        
        # Step 3: Spell correction
        print("✏️  Step 3: Spell correction...")
        corrected_text, spell_confidence = spell_corrector.correct_text(raw_text)
        print(f"   Spell correction confidence: {spell_confidence:.2f}")
        
        # Step 4: Field extraction
        print("📝 Step 4: Field extraction...")
        extracted_fields = verifier.extract_fields(corrected_text)
        print(f"   Extracted {len(extracted_fields)} fields:")
        for field, value in extracted_fields.items():
            print(f"     - {field}: {value}")
        
        # Step 5: Field correction
        print("🔧 Step 5: Field-level spell correction...")
        corrected_fields = spell_corrector.correct_extracted_fields(extracted_fields)
        
        # Step 6: Verification
        print("✅ Step 6: Document verification...")
        final_fields = {k: v['corrected'] for k, v in corrected_fields.items()}
        verification_result = verifier.verify_document(final_fields, 'generic')
        
        # Display results
        print("\n📊 PROCESSING RESULTS")
        print("=" * 60)
        print(f"Document Status: {'✅ VALID' if verification_result['is_valid'] else '❌ INVALID'}")
        print(f"Overall Confidence: {verification_result['overall_confidence']:.2f}")
        print(f"Fields Extracted: {len(extracted_fields)}")
        print(f"Validation Errors: {len(verification_result['validation_errors'])}")
        print(f"Warnings: {len(verification_result['warnings'])}")
        
        if verification_result['validation_errors']:
            print("\n❌ Validation Errors:")
            for error in verification_result['validation_errors']:
                print(f"   - {error}")
        
        if verification_result['warnings']:
            print("\n⚠️  Warnings:")
            for warning in verification_result['warnings']:
                print(f"   - {warning}")
        
        print("\n📋 EXTRACTED FIELDS:")
        print("-" * 40)
        for field_name, field_info in verification_result['fields'].items():
            status = "✅" if field_info['is_valid'] else "❌"
            confidence = field_info['confidence']
            print(f"{status} {field_name}: {field_info['value']} (confidence: {confidence:.2f})")
        
        # Save results if output directory specified
        if output_dir:
            # Save extracted text
            text_file = os.path.join(output_dir, f"extracted_text_{os.path.basename(image_path)}.txt")
            with open(text_file, 'w', encoding='utf-8') as f:
                f.write(f"Raw OCR Text:\n{raw_text}\n\n")
                f.write(f"Corrected Text:\n{corrected_text}\n\n")
                f.write("Extracted Fields:\n")
                for field, value in final_fields.items():
                    f.write(f"{field}: {value}\n")
            
            # Save verification report
            report_file = os.path.join(output_dir, f"verification_report_{os.path.basename(image_path)}.txt")
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(verifier.generate_verification_report(verification_result))
            
            print(f"\n💾 Results saved to: {output_dir}")
        
        return {
            'success': True,
            'raw_text': raw_text,
            'corrected_text': corrected_text,
            'extracted_fields': final_fields,
            'verification_result': verification_result
        }
        
    except Exception as e:
        print(f"❌ Error processing document: {e}")
        return {'success': False, 'error': str(e)}

def process_batch(input_dir, output_dir):
    """Process all images in a directory"""
    print(f"\n🔄 Batch processing: {input_dir}")
    
    image_extensions = {'.png', '.jpg', '.jpeg', '.tiff', '.bmp'}
    image_files = []
    
    for file_path in Path(input_dir).iterdir():
        if file_path.suffix.lower() in image_extensions:
            image_files.append(str(file_path))
    
    if not image_files:
        print("❌ No image files found in the specified directory")
        return
    
    print(f"📁 Found {len(image_files)} image files")
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    results = []
    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {os.path.basename(image_path)}")
        result = process_single_document(image_path, output_dir)
        results.append(result)
    
    # Summary
    successful = sum(1 for r in results if r['success'])
    print(f"\n📊 BATCH PROCESSING SUMMARY")
    print("=" * 60)
    print(f"Total files: {len(image_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(image_files) - successful}")
    print(f"Success rate: {successful/len(image_files)*100:.1f}%")

def create_sample_images():
    """Create sample document images for testing"""
    print("🎨 Creating sample document images...")
    
    from src.dataset_loader import DocumentDatasetLoader
    
    loader = DocumentDatasetLoader()
    loader.create_synthetic_dataset(10)
    
    # Save sample images
    sample_dir = "data/raw_images"
    Path(sample_dir).mkdir(parents=True, exist_ok=True)
    
    for i, item in enumerate(loader.dataset):
        image = item['image']
        image_path = os.path.join(sample_dir, f"sample_document_{i:02d}.png")
        image.save(image_path)
    
    print(f"✅ Created {len(loader.dataset)} sample images in {sample_dir}")
    return sample_dir

def run_web_app():
    """Run the web application"""
    print("🌐 Starting web application...")
    try:
        from web_app.app import app
        print("Visit http://localhost:5000 to access the application")
        app.run(debug=True, host='0.0.0.0', port=5000)
    except ImportError as e:
        print(f"❌ Failed to start web app: {e}")
        print("Make sure Flask is installed: pip install flask")

def train_crnn_model():
    """Train the CRNN model (simplified training loop)"""
    print("🤖 Training CRNN model...")
    
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from models.crnn_model import create_crnn_model, CTCLoss, CharacterEncoder
        from src.dataset_loader import DocumentDatasetLoader
        
        # Load dataset
        loader = DocumentDatasetLoader()
        if not loader.load_dataset():
            print("❌ Failed to load dataset")
            return
        
        # Create model
        model, encoder = create_crnn_model()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        
        # Setup training
        criterion = CTCLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Get dataloader
        dataloader = loader.get_dataloader(batch_size=8, shuffle=True)
        
        print(f"Training on device: {device}")
        print(f"Dataset size: {len(loader.dataset)}")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        
        # Simple training loop (for demonstration)
        model.train()
        for epoch in range(2):  # Short training for demo
            total_loss = 0
            for batch_idx, batch in enumerate(dataloader):
                images = batch['images'].to(device)
                texts = batch['texts']
                
                # Encode texts
                targets = []
                target_lengths = []
                for text in texts:
                    encoded = encoder.encode(text)
                    targets.extend(encoded)
                    target_lengths.append(len(encoded))
                
                targets = torch.IntTensor(targets)
                target_lengths = torch.IntTensor(target_lengths)
                input_lengths = torch.IntTensor([images.size(3)] * images.size(0))
                
                optimizer.zero_grad()
                outputs = model(images)
                
                try:
                    loss = criterion(outputs, targets, input_lengths, target_lengths)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                except Exception as e:
                    print(f"Error in batch {batch_idx}: {e}")
                    continue
                
                if batch_idx % 5 == 0:
                    print(f'Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.4f}')
        
        # Save model
        model_path = "models/trained_model.pth"
        torch.save({
            'model_state_dict': model.state_dict(),
            'encoder': encoder,
            'epoch': epoch + 1
        }, model_path)
        
        print(f"✅ Model saved to {model_path}")
        
    except ImportError as e:
        print(f"❌ Training requires PyTorch: {e}")
    except Exception as e:
        print(f"❌ Training failed: {e}")

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='OCR Document Verification Pipeline')
    parser.add_argument('mode', choices=['single', 'batch', 'web', 'train', 'demo'], 
                       help='Processing mode')
    parser.add_argument('--input', '-i', help='Input file or directory path')
    parser.add_argument('--output', '-o', help='Output directory path')
    parser.add_argument('--create-samples', action='store_true', 
                       help='Create sample images for testing')
    
    args = parser.parse_args()
    
    # Setup directories
    setup_directories()
    
    if args.mode == 'single':
        if not args.input:
            print("❌ Input file path required for single mode")
            sys.exit(1)
        
        if not os.path.exists(args.input):
            print(f"❌ Input file not found: {args.input}")
            sys.exit(1)
        
        output_dir = args.output or 'data/processed_images'
        process_single_document(args.input, output_dir)
    
    elif args.mode == 'batch':
        if not args.input:
            print("❌ Input directory path required for batch mode")
            sys.exit(1)
        
        if not os.path.exists(args.input):
            print(f"❌ Input directory not found: {args.input}")
            sys.exit(1)
        
        output_dir = args.output or 'data/processed_images'
        process_batch(args.input, output_dir)
    
    elif args.mode == 'web':
        run_web_app()
    
    elif args.mode == 'train':
        train_crnn_model()
    
    elif args.mode == 'demo':
        # Create sample images and process them
        if args.create_samples:
            sample_dir = create_sample_images()
        else:
            sample_dir = 'data/raw_images'
        
        if os.path.exists(sample_dir):
            output_dir = args.output or 'data/demo_results'
            process_batch(sample_dir, output_dir)
        else:
            print("❌ No sample images found. Use --create-samples to generate them.")

if __name__ == '__main__':
    print("🚀 OCR Document Verification Pipeline")
    print("=" * 60)
    
    if len(sys.argv) == 1:
        print("Usage examples:")
        print("  python main.py single -i path/to/document.jpg")
        print("  python main.py batch -i path/to/images/ -o path/to/output/")
        print("  python main.py web")
        print("  python main.py demo --create-samples")
        print("  python main.py train")
        print("\nFor detailed help: python main.py -h")
    else:
        main()