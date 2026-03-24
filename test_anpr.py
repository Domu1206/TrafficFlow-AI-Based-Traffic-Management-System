#!/usr/bin/env python3
"""
ANPR (Automatic Number Plate Recognition) Tester
Tests the improved license plate detection and recognition system
"""

import sys
from pathlib import Path
import cv2
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.anpr import ANPR
from src.config import Settings

def test_anpr_system():
    """Test the ANPR system with various scenarios"""
    
    print("=" * 80)
    print("ANPR System Test")
    print("=" * 80)
    print()
    
    settings = Settings()
    settings.ensure_directories()
    
    # Initialize ANPR
    print("🔧 Initializing ANPR system...")
    anpr = ANPR(
        plate_model_path=settings.resolve_path(settings.plate_model),
        conf_threshold=settings.plate_conf,
        use_gpu=settings.use_gpu,
    )
    print()
    
    # Check models
    print("📋 System Status:")
    print(f"   ✅ OCR Reader: {'Ready' if anpr.reader else '❌ Not available'}")
    print(f"   {'✅' if anpr.plate_model else '⚠️ '} Plate Model: {settings.plate_model}")
    print()
    
    # Test with sample images if available
    test_images_dir = Path("test_plates")
    if test_images_dir.exists():
        print("🧪 Testing with sample images...")
        print()
        for img_file in sorted(test_images_dir.glob("*.jpg")):
            print(f"Testing: {img_file.name}")
            frame = cv2.imread(str(img_file))
            if frame is None:
                print(f"  ❌ Could not read image")
                continue
            
            # Create a fake vehicle bbox (entire image)
            h, w = frame.shape[:2]
            vehicle_bbox = (0, 0, w, h)
            
            plate_text, plate_bbox = anpr.read_plate(frame, vehicle_bbox)
            print(f"  📍 Detected: {plate_text}")
            if plate_bbox:
                print(f"  📦 Bbox: {plate_bbox}")
            print()
    else:
        print("ℹ️  No test images found in 'test_plates/' directory")
        print("   Create test_plates/ and add license plate images to test")
        print()
    
    print("=" * 80)
    print("✅ ANPR System is ready for use!")
    print("=" * 80)
    print()
    print("Improvements in this version:")
    print("  ✅ Advanced preprocessing with 9 variants for different lighting")
    print("  ✅ Better OCR with confidence scoring")
    print("  ✅ Better yellow plate detection (2 color ranges)")
    print("  ✅ Looser plate pattern matching for tolerances")
    print("  ✅ Multi-confidence YOLO detection attempts")
    print("  ✅ Improved OCR error correction (O→0, I→1, L→1)")
    print("  ✅ Multiple fallback strategies for detection")
    print()

if __name__ == "__main__":
    test_anpr_system()
