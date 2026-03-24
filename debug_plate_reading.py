#!/usr/bin/env python3
"""
ANPR Plate OCR Debugging Tool
Tests plate reading with detailed debugging output
"""

import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from src.anpr import ANPR
from src.config import Settings

def test_plate_reading():
    """Test plate reading on a single vehicle crop or image"""
    
    print("=" * 80)
    print("ANPR Plate Reading Debug Tool")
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
    print(f"   OCR Ready: {anpr.reader is not None}")
    print(f"   Model Ready: {anpr.plate_model is not None}")
    print()
    
    # Test image path
    test_image = "test_image.jpg"
    
    if not Path(test_image).exists():
        print(f"⚠️  Test image '{test_image}' not found")
        print()
        print("To test the system:")
        print(f"  1. Place an image with a motorcycle/car in '{test_image}'")
        print("  2. Run this script again")
        print()
        print("Current preprocessing variants: 15")
        print("  - 3x CLAHE variants")
        print("  - 2x Thresholding variants")
        print("  - 3x Adaptive thresholding")
        print("  - 4x Upscaled variants")
        print("  - 2x Special (inverted, edge detection)")
        print()
        return
    
    print(f"📸 Loading test image: {test_image}")
    frame = cv2.imread(test_image)
    
    if frame is None:
        print("❌ Could not read image")
        return
    
    h, w = frame.shape[:2]
    print(f"   Image size: {w}x{h}")
    print()
    
    # Create fake vehicle bbox (entire image for testing)
    vehicle_bbox = (0, 0, w, h)
    
    print("🚀 Reading plate...")
    plate_text, plate_bbox = anpr.read_plate(frame, vehicle_bbox)
    
    print(f"✅ Result: {plate_text}")
    if plate_bbox:
        x1, y1, x2, y2 = plate_bbox
        print(f"   Position: ({x1}, {y1}) to ({x2}, {y2})")
        print(f"   Size: {x2-x1}x{y2-y1}")
    
    print()
    print("=" * 80)
    
    if plate_text == "UNREADABLE":
        print("⚠️  Plate could not be read")
        print()
        print("Debugging steps:")
        print("  1. Check if the plate is visible in the image")
        print("  2. Check if the plate is yellow/orange colored")
        print("  3. Try different images with better lighting")
        print("  4. Check if the text is clearly printed on the plate")
    else:
        print("✅ Plate successfully read!")
        print(f"   Detected: {plate_text}")
    
    print()

if __name__ == "__main__":
    test_plate_reading()
