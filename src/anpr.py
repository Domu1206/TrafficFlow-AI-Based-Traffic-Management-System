from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Tuple

import cv2
import easyocr
import numpy as np
from ultralytics import YOLO

from .geometry import BBox, clip_bbox


class ANPR:
    # Indian-style number plate patterns
    # Standard: KA04HG839, Alternative: KA 04 HG 839, KA04-HG-839
    _INDIAN_PLATE_REGEX = r"^[A-Z]{2}\d{1,2}[A-Z]{1,2}\d{4}$"
    _LOOSER_PLATE_REGEX = r"^[A-Z]{2}\d{1,3}[A-Z]{1,3}\d{3,4}$"

    def __init__(
        self,
        plate_model_path: str,
        conf_threshold: float = 0.25,
        use_gpu: bool = False,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.plate_model: YOLO | None = None
        self.reader: easyocr.Reader | None = None
        self.use_gpu = use_gpu

        model_path = plate_model_path.strip()
        try:
            path_obj = Path(model_path)
            if path_obj.exists() or model_path.startswith("http"):
                print(f"Loading plate model: {model_path}")
                self.plate_model = YOLO(model_path)
        except Exception as e:
            print(f"Warning: Could not load plate model: {e}")
            self.plate_model = None

        try:
            self.reader = easyocr.Reader(["en"], gpu=use_gpu)
        except Exception as e:
            print(f"Warning: Could not load OCR reader: {e}")
            self.reader = None

    @staticmethod
    def _sanitize(text: str) -> str:
        """Remove special characters and normalize text."""
        cleaned = re.sub(r"[^A-Za-z0-9]", "", text).upper()
        # Remove common OCR errors
        cleaned = cleaned.replace("O", "0") if cleaned.count("O") > cleaned.count("0") else cleaned
        cleaned = cleaned.replace("I", "1") if cleaned.count("I") > cleaned.count("1") else cleaned
        cleaned = cleaned.replace("L", "1") if cleaned.count("L") > cleaned.count("1") else cleaned
        return cleaned

    @classmethod
    def _is_valid_plate(cls, text: str) -> bool:
        """Check if text matches Indian number plate pattern.
        
        Tries strict pattern first, then looser pattern.
        """
        if not text or len(text) < 8:
            return False
        # Strict pattern
        if bool(re.match(cls._INDIAN_PLATE_REGEX, text)):
            return True
        # Looser pattern (for minor variations)
        return bool(re.match(cls._LOOSER_PLATE_REGEX, text))

    @staticmethod
    def _preprocess_advanced(crop: np.ndarray) -> list[np.ndarray]:
        """Advanced preprocessing for license plate OCR.
        
        Generates multiple variants optimized for different lighting conditions.
        Prioritizes the most effective variants for Indian motorcycle plates.
        """
        variants = []
        
        try:
            # Ensure crop is BGR
            if crop.ndim != 3:
                crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            
            h, w = crop.shape[:2]
            
            # Original crop
            variants.append(crop)
            
            # Convert to grayscale
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            variants.append(gray)
            
            # VARIANT 1: Bilateral filtering (noise reduction while preserving edges)
            bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
            variants.append(bilateral)
            
            # VARIANT 2: CLAHE (Contrast Limited Adaptive Histogram Equalization)
            # This is very effective for uneven lighting on plates
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced_clahe = clahe.apply(gray)
            variants.append(enhanced_clahe)
            
            # VARIANT 3: Morphological closing (fills small holes in text)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            morph_close = cv2.morphologyEx(bilateral, cv2.MORPH_CLOSE, kernel)
            variants.append(morph_close)
            
            # VARIANT 4: Standard histogram equalization
            hist_eq = cv2.equalizeHist(gray)
            variants.append(hist_eq)
            
            # VARIANT 5: Adaptive histogram equalization (per-region)
            clahe2 = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
            enhanced_strong = clahe2.apply(gray)
            variants.append(enhanced_strong)
            
            # VARIANT 6: Otsu's thresholding on bilateral
            _, thresh_bilateral = cv2.threshold(bilateral, 0, 255, 
                                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            variants.append(thresh_bilateral)
            
            # VARIANT 7: Adaptive thresholding (handles varying illumination)
            thresh_adaptive = cv2.adaptiveThreshold(gray, 255, 
                                                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                    cv2.THRESH_BINARY, 11, 2)
            variants.append(thresh_adaptive)
            
            # VARIANT 8: Adaptive thresholding with smaller window
            thresh_adaptive_small = cv2.adaptiveThreshold(gray, 255,
                                                          cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                          cv2.THRESH_BINARY, 7, 3)
            variants.append(thresh_adaptive_small)
            
            # VARIANT 9: Inverted adaptive
            thresh_adaptive_inv = cv2.bitwise_not(thresh_adaptive)
            variants.append(thresh_adaptive_inv)
            
            # VARIANT 10: Upscaled bilateral (2x magnification for better OCR)
            upscaled_bilateral = cv2.resize(bilateral, (w * 2, h * 2), 
                                           interpolation=cv2.INTER_CUBIC)
            variants.append(upscaled_bilateral)
            
            # VARIANT 11: Upscaled CLAHE enhanced
            upscaled_enhanced = cv2.resize(enhanced_clahe, (w * 2, h * 2),
                                          interpolation=cv2.INTER_CUBIC)
            variants.append(upscaled_enhanced)
            
            # VARIANT 12: Upscaled histogram equalized
            upscaled_hist = cv2.resize(hist_eq, (w * 2, h * 2),
                                      interpolation=cv2.INTER_CUBIC)
            variants.append(upscaled_hist)
            
            # VARIANT 13: Upscaled with strong enhancement
            upscaled_strong = cv2.resize(enhanced_strong, (w * 2, h * 2),
                                        interpolation=cv2.INTER_CUBIC)
            variants.append(upscaled_strong)
            
            # VARIANT 14: Inverted binary
            _, thresh_inv = cv2.threshold(bilateral, 0, 255,
                                         cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            variants.append(thresh_inv)
            
            # VARIANT 15: Canny edge detection (helps with character boundaries)
            edges = cv2.Canny(bilateral, 50, 150)
            variants.append(edges)
            
        except Exception as e:
            print(f"Warning: Error in preprocessing: {e}")
            # Return at least the original
            if len(variants) == 0:
                variants.append(crop)
        
        return variants

    def _detect_yellow_plate_region(self, vehicle_crop: np.ndarray) -> Optional[BBox]:
        """Detect yellow license plate region using HSV color space.
        
        Uses multiple color ranges to handle different lighting conditions.
        Indian number plates are bright yellow/orange.
        """
        if vehicle_crop.size == 0:
            return None

        try:
            hsv = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2HSV)
            h, w = vehicle_crop.shape[:2]
            
            # Multiple color ranges for robustness
            # Range 1: Bright yellow (standard condition)
            lower_yellow1 = np.array([15, 100, 100])
            upper_yellow1 = np.array([35, 255, 255])
            
            # Range 2: Orange-yellow (different lighting)
            lower_yellow2 = np.array([10, 80, 80])
            upper_yellow2 = np.array([40, 255, 255])
            
            # Combine masks
            mask1 = cv2.inRange(hsv, lower_yellow1, upper_yellow1)
            mask2 = cv2.inRange(hsv, lower_yellow2, upper_yellow2)
            mask = cv2.bitwise_or(mask1, mask2)
            
            # Morphological operations to clean noise
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return None
            
            plate_candidates: list[tuple[float, BBox]] = []
            
            for contour in contours:
                x, y, cw, ch = cv2.boundingRect(contour)
                area = cw * ch
                
                # Filter by aspect ratio and size
                # Bike plates: 3:1 to 4:1, Car plates: 4:1 to 6:1
                aspect_ratio = cw / max(1, ch)
                if area < 300 or aspect_ratio < 2.0 or aspect_ratio > 8.0:
                    continue
                
                # Plates usually in bottom half of vehicle
                vertical_score = (h - y) / max(1, h)
                if vertical_score < 0.2:
                    continue
                
                # Prefer bottom-center position
                center_score = 1.0 - abs((x + cw / 2) - w / 2) / w
                score = vertical_score * 0.6 + center_score * 0.4 + (area / (h * w)) * 0.1
                plate_candidates.append((score, (x, y, x + cw, y + ch)))
            
            if not plate_candidates:
                return None
            
            # Return highest scored candidate
            plate_candidates.sort(key=lambda item: item[0], reverse=True)
            _, best_bbox = plate_candidates[0]
            return best_bbox
        except Exception as e:
            print(f"Warning: Error in yellow plate detection: {e}")
            return None

    def _best_plate_crop(self, vehicle_crop: np.ndarray) -> tuple[np.ndarray, Optional[BBox]]:
        """Return cropped image containing the license plate.
        
        Detection strategy (in order of priority):
        1. Yellow color detection - most reliable for Indian plates
        2. YOLO plate detection model - if available
        3. Geometric heuristics - fallback approach
        
        Each strategy tries multiple configurations for robustness.
        """
        h, w = vehicle_crop.shape[:2]
        
        # **Strategy 1: Yellow region detection (most reliable for Indian plates)**
        yellow_bbox = self._detect_yellow_plate_region(vehicle_crop)
        if yellow_bbox is not None:
            x1, y1, x2, y2 = yellow_bbox
            
            # Generous expansion to capture full plate with context
            crop_h = y2 - y1
            crop_w = x2 - x1
            
            pad_x = max(3, int(crop_w * 0.20))  # More generous horizontal padding
            pad_y = max(3, int(crop_h * 0.35))  # More generous vertical padding
            
            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(w, x2 + pad_x)
            y2 = min(h, y2 + pad_y)
            
            plate_crop = vehicle_crop[y1:y2, x1:x2]
            if plate_crop.size > 100:  # Ensure reasonable size
                return plate_crop, (x1, y1, x2, y2)
        
        # **Strategy 2: YOLO plate detection (if model available)**
        if self.plate_model is not None:
            try:
                # Try multiple confidence thresholds
                for conf_threshold in [0.35, 0.30, 0.25, 0.20, 0.15, 0.10]:
                    result = self.plate_model.predict(vehicle_crop, conf=conf_threshold, verbose=False)[0]
                    if result.boxes is not None and len(result.boxes) > 0:
                        # Get highest confidence detection
                        confs = result.boxes.conf.detach().cpu().numpy()
                        idx = int(np.argmax(confs))
                        x1, y1, x2, y2 = result.boxes.xyxy[idx].detach().cpu().numpy().astype(int).tolist()
                        x1, y1, x2, y2 = clip_bbox((x1, y1, x2, y2), w, h)
                        
                        # Generous expansion
                        crop_h = y2 - y1
                        crop_w = x2 - x1
                        pad_x = max(3, int(crop_w * 0.15))
                        pad_y = max(3, int(crop_h * 0.30))
                        
                        x1 = max(0, x1 - pad_x)
                        y1 = max(0, y1 - pad_y)
                        x2 = min(w, x2 + pad_x)
                        y2 = min(h, y2 + pad_y)
                        
                        plate_crop = vehicle_crop[y1:y2, x1:x2]
                        if plate_crop.size > 100:
                            return plate_crop, (x1, y1, x2, y2)
            except Exception as e:
                pass
        
        # **Strategy 3: Geometric heuristics - Multiple bottom regions**
        # Try different vertical positions to find plate
        for bottom_ratio in [0.40, 0.50, 0.60, 0.70, 0.80]:
            y1 = int(h * bottom_ratio)
            if y1 < h - 10:  # Ensure there's content below
                plate_crop = vehicle_crop[y1:, :]
                if plate_crop.size > 100:
                    return plate_crop, None
        
        # **Strategy 4: Center region (fallback)**
        y1 = max(0, int(h * 0.30))
        y2 = min(h, int(h * 0.90))
        plate_crop = vehicle_crop[y1:y2, :]
        if plate_crop.size > 100:
            return plate_crop, (0, y1, w, y2)
        
        # **Worst case: entire vehicle crop**
        return vehicle_crop, None

    def _ocr(self, plate_crop: np.ndarray) -> str:
        """Perform OCR on license plate image with aggressive text extraction.
        
        Uses multiple preprocessing variants and intelligent text merging.
        """
        if self.reader is None:
            return "UNREADABLE"

        if plate_crop.size == 0:
            return "UNREADABLE"

        # Try multiple times with different preprocessing variants
        candidates: dict[str, float] = {}  # {text: best_confidence}
        
        preprocessing_variants = self._preprocess_advanced(plate_crop)
        
        # Try each variant
        for variant_idx, variant in enumerate(preprocessing_variants):
            try:
                # Try different allowlist configurations
                for allowlist in ["ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", None]:
                    try:
                        texts = self.reader.readtext(
                            variant,
                            detail=1,  # Include confidence scores
                            allowlist=allowlist,
                            paragraph=False,
                        )
                    except Exception:
                        continue
                    
                    if not texts:
                        continue
                    
                    # Extract text with confidence
                    for (bbox, raw_text, confidence) in texts:
                        if not raw_text or not raw_text.strip():
                            continue
                        
                        cleaned = self._sanitize(raw_text)
                        if cleaned:
                            # Keep best confidence for each unique text
                            if cleaned not in candidates or confidence > candidates[cleaned]:
                                candidates[cleaned] = confidence
                    
                    # Also try combining all text from this variant
                    combined = "".join([t[1] for t in texts])
                    cleaned_combined = self._sanitize(combined)
                    if cleaned_combined and len(cleaned_combined) > len(""):
                        avg_conf = sum([t[2] for t in texts]) / len(texts) if texts else 0
                        if cleaned_combined not in candidates or avg_conf > candidates[cleaned_combined]:
                            candidates[cleaned_combined] = avg_conf
                            
            except Exception as e:
                continue

        if not candidates:
            return "UNREADABLE"

        # Strategy 1: Prefer valid Indian plate format (highest confidence)
        valid_plates = {text: conf for text, conf in candidates.items() 
                       if self._is_valid_plate(text)}
        if valid_plates:
            best = max(valid_plates.items(), key=lambda x: x[1])
            return best[0]

        # Strategy 2: Prefer candidates with 8+ characters (likely contains full plate)
        long_candidates = {text: conf for text, conf in candidates.items() 
                          if len(text) >= 8}
        if long_candidates:
            best = max(long_candidates.items(), key=lambda x: (x[1], len(x[0])))
            return best[0]

        # Strategy 3: Prefer candidates with good confidence
        high_conf = {text: conf for text, conf in candidates.items() 
                    if conf > 0.3}
        if high_conf:
            best = max(high_conf.items(), key=lambda x: x[1])
            return best[0]

        # Strategy 4: Return longest candidate overall
        best = max(candidates.items(), key=lambda x: (len(x[0]), x[1]))
        return best[0]

    def read_plate(self, frame: np.ndarray, vehicle_bbox: BBox) -> tuple[str, Optional[BBox]]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = clip_bbox(vehicle_bbox, w, h)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return "UNREADABLE", None

        plate_crop, local_plate_bbox = self._best_plate_crop(crop)
        plate_text = self._ocr(plate_crop)

        if local_plate_bbox is None:
            return plate_text, None

        px1, py1, px2, py2 = local_plate_bbox
        abs_bbox = (x1 + px1, y1 + py1, x1 + px2, y1 + py2)
        return plate_text, abs_bbox