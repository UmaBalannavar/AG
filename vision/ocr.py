from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
try:
    import cv2
except Exception:
    cv2 = None
try:
    import easyocr
except Exception:
    easyocr = None
try:
    import pytesseract
    # Set Tesseract path for Windows
    import os
    if os.name == 'nt':  # Windows
        tesseract_path = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
        if os.path.exists(tesseract_path):
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        else:
            # Try common installation paths
            possible_paths = [
                r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
                r'C:\Users\{}\AppData\Local\Tesseract-OCR\tesseract.exe'.format(os.getenv('USERNAME', '')),
                r'tesseract'  # System PATH
            ]
            for path in possible_paths:
                if os.path.exists(path) or path == 'tesseract':
                    pytesseract.pytesseract.tesseract_cmd = path
                    break
except Exception:
    pytesseract = None


@dataclass
class OcrResult:
    text: str
    confidence: float


class HybridOcrReader:
    def __init__(self, languages: list[str]) -> None:
        self.enabled = easyocr is not None or pytesseract is not None
        self.easy_reader = easyocr.Reader(languages, gpu=False) if easyocr else None
        self.tesseract_lang = '+'.join(['eng'] + [lang for lang in languages if lang != 'en']) if pytesseract else None
        
    def _preprocess_image(self, frame: np.ndarray) -> List[np.ndarray]:
        """Generate multiple preprocessed variants for better OCR accuracy"""
        variants = [frame]
        if cv2 is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Contrast enhancement
            clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
            # Adaptive threshold for better text detection
            thr = cv2.adaptiveThreshold(
                clahe,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                31,
                12,
            )
            # Denoising
            denoised = cv2.fastNlMeansDenoising(gray, h=10)
            # Edge enhancement
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            sharpened = cv2.filter2D(gray, -1, kernel)
            
            variants.extend([gray, clahe, thr, denoised, sharpened])
        return variants
        
    def _read_with_tesseract(self, img: np.ndarray) -> List[OcrResult]:
        """Read text using Tesseract OCR"""
        if not pytesseract or not self.tesseract_lang:
            return []
        
        try:
            # Configure Tesseract for better accuracy
            custom_config = r'--oem 3 --psm 6'
            text = pytesseract.image_to_string(img, lang=self.tesseract_lang, config=custom_config)
            
            # Get confidence data
            try:
                data = pytesseract.image_to_data(img, lang=self.tesseract_lang, config=custom_config, output_type=pytesseract.Output.DICT)
                results = []
                for i in range(len(data['text'])):
                    cleaned = data['text'][i].strip()
                    if cleaned and int(data['conf'][i]) > 30:  # Lower confidence threshold
                        results.append(OcrResult(text=cleaned, confidence=float(data['conf'][i]) / 100.0))
                return results
            except:
                # Fallback to simple text extraction
                cleaned_text = text.strip()
                if cleaned_text:
                    return [OcrResult(text=cleaned_text, confidence=0.7)]
                return []
        except Exception as e:
            # Log error for debugging
            print(f"Tesseract error: {e}")
            return []
            
    def _read_with_easyocr(self, img: np.ndarray) -> List[OcrResult]:
        """Read text using EasyOCR"""
        if not self.easy_reader:
            return []
            
        try:
            results = self.reader.readtext(
                img,
                detail=1,
                paragraph=False,
                width_ths=0.7,
                decoder="greedy",
                mag_ratio=1.3,
            )
            ocr_results = []
            for _bbox, text, conf in results:
                cleaned = text.strip()
                if cleaned:
                    ocr_results.append(OcrResult(text=cleaned, confidence=float(conf)))
            return ocr_results
        except Exception:
            return []
    
    def read(self, frame: np.ndarray) -> List[OcrResult]:
        if not self.enabled:
            return []
            
        variants = self._preprocess_image(frame)
        best_by_text: dict[str, float] = {}
        
        # Try both OCR engines on all image variants
        for img in variants:
            # Try EasyOCR first (usually better for complex layouts)
            easy_results = self._read_with_easyocr(img)
            for result in easy_results:
                if result.text not in best_by_text or result.confidence > best_by_text[result.text]:
                    best_by_text[result.text] = result.confidence
            
            # Try Tesseract (good for printed text)
            tess_results = self._read_with_tesseract(img)
            for result in tess_results:
                if result.text not in best_by_text or result.confidence > best_by_text[result.text]:
                    best_by_text[result.text] = result.confidence
        
        # Filter and sort results
        lines: List[OcrResult] = [OcrResult(text=t, confidence=c) for t, c in best_by_text.items() if c >= 0.3]
        lines.sort(key=lambda x: x.confidence, reverse=True)
        
        # Limit to top 10 results to avoid verbosity
        return lines[:10]


# Keep the original EasyOcrReader for backward compatibility
class EasyOcrReader:
    def __init__(self, languages: list[str]) -> None:
        self.enabled = easyocr is not None
        self.reader = easyocr.Reader(languages, gpu=False) if self.enabled else None

    def read(self, frame: np.ndarray) -> List[OcrResult]:
        if not self.enabled:
            return []
        variants = [frame]
        if cv2 is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
            thr = cv2.adaptiveThreshold(
                clahe,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                31,
                12,
            )
            variants.extend([gray, clahe, thr])

        best_by_text: dict[str, float] = {}
        for img in variants:
            try:
                results = self.reader.readtext(
                    img,
                    detail=1,
                    paragraph=False,
                    width_ths=0.7,
                    decoder="greedy",
                    mag_ratio=1.3,
                )
            except Exception:
                continue
            for _bbox, text, conf in results:
                cleaned = text.strip()
                if not cleaned:
                    continue
                c = float(conf)
                if cleaned not in best_by_text or c > best_by_text[cleaned]:
                    best_by_text[cleaned] = c

        lines: List[OcrResult] = [OcrResult(text=t, confidence=c) for t, c in best_by_text.items() if c >= 0.25]
        lines.sort(key=lambda x: x.confidence, reverse=True)
        return lines
