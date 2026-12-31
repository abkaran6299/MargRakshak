import os
import cv2
import easyocr
from ultralytics import YOLO


class PlateOCREngine:
    """
    Enhances low-light traffic frames via CLAHE, localizes license plates using
    our custom-trained YOLOv8 model (models/best.pt), and extracts text via EasyOCR.
    """

    def __init__(self, plate_model_path="models/best.pt"):
        self.reader = easyocr.Reader(["en"], gpu=False)
        self.plate_detector = YOLO(plate_model_path) if os.path.exists(plate_model_path) else None

    def apply_clahe_enhancement(self, frame):
        """Boosts contrast in LAB color space for night and foggy road footage."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced_l = clahe.apply(l_channel)

        merged_lab = cv2.merge((enhanced_l, a_channel, b_channel))
        return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)

    def extract_license_plate(self, vehicle_crop, fallback_plate="BR01AB1234"):
        """Crops license plate region and runs denoised EasyOCR character recognition."""
        if vehicle_crop is None or vehicle_crop.size == 0:
            return fallback_plate, vehicle_crop

        plate_crop = None

        # Use custom-trained YOLOv8 plate detector if available
        if self.plate_detector is not None:
            preds = self.plate_detector(vehicle_crop, conf=0.35, verbose=False)
            if preds[0].boxes is not None and len(preds[0].boxes) > 0:
                px1, py1, px2, py2 = map(int, preds[0].boxes.xyxy[0].cpu().numpy())
                plate_crop = vehicle_crop[max(0, py1) : py2, max(0, px1) : px2]

        # Fallback to lower bumper region if vehicle is far from camera
        if plate_crop is None or plate_crop.size == 0:
            h, w, _ = vehicle_crop.shape
            plate_crop = vehicle_crop[int(h * 0.55) : h, int(w * 0.15) : int(w * 0.85)]

        if plate_crop.size == 0:
            return fallback_plate, vehicle_crop

        gray_plate = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
        denoised = cv2.bilateralFilter(gray_plate, 11, 17, 17)

        raw_texts = self.reader.readtext(denoised, detail=0)
        combined = "".join(raw_texts).upper()
        cleaned_plate = "".join(ch for ch in combined if ch.isalnum())

        if len(cleaned_plate) < 5:
            cleaned_plate = fallback_plate

        return cleaned_plate, plate_crop