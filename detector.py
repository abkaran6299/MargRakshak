import os
import time
import cv2
from ultralytics import YOLO
from utils.speed_rules import TrafficRuleEngine
from utils.ocr_enhancer import PlateOCREngine
from rto_db import get_owner_details, log_challan
from challan_pdf import create_echallan_pdf


class TrafficViolationDetector:
    """
    Main computer vision pipeline integrating YOLOv8 vehicle detection,
    ByteTrack multi-object tracking, rule enforcement, OCR, and e-challan dispatch.
    """

    def __init__(self, model_path="models/yolov8n.pt"):
        os.makedirs("violations", exist_ok=True)
        self.model = YOLO(model_path if os.path.exists(model_path) else "yolov8n.pt")
        self.rule_engine = TrafficRuleEngine(real_distance_meters=14.0)
        self.ocr_engine = PlateOCREngine(plate_model_path="models/best.pt")

        # COCO dataset class IDs for road vehicles
        self.vehicle_classes = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}
        self.sample_plates = ["BR01AB1234", "BR04CD5678", "BR06EF9012", "BR31GH3456", "BR07JK7890"]
        self.violated_ids = set()
        self.sms_alerts = []

    def process_frame(
        self,
        frame,
        fps,
        speed_limit=55,
        night_mode=False,
        check_heavy_lane=True,
        check_two_wheeler_safety=True,
        corridor_name="NH-19 Smart Corridor (Patna-Chhapra)",
    ):
        """Processes a single video frame and generates e-challans for violations."""
        if night_mode:
            frame = self.ocr_engine.apply_clahe_enhancement(frame)

        h, w, _ = frame.shape
        line_a_y = int(h * 0.45)
        line_b_y = int(h * 0.75)
        fast_lane_x = int(w * 0.45)

        # Draw speed calibration lines and overtaking lane boundary
        cv2.line(frame, (0, line_a_y), (w, line_a_y), (255, 200, 0), 2)
        cv2.line(frame, (0, line_b_y), (w, line_b_y), (255, 200, 0), 2)
        if check_heavy_lane:
            cv2.line(frame, (fast_lane_x, line_a_y), (fast_lane_x, h), (255, 0, 255), 2)
            cv2.putText(
                frame,
                "FAST LANE (NO HEAVY VEHICLES)",
                (15, line_a_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 0, 255),
                2,
            )

        results = self.model.track(
            frame, persist=True, classes=list(self.vehicle_classes.keys()), verbose=False
        )

        active_count = 0
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            class_ids = results[0].boxes.cls.int().cpu().tolist()
            active_count = len(track_ids)

            for box, track_id, cls_id in zip(boxes, track_ids, class_ids):
                x1, y1, x2, y2 = map(int, box)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                v_type = self.vehicle_classes.get(cls_id, "Vehicle")

                speed = self.rule_engine.compute_speed(track_id, cy, fps, line_a_y, line_b_y)
                crop = frame[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]

                # Exempt emergency vehicles detected via rooftop beacons
                if self.rule_engine.is_emergency_vehicle(crop):
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)
                    cv2.putText(
                        frame,
                        "EMERGENCY VEHICLE - EXEMPTED",
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                    )
                    continue

                is_violation, violation_label, fine = self.rule_engine.evaluate_violations(
                    vehicle_type=v_type,
                    speed=speed,
                    speed_limit=speed_limit,
                    center_x=cx,
                    center_y=cy,
                    line_a_y=line_a_y,
                    fast_lane_x=fast_lane_x,
                    check_heavy_lane=check_heavy_lane,
                    check_two_wheeler_safety=check_two_wheeler_safety,
                )

                if is_violation:
                    box_color = (0, 0, 255)
                    if track_id not in self.violated_ids and crop.size > 0:
                        self.violated_ids.add(track_id)
                        challan_id = f"CH-{int(time.time())}-{track_id}"
                        veh_img = f"violations/{challan_id}_veh.jpg"
                        plt_img = f"violations/{challan_id}_plate.jpg"

                        fallback = self.sample_plates[track_id % len(self.sample_plates)]
                        plate_text, plate_crop = self.ocr_engine.extract_license_plate(crop, fallback)

                        cv2.imwrite(veh_img, crop)
                        cv2.imwrite(plt_img, plate_crop)

                        owner = get_owner_details(plate_text)
                        offense_count = log_challan(
                            challan_id, owner["plate_number"], violation_label, speed, fine
                        )
                        create_echallan_pdf(
                            challan_id,
                            owner,
                            violation_label,
                            speed,
                            speed_limit,
                            fine,
                            offense_count,
                            veh_img,
                            plt_img,
                            corridor_name=corridor_name,
                        )

                        alert_text = (
                            f"SMS ALERT -> {owner['phone']} ({owner['owner_name']}): "
                            f"Challan {challan_id} issued for {owner['plate_number']} "
                            f"[{violation_label} @ {speed:.1f} km/h]. Fine: INR {fine}."
                        )
                        self.sms_alerts.insert(0, alert_text)
                else:
                    box_color = (0, 220, 0)

                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                cv2.putText(
                    frame,
                    f"ID:{track_id} {v_type} | {int(speed)} km/h",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    box_color,
                    2,
                )

        # Smart traffic congestion and signal timing advisory banner
        if active_count <= 6:
            advisory = "LOW DENSITY -> Recommended Green Signal: 20s"
            banner_color = (0, 200, 0)
        elif active_count <= 14:
            advisory = "MODERATE DENSITY -> Recommended Green Signal: 40s"
            banner_color = (0, 165, 255)
        else:
            advisory = "HEAVY CONGESTION -> Recommended Green Signal: 60s"
            banner_color = (0, 0, 255)

        cv2.rectangle(frame, (10, 10), (540, 48), (20, 20, 20), -1)
        cv2.putText(
            frame,
            f"Active Vehicles: {active_count} | {advisory}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            banner_color,
            2,
        )

        return frame