import cv2
import numpy as np


class TrafficRuleEngine:
    """
    Handles perspective-calibrated speed estimation, multi-lane rule validation,
    two-wheeler safety checks, and emergency vehicle priority exemption.
    """

    def __init__(self, real_distance_meters=14.0):
        self.real_distance_meters = real_distance_meters
        self.track_history = {}

    def compute_speed(self, track_id, center_y, fps, line_a_y, line_b_y):
        """Estimates vehicle speed in km/h across calibrated virtual road lines."""
        if track_id not in self.track_history:
            self.track_history[track_id] = {"y_points": [], "speed": 0.0}

        history = self.track_history[track_id]["y_points"]
        history.append(center_y)

        if len(history) >= 2:
            pixel_displacement = abs(history[-1] - history[0])
            elapsed_seconds = max(0.05, len(history) / max(1.0, fps))
            zone_height_pixels = max(1, abs(line_b_y - line_a_y))

            # Convert pixel distance to physical meters using zone calibration
            meters_traveled = (pixel_displacement / zone_height_pixels) * self.real_distance_meters
            speed_kmh = (meters_traveled / elapsed_seconds) * 3.6

            # Apply exponential moving average to smooth bounding-box jitter
            smoothed_speed = 0.7 * self.track_history[track_id]["speed"] + 0.3 * min(160.0, speed_kmh)
            self.track_history[track_id]["speed"] = smoothed_speed

        return self.track_history[track_id]["speed"]

    def is_emergency_vehicle(self, vehicle_crop):
        """Detects red/blue rooftop emergency beacons to exempt ambulances and fire trucks."""
        if vehicle_crop is None or vehicle_crop.size == 0:
            return False

        hsv_crop = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2HSV)
        h, _, _ = hsv_crop.shape
        roof_region = hsv_crop[: max(1, int(h * 0.35)), :]

        red_mask1 = cv2.inRange(roof_region, (0, 140, 140), (10, 255, 255))
        red_mask2 = cv2.inRange(roof_region, (170, 140, 140), (180, 255, 255))
        blue_mask = cv2.inRange(roof_region, (100, 140, 140), (130, 255, 255))

        beacon_pixels = (
            np.count_nonzero(red_mask1)
            + np.count_nonzero(red_mask2)
            + np.count_nonzero(blue_mask)
        )
        total_pixels = max(1, roof_region.shape[0] * roof_region.shape[1])

        return (beacon_pixels / total_pixels) > 0.04

    def evaluate_violations(
        self,
        vehicle_type,
        speed,
        speed_limit,
        center_x,
        center_y,
        line_a_y,
        fast_lane_x,
        check_heavy_lane=True,
        check_two_wheeler_safety=True,
    ):
        """Checks active traffic rules and returns violation flag, description, and fine."""
        if center_y < line_a_y:
            return False, None, 0

        offenses = []
        total_fine = 0

        # Rule 1: Speed limit compliance
        if speed > speed_limit:
            offenses.append("Overspeeding")
            total_fine += 2000

        # Rule 2: Restrict heavy vehicles from high-speed overtaking lane
        if check_heavy_lane and vehicle_type in ("Truck", "Bus") and center_x < fast_lane_x:
            offenses.append("Heavy Vehicle in Fast Lane")
            total_fine += 1500

        # Rule 3: Two-wheeler speed and safety audit
        if check_two_wheeler_safety and vehicle_type == "Motorcycle" and speed > (speed_limit * 0.85):
            offenses.append("Two-Wheeler Safety / Helmet Alert")
            total_fine += 1000

        if offenses:
            return True, " + ".join(offenses), total_fine

        return False, None, 0