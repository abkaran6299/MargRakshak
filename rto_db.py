import os
import sqlite3
import difflib
from datetime import datetime

DB_PATH = "logs/rto_records.db"

# Bihar District Transport Office (DTO) registration prefix mapping
BIHAR_DTO_CODES = {
    "BR01": "Patna DTO (BR-01)",
    "BR02": "Gaya DTO (BR-02)",
    "BR03": "Bhojpur / Arrah DTO (BR-03)",
    "BR04": "Saran / Chhapra DTO (BR-04)",
    "BR05": "East Champaran / Motihari DTO (BR-05)",
    "BR06": "Muzaffarpur DTO (BR-06)",
    "BR07": "Darbhanga DTO (BR-07)",
    "BR09": "Begusarai DTO (BR-09)",
    "BR10": "Bhagalpur DTO (BR-10)",
    "BR11": "Purnia DTO (BR-11)",
    "BR21": "Nalanda / Biharsharif DTO (BR-21)",
    "BR29": "Siwan DTO (BR-29)",
    "BR31": "Vaishali / Hajipur DTO (BR-31)",
    "BR33": "Samastipur DTO (BR-33)",
}


def decode_bihar_rto(plate):
    """Identifies the registering Bihar district from the plate prefix."""
    prefix = plate[:4].upper()
    if prefix in BIHAR_DTO_CODES:
        return BIHAR_DTO_CODES[prefix]
    if plate.startswith("BR"):
        return f"Bihar State DTO ({prefix})"
    return "Out-of-State RTO"


def init_db():
    """Creates SQLite tables for registered vehicles and violation challans."""
    os.makedirs("logs", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS vehicles (
            plate_number TEXT PRIMARY KEY,
            owner_name TEXT NOT NULL,
            phone TEXT NOT NULL,
            vehicle_model TEXT NOT NULL,
            rto_office TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS challans (
            challan_id TEXT PRIMARY KEY,
            plate_number TEXT NOT NULL,
            violation_type TEXT NOT NULL,
            recorded_speed REAL,
            fine_amount INTEGER NOT NULL,
            timestamp TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()
    seed_sample_vehicles()


def seed_sample_vehicles():
    """Populates initial Bihar RTO vehicle records for demonstration."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM vehicles")
    if cursor.fetchone()[0] == 0:
        records = [
            ("BR01AB1234", "Rahul Kumar", "+91-9835012345", "Maruti Swift Dzire", "Patna DTO (BR-01)"),
            ("BR04CD5678", "Amitabh Singh", "+91-9431098765", "Hyundai Creta", "Saran / Chhapra DTO (BR-04)"),
            ("BR06EF9012", "Priya Sharma", "+91-9934567890", "Honda City", "Muzaffarpur DTO (BR-06)"),
            ("BR31GH3456", "Vikash Verma", "+91-9123456789", "Tata Nexon EV", "Vaishali / Hajipur DTO (BR-31)"),
            ("BR07JK7890", "Suresh Jha", "+91-9811223344", "Mahindra Scorpio-N", "Darbhanga DTO (BR-07)"),
            ("BR10LM4321", "Ankit Tiwari", "+91-9415001122", "Toyota Innova Crysta", "Bhagalpur DTO (BR-10)"),
        ]
        cursor.executemany("INSERT INTO vehicles VALUES (?, ?, ?, ?, ?)", records)
        conn.commit()

    conn.close()


def get_owner_details(detected_plate):
    """Performs exact and fuzzy string matching to retrieve vehicle owner records."""
    cleaned = "".join(ch for ch in str(detected_plate).upper() if ch.isalnum())
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM vehicles")
    rows = cursor.fetchall()
    conn.close()

    plate_lookup = {row[0]: row for row in rows}

    if cleaned in plate_lookup:
        r = plate_lookup[cleaned]
        return {
            "plate_number": r[0],
            "owner_name": r[1],
            "phone": r[2],
            "vehicle_model": r[3],
            "rto_office": r[4],
        }

    # Fuzzy string matching resolves minor OCR character confusions
    matches = difflib.get_close_matches(cleaned, plate_lookup.keys(), n=1, cutoff=0.72)
    if matches:
        r = plate_lookup[matches[0]]
        return {
            "plate_number": r[0],
            "owner_name": r[1],
            "phone": r[2],
            "vehicle_model": r[3],
            "rto_office": r[4],
        }

    return {
        "plate_number": cleaned or "UNKNOWN",
        "owner_name": "Unregistered / External Owner",
        "phone": "Not Linked",
        "vehicle_model": "Motor Vehicle",
        "rto_office": decode_bihar_rto(cleaned),
    }


def log_challan(challan_id, plate_number, violation_type, speed, fine_amount):
    """Logs issued challan into SQLite and returns total prior offenses for the vehicle."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute(
        "INSERT OR IGNORE INTO challans VALUES (?, ?, ?, ?, ?, ?)",
        (challan_id, plate_number, violation_type, round(speed, 1), fine_amount, now_str),
    )

    cursor.execute("SELECT COUNT(*) FROM challans WHERE plate_number = ?", (plate_number,))
    offense_count = cursor.fetchone()[0]

    conn.commit()
    conn.close()
    return offense_count