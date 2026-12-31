import os
import qrcode
from fpdf import FPDF
from datetime import datetime


def generate_verification_qr(challan_id, plate, violation, speed, fine):
    """Creates a scannable QR code containing tamper-evident challan details."""
    os.makedirs("challans/qr", exist_ok=True)
    qr_payload = (
        f"MARGRAKSHAK E-CHALLAN VERIFIED\n"
        f"Notice ID: {challan_id}\n"
        f"Vehicle No: {plate}\n"
        f"Violation: {violation}\n"
        f"Speed: {speed:.1f} km/h\n"
        f"Penalty: INR {fine}"
    )
    qr_file = f"challans/qr/{challan_id}.png"
    qr_img = qrcode.make(qr_payload)
    qr_img.save(qr_file)
    return qr_file


def create_echallan_pdf(
    challan_id,
    owner_info,
    violation_type,
    speed,
    speed_limit,
    fine_amount,
    offense_count,
    vehicle_img_path,
    plate_img_path,
    corridor_name="NH-19 Smart Corridor (Patna-Chhapra)",
):
    """Generates an official PDF e-challan with owner info, dual snapshots, and QR code."""
    os.makedirs("challans", exist_ok=True)
    pdf_path = f"challans/{challan_id}.pdf"
    qr_path = generate_verification_qr(
        challan_id, owner_info["plate_number"], violation_type, speed, fine_amount
    )

    pdf = FPDF()
    pdf.add_page()

    # Header Banner
    pdf.set_fill_color(18, 42, 82)
    pdf.rect(0, 0, 210, 32, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Arial", "B", 15)
    pdf.cell(0, 12, "MARGRAKSHAK TRAFFIC ENFORCEMENT & BIHAR DTO AUTHORITY", ln=True, align="C")
    pdf.set_font("Arial", "", 10)
    pdf.cell(0, 6, "Automated AI Violation Detection & Electronic Challan Receipt", ln=True, align="C")

    pdf.ln(14)
    pdf.set_text_color(0, 0, 0)

    # Notice Metadata and Top-Right QR Code
    pdf.set_font("Arial", "B", 11)
    pdf.cell(130, 8, f"Challan Notice No: {challan_id}", ln=True)
    pdf.set_font("Arial", "", 10)
    pdf.cell(130, 7, f"Timestamp: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}", ln=True)
    pdf.cell(130, 7, f"Enforcement Zone: {corridor_name}", ln=True)

    if os.path.exists(qr_path):
        pdf.image(qr_path, x=162, y=38, w=32)

    pdf.ln(6)

    # Repeat Offender Alert Banner
    if offense_count > 1:
        pdf.set_fill_color(215, 45, 55)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Arial", "B", 10)
        pdf.cell(0, 8, f"  ALERT: REPEAT OFFENDER (Prior Recorded Violations: {offense_count})", ln=True, fill=True)
        pdf.set_text_color(0, 0, 0)
        pdf.ln(4)

    # Section 1: Owner and Vehicle Details
    pdf.set_fill_color(235, 240, 248)
    pdf.set_font("Arial", "B", 11)
    pdf.cell(0, 8, "  1. REGISTERED VEHICLE & OWNER INFORMATION", ln=True, fill=True)
    pdf.set_font("Arial", "", 10)

    owner_rows = [
        ("Registration Number", owner_info["plate_number"]),
        ("Registered Owner", owner_info["owner_name"]),
        ("Registered Mobile", owner_info["phone"]),
        ("Vehicle Class / Model", owner_info["vehicle_model"]),
        ("Registering DTO", owner_info["rto_office"]),
    ]
    for key, val in owner_rows:
        pdf.cell(65, 7, f"  {key}:", border=1)
        pdf.cell(125, 7, f"  {val}", border=1, ln=True)

    pdf.ln(5)

    # Section 2: Violation and Fine Details
    pdf.set_font("Arial", "B", 11)
    pdf.cell(0, 8, "  2. VIOLATION & PENALTY BREAKDOWN", ln=True, fill=True)
    pdf.set_font("Arial", "", 10)

    offense_rows = [
        ("Offense Detected", violation_type),
        ("Measured Speed / Limit", f"{speed:.1f} km/h  (Zone Limit: {speed_limit} km/h)"),
        ("Penalty Amount", f"INR {fine_amount}/-"),
        ("Compliance Status", "UNPAID (Due within 15 days)"),
    ]
    for key, val in offense_rows:
        pdf.cell(65, 7, f"  {key}:", border=1)
        pdf.set_font("Arial", "B" if "Penalty" in key or "Offense" in key else "", 10)
        pdf.cell(125, 7, f"  {val}", border=1, ln=True)

    pdf.ln(6)

    # Section 3: Dual Photographic Evidence
    pdf.set_font("Arial", "B", 11)
    pdf.cell(0, 8, "  3. DUAL PHOTOGRAPHIC EVIDENCE (VIOLATION SCENE + PLATE)", ln=True, fill=True)
    pdf.ln(3)

    img_y = pdf.get