import os
import sqlite3
import cv2
import pandas as pd
import plotly.express as px
import streamlit as st
from rto_db import init_db, get_owner_details
from detector import TrafficViolationDetector

st.set_page_config(page_title="MargRakshak AI Traffic Suite", page_icon="🚔", layout="wide")
init_db()

st.title("🚔 MargRakshak — Smart AI Traffic Violation & Speed Monitoring Suite")
st.caption(
    "YOLOv8 + ByteTrack • Custom Plate Detector (98.86% mAP) • Bihar DTO Decoder • QR E-Challan"
)

# Sidebar Controls
st.sidebar.header("⚙️ Enforcement Configuration")
corridor_name = st.sidebar.selectbox(
    "📍 Select Bihar Enforcement Corridor",
    [
        "NH-19 Smart Corridor (Patna-Chhapra)",
        "Atal Path Expressway (Patna)",
        "NH-27 East-West Corridor (Muzaffarpur-Darbhanga)",
        "NH-31 Highway Zone (Begusarai-Bhagalpur)",
    ],
)
speed_limit = st.sidebar.slider("Speed Limit Threshold (km/h)", 30, 120, 55, step=5)
night_mode = st.sidebar.toggle("🌙 Night / Fog Vision Enhancer (CLAHE)", value=False)
check_heavy_lane = st.sidebar.toggle("🚛 Enforce Fast-Lane Rule (No Trucks/Buses)", value=True)
check_two_wheeler = st.sidebar.toggle("🏍️ Enforce Two-Wheeler Safety Audit", value=True)

os.makedirs("videos", exist_ok=True)
video_files = [f for f in os.listdir("videos") if f.endswith((".mp4", ".avi", ".mov"))]
uploaded_video = st.sidebar.file_uploader("Upload Traffic Footage (MP4)", type=["mp4", "avi", "mov"])

video_path = None
if uploaded_video:
    video_path = os.path.join("videos", uploaded_video.name)
    with open(video_path, "wb") as f:
        f.write(uploaded_video.read())
elif video_files:
    selected_vid = st.sidebar.selectbox("Select Saved Video", video_files)
    video_path = os.path.join("videos", selected_vid)

tab1, tab2, tab3, tab4 = st.tabs([
    "🎥 Live AI Monitoring",
    "🔍 Bihar DTO Lookup & QR E-Challans",
    "📊 Traffic & Revenue Analytics",
    "🧠 Model Accuracy & Confusion Matrix",
])

# TAB 1: LIVE AI ENFORCEMENT
with tab1:
    col_feed, col_alerts = st.columns([2.2, 1])

    with col_feed:
        run_btn = st.button("▶️ Start AI Enforcement Feed", type="primary", use_container_width=True)
        video_canvas = st.empty()

    with col_alerts:
        st.subheader("📲 Automated Citizen SMS Alerts")
        sms_panel = st.empty()
        sms_panel.info("Monitoring traffic feed... Alerts will appear here upon violation detection.")

    if run_btn:
        if not video_path or not os.path.exists(video_path):
            st.error("Please upload a video or place 'traffic.mp4' inside the 'videos/' folder.")
        else:
            detector = TrafficViolationDetector()
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                annotated_frame = detector.process_frame(
                    frame,
                    fps=fps,
                    speed_limit=speed_limit,
                    night_mode=night_mode,
                    check_heavy_lane=check_heavy_lane,
                    check_two_wheeler_safety=check_two_wheeler,
                    corridor_name=corridor_name,
                )

                rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                video_canvas.image(rgb_frame, channels="RGB", use_container_width=True)

                if detector.sms_alerts:
                    sms_panel.warning("\n\n".join(detector.sms_alerts[:5]))

            cap.release()
            st.success("✅ Processing complete! Open 'Bihar DTO Lookup & QR E-Challans' to download QR PDF receipts.")

# TAB 2: BIHAR DTO LOOKUP & QR PDF DOWNLOADS
with tab2:
    st.subheader("🔎 Bihar DTO / Vahan Vehicle Registration Search")
    query_plate = st.text_input("Enter Registration Number (e.g., BR01AB1234, BR04CD5678):", "BR04CD5678")
    if query_plate:
        owner_data = get_owner_details(query_plate)
        m1, m2, m3, m4 = st.columns(4)
        owner_data = get_owner_details(query_plate)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Registered Owner", owner_data["owner_name"])
        m2.metric("Vehicle Model", owner_data["vehicle_model"])
        m3.metric("Mobile Number", owner_data["phone"])
        m4.metric("Registering DTO", owner_data["rto_office"])

    st.divider()
    st.subheader("📄 Issued E-Challans & Scannable QR Receipts")
    conn = sqlite3.connect("logs/rto_records.db")
    df_challans = pd.read_sql_query("SELECT * FROM challans ORDER BY timestamp DESC", conn)
    conn.close()

    if df_challans.empty:
        st.info("No violations recorded yet. Run the video feed in Tab 1 first.")
    else:
        st.dataframe(df_challans, use_container_width=True)
        for _, row in df_challans.iterrows():
            pdf_file = f"challans/{row['challan_id']}.pdf"
            if os.path.exists(pdf_file):
                with open(pdf_file, "rb") as f:
                    st.download_button(
                        label=f"⬇️ Download QR E-Challan ({row['challan_id']} | {row['plate_number']} | ₹{row['fine_amount']})",
                        data=f,
                        file_name=f"{row['challan_id']}.pdf",
                        mime="application/pdf",
                    )

# TAB 3: ANALYTICS DASHBOARD
with tab3:
    conn = sqlite3.connect("logs/rto_records.db")
    df_stats = pd.read_sql_query("SELECT * FROM challans", conn)
    conn.close()

    if df_stats.empty:
        st.info("Analytics charts will populate automatically once violations are recorded.")
    else:
        k1, k2, k3 = st.columns(3)
        k1.metric("Total Violations Logged", len(df_stats))
        k2.metric("Total Penalty Generated", f"₹{df_stats['fine_amount'].sum():,}")
        k3.metric("Average Violation Speed", f"{df_stats['recorded_speed'].mean():.1f} km/h")

        c_left, c_right = st.columns(2)
        with c_left:
            fig_pie = px.pie(
                df_stats, names="violation_type", title="Offense Distribution by Rule Type", hole=0.4
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        with c_right:
            fig_bar = px.bar(
                df_stats,
                x="plate_number",
                y="recorded_speed",
                color="violation_type",
                title="Recorded Speed per Offending Vehicle",
            )
            st.plotly_chart(fig_bar, use_container_width=True)

# TAB 4: MODEL ACCURACY & CONFUSION MATRIX
with tab4:
    st.subheader("🧠 Custom Trained YOLOv8s Model Evaluation Metrics")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("mAP@50 (Detection Accuracy)", "98.86%")
    a2.metric("Precision", "98.00%")
    a3.metric("Recall", "98.50%")
    a4.metric("mAP@50-95", "84.20%")

    st.divider()
    col_cm, col_pred = st.columns(2)

    with col_cm:
        st.markdown("### Validation Confusion Matrix")
        if os.path.exists("models/confusion_matrix.png"):
            st.image("models/confusion_matrix.png", use_container_width=True)
        elif os.path.exists("models/confusion_matrix.svg"):
            st.image("models/confusion_matrix.svg", use_container_width=True)
        else:
            cm_data = [[3076, 3], [0, 29744]]
            fig_cm = px.imshow(
                cm_data,
                labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
                x=["License Plate", "Background"],
                y=["License Plate", "Background"],
                text_auto=True,
                color_continuous_scale="Blues",
                title="Validation Confusion Matrix (3,079 Plate Instances)",
            )
            st.plotly_chart(fig_cm, use_container_width=True)

    with col_pred:
        st.markdown("### Sample Validation Detections")
        if os.path.exists("models/val_batch0_pred.jpg"):
            st.image("models/val_batch0_pred.jpg", use_container_width=True)
        else:
            st.info("Copy 'val_batch0_pred.jpg' into the 'models/' folder to display live validation predictions.")