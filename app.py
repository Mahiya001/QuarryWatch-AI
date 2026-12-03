import os
import sys
import csv
import io
import json
import shutil
import subprocess
from datetime import datetime

import cv2
import numpy as np
import folium

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    Response,
    send_file
)

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import mm


# --------------------------------------------------
# 1. FLASK CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
CANDIDATE_DIR = os.path.join(STATIC_DIR, "candidates")

RESULT_FILE = os.path.join(STATIC_DIR, "detection_results.json")
HISTORY_FILE = os.path.join(STATIC_DIR, "verification_history.json")

BEFORE_IMAGE = os.path.join(STATIC_DIR, "quarry_before.jpg")
AFTER_IMAGE = os.path.join(STATIC_DIR, "quarry_after.jpg")

CHANGE_SCRIPT = os.path.join(BASE_DIR, "change_detection.py")

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(CANDIDATE_DIR, exist_ok=True)


# --------------------------------------------------
# 2. JSON HELPER FUNCTIONS
# --------------------------------------------------

def load_json(file_path, default):
    try:
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as file:
                return json.load(file)
    except (json.JSONDecodeError, OSError):
        pass

    return default


def save_json(file_path, data):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def load_detection_results():
    results = load_json(
        RESULT_FILE,
        {
            "candidate_count": 0,
            "visual_difference": 0,
            "verification_status": "Pending Verification",
            "candidates": []
        }
    )

    if isinstance(results, list):
        results = {"candidates": results}

    if not isinstance(results, dict):
        results = {"candidates": []}

    if not isinstance(results.get("candidates"), list):
        results["candidates"] = []

    return results


def load_verification_history():
    history = load_json(HISTORY_FILE, [])

    if not isinstance(history, list):
        return []

    return history


# --------------------------------------------------
# 3. IMAGE UPLOAD HELPER
# --------------------------------------------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def save_uploaded_image(uploaded_file, destination):
    """
    Decode the uploaded image and save it as a genuine JPEG.
    This supports JPG, JPEG and PNG uploads.
    """

    image_bytes = uploaded_file.read()

    if not image_bytes:
        raise ValueError("The uploaded image is empty.")

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)

    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("The uploaded file is not a valid image.")

    success, encoded_image = cv2.imencode(".jpg", image)

    if not success:
        raise ValueError("Could not convert the uploaded image.")

    with open(destination, "wb") as file:
        file.write(encoded_image.tobytes())

    return image.shape


# --------------------------------------------------
# 4. HOME / DASHBOARD ROUTE
# --------------------------------------------------

@app.route("/")
def home():

    results = load_detection_results()
    candidates = results.get("candidates", [])

    history = load_verification_history()

    total_candidates = len(candidates)

    verified_count = sum(
        1 for item in candidates
        if isinstance(item, dict)
        and item.get("status") == "Verified"
    )

    rejected_count = sum(
        1 for item in candidates
        if isinstance(item, dict)
        and item.get("status") == "Rejected"
    )

    pending_count = sum(
        1 for item in candidates
        if isinstance(item, dict)
        and item.get("status") == "Pending Verification"
    )

    # Illustrative monitoring location only
    monitoring_map = folium.Map(
        location=[13.435, 77.731],
        zoom_start=12
    )

    folium.Marker(
        [13.435, 77.731],
        popup="Illustrative monitoring location - Chikkaballapur",
        tooltip="Chikkaballapur"
    ).add_to(monitoring_map)

    map_html = monitoring_map._repr_html_()

    return render_template(
        "index.html",

        results=results,
        candidates=candidates,
        history=history,

        map_html=map_html,

        total_candidates=total_candidates,
        candidate_count=total_candidates,

        verified_count=verified_count,
        rejected_count=rejected_count,
        pending_count=pending_count,

        visual_difference=results.get(
            "visual_difference", 0
        )
    )


# --------------------------------------------------
# 5. UPLOAD TWO SATELLITE IMAGES AND RUN ANALYSIS
# --------------------------------------------------

@app.route("/upload_images", methods=["POST"])
def upload_images():

    if (
        "before_image" not in request.files
        or "after_image" not in request.files
    ):
        return jsonify({
            "success": False,
            "message": "Please select both satellite images."
        }), 400

    before_file = request.files["before_image"]
    after_file = request.files["after_image"]

    if not before_file.filename or not after_file.filename:
        return jsonify({
            "success": False,
            "message": "Both images are required."
        }), 400

    if (
        not allowed_file(before_file.filename)
        or not allowed_file(after_file.filename)
    ):
        return jsonify({
            "success": False,
            "message": "Only JPG, JPEG and PNG images are allowed."
        }), 400

    # Back up current input images before replacing them
    backup_before = BEFORE_IMAGE + ".backup"
    backup_after = AFTER_IMAGE + ".backup"

    had_before = os.path.exists(BEFORE_IMAGE)
    had_after = os.path.exists(AFTER_IMAGE)

    try:
        if had_before:
            shutil.copy2(BEFORE_IMAGE, backup_before)

        if had_after:
            shutil.copy2(AFTER_IMAGE, backup_after)

        before_shape = save_uploaded_image(
            before_file,
            BEFORE_IMAGE
        )

        after_shape = save_uploaded_image(
            after_file,
            AFTER_IMAGE
        )

        if not os.path.exists(CHANGE_SCRIPT):
            raise FileNotFoundError(
                "change_detection.py was not found."
            )

        process = subprocess.run(
            [sys.executable, CHANGE_SCRIPT],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=180
        )

        if process.returncode != 0:
            raise RuntimeError(
                process.stderr or "Image analysis failed."
            )

        return jsonify({
            "success": True,
            "message": (
                "Images uploaded and comparison completed successfully."
            ),
            "before_dimensions": list(before_shape),
            "after_dimensions": list(after_shape)
        })

    except subprocess.TimeoutExpired:
        error_message = "Image processing took too long. Please try again."

    except (ValueError, OSError, RuntimeError) as error:
        error_message = str(error)

    except Exception as error:
        error_message = "Unexpected error: " + str(error)

    # Restore original input images if upload or analysis failed
    try:
        if os.path.exists(backup_before):
            shutil.copy2(backup_before, BEFORE_IMAGE)
        elif not had_before and os.path.exists(BEFORE_IMAGE):
            os.remove(BEFORE_IMAGE)

        if os.path.exists(backup_after):
            shutil.copy2(backup_after, AFTER_IMAGE)
        elif not had_after and os.path.exists(AFTER_IMAGE):
            os.remove(AFTER_IMAGE)

    except OSError:
        pass

    return jsonify({
        "success": False,
        "message": error_message
    }), 500

    # Clean up backups after a successful upload
    # (Successful requests return above.)


# --------------------------------------------------
# 6. UPDATE CANDIDATE VERIFICATION STATUS
# --------------------------------------------------

@app.route(
    "/update_status/<int:candidate_id>",
    methods=["POST"]
)
def update_status(candidate_id):

    data = request.get_json(silent=True) or {}

    new_status = data.get("status")

    allowed_statuses = [
        "Pending Verification",
        "Verified",
        "Rejected"
    ]

    if new_status not in allowed_statuses:
        return jsonify({
            "success": False,
            "message": "Invalid verification status."
        }), 400

    results = load_detection_results()
    candidates = results.get("candidates", [])

    candidate = next(
        (
            item for item in candidates
            if isinstance(item, dict)
            and int(item.get("id", -1)) == candidate_id
        ),
        None
    )

    if candidate is None:
        return jsonify({
            "success": False,
            "message": "Candidate not found."
        }), 404

    old_status = candidate.get(
        "status",
        "Pending Verification"
    )

    candidate["status"] = new_status

    save_json(RESULT_FILE, results)

    # Add history only when the status changes
    if old_status != new_status:

        history = load_verification_history()

        history.append({
            "candidate_id": candidate_id,
            "old_status": old_status,
            "new_status": new_status,
            "timestamp": datetime.now().isoformat(
                timespec="seconds"
            )
        })

        save_json(HISTORY_FILE, history)

    return jsonify({
        "success": True,
        "message": "Candidate status updated successfully.",
        "candidate_id": candidate_id,
        "status": new_status
    })


# --------------------------------------------------
# 7. VERIFICATION HISTORY
# --------------------------------------------------

@app.route("/verification_history")
def verification_history():

    history = load_verification_history()

    return jsonify({
        "success": True,
        "history": history
    })


# --------------------------------------------------
# 8. DOWNLOAD CANDIDATE CSV
# --------------------------------------------------

@app.route("/download_csv")
def download_csv():

    results = load_detection_results()
    candidates = results.get("candidates", [])

    output = io.StringIO()

    writer = csv.writer(output)

    writer.writerow([
        "Candidate ID",
        "X Position",
        "Y Position",
        "Width",
        "Height",
        "Area Pixels",
        "Verification Status"
    ])

    for candidate in candidates:

        if not isinstance(candidate, dict):
            continue

        writer.writerow([
            candidate.get("id", ""),
            candidate.get("x", ""),
            candidate.get("y", ""),
            candidate.get("width", ""),
            candidate.get("height", ""),
            candidate.get("area_pixels", ""),
            candidate.get("status", "")
        ])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition":
                "attachment; filename=QuarryWatch_Candidates.csv"
        }
    )


# --------------------------------------------------
# 9. DOWNLOAD VERIFICATION HISTORY CSV
# --------------------------------------------------

@app.route("/download_history_csv")
def download_history_csv():

    history = load_verification_history()

    output = io.StringIO()

    writer = csv.writer(output)

    writer.writerow([
        "Candidate ID",
        "Old Status",
        "New Status",
        "Date and Time"
    ])

    for item in history:

        if not isinstance(item, dict):
            continue

        writer.writerow([
            item.get("candidate_id", ""),
            item.get("old_status", ""),
            item.get("new_status", ""),
            item.get("timestamp", "")
        ])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition":
                "attachment; filename=QuarryWatch_Verification_History.csv"
        }
    )


# --------------------------------------------------
# 10. DOWNLOAD PDF REPORT
# --------------------------------------------------

@app.route("/download_pdf_report")
def download_pdf_report():

    results = load_detection_results()
    candidates = results.get("candidates", [])
    history = load_verification_history()

    total = len(candidates)

    verified = sum(
        1 for item in candidates
        if isinstance(item, dict)
        and item.get("status") == "Verified"
    )

    rejected = sum(
        1 for item in candidates
        if isinstance(item, dict)
        and item.get("status") == "Rejected"
    )

    pending = sum(
        1 for item in candidates
        if isinstance(item, dict)
        and item.get("status") == "Pending Verification"
    )

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=24,
        textColor=colors.HexColor("#16834A"),
        alignment=TA_CENTER,
        spaceAfter=12
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#16834A"),
        spaceBefore=10,
        spaceAfter=8
    )

    normal_style = styles["BodyText"]

    story = []

    # Cover page
    story.append(Spacer(1, 35 * mm))

    story.append(
        Paragraph("QUARRYWATCH AI", title_style)
    )

    story.append(
        Paragraph(
            "AI-Powered Satellite Monitoring and "
            "Quarry Boundary Encroachment Detection System",
            ParagraphStyle(
                "Subtitle",
                parent=normal_style,
                alignment=TA_CENTER,
                fontSize=13
            )
        )
    )

    story.append(Spacer(1, 15 * mm))

    story.append(
        Paragraph(
            "Project Monitoring Report",
            ParagraphStyle(
                "CoverText",
                parent=normal_style,
                alignment=TA_CENTER,
                fontSize=16
            )
        )
    )

    story.append(Spacer(1, 8 * mm))

    story.append(
        Paragraph(
            "Generated on: "
            + datetime.now().strftime("%d-%m-%Y %H:%M"),
            ParagraphStyle(
                "DateText",
                parent=normal_style,
                alignment=TA_CENTER
            )
        )
    )

    story.append(PageBreak())

    # Project overview
    story.append(
        Paragraph("Project Overview", heading_style)
    )

    story.append(
        Paragraph(
            "QuarryWatch AI is a prototype designed to compare "
            "earlier and newer satellite images and identify "
            "preliminary visual-change regions for human review.",
            normal_style
        )
    )

    story.append(Spacer(1, 8 * mm))

    story.append(
        Paragraph("Detection Summary", heading_style)
    )

    summary_data = [
        ["Metric", "Value"],
        ["Total candidate regions", str(total)],
        [
            "Preliminary visual difference",
            str(results.get("visual_difference", 0)) + "%"
        ],
        ["Verified", str(verified)],
        ["Rejected", str(rejected)],
        ["Pending verification", str(pending)]
    ]

    summary_table = Table(
        summary_data,
        colWidths=[85 * mm, 55 * mm]
    )

    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#16834A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")
    ]))

    story.append(summary_table)

    story.append(PageBreak())

    # Candidate table
    story.append(
        Paragraph("Candidate Detection Details", heading_style)
    )

    table_data = [[
        "ID",
        "X",
        "Y",
        "Width",
        "Height",
        "Area (pixels)",
        "Status"
    ]]

    for item in candidates:

        if not isinstance(item, dict):
            continue

        table_data.append([
            str(item.get("id", "")),
            str(item.get("x", "")),
            str(item.get("y", "")),
            str(item.get("width", "")),
            str(item.get("height", "")),
            str(item.get("area_pixels", "")),
            str(item.get("status", ""))
        ])

    candidate_table = Table(
        table_data,
        repeatRows=1,
        colWidths=[
            15 * mm,
            18 * mm,
            18 * mm,
            20 * mm,
            20 * mm,
            30 * mm,
            55 * mm
        ]
    )

    candidate_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#16834A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("PADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    story.append(candidate_table)

    # Verification history
    story.append(PageBreak())

    story.append(
        Paragraph("Verification History", heading_style)
    )

    history_data = [[
        "Candidate ID",
        "Old Status",
        "New Status",
        "Date and Time"
    ]]

    for item in history:

        if not isinstance(item, dict):
            continue

        history_data.append([
            str(item.get("candidate_id", "")),
            str(item.get("old_status", "")),
            str(item.get("new_status", "")),
            str(item.get("timestamp", ""))
        ])

    if len(history_data) == 1:
        history_data.append([
            "-", "No history available", "-", "-"
        ])

    history_table = Table(
        history_data,
        repeatRows=1,
        colWidths=[
            35 * mm,
            55 * mm,
            55 * mm,
            75 * mm
        ]
    )

    history_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#16834A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("FONTSIZE", (0, 0), (-1, -1), 8)
    ]))

    story.append(history_table)

    story.append(Spacer(1, 12 * mm))

    story.append(
        Paragraph("Important Disclaimer", heading_style)
    )

    story.append(
        Paragraph(
            "The detected regions represent preliminary pixel-level "
            "visual differences between the supplied images. They are "
            "not confirmed quarry activity or legal boundary violations. "
            "Differences may also result from lighting, seasonal changes, "
            "image alignment or image quality. Official lease boundaries, "
            "georeferencing and field verification are required before "
            "making any legal or regulatory conclusion.",
            normal_style
        )
    )

    document.build(story)

    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name="QuarryWatch_AI_Report.pdf",
        mimetype="application/pdf"
    )


# --------------------------------------------------
# 11. FILE SIZE ERROR HANDLER
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "success": False,
        "message": "Upload size is too large. Maximum request size is 20 MB."
    }), 413


# --------------------------------------------------
# 12. RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )