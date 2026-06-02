import os
import sys
import tempfile
import torch
import numpy as np
from PIL import Image
from datetime import datetime

from django.shortcuts import render
from django.http import FileResponse
from django.conf import settings
from django.views.decorators.csrf import csrf_exempt

# ReportLab Platypus imports
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors



# Load YOLO model
def load_model():
    import pathlib
    import platform
    if platform.system() == 'Windows':
        pathlib.PosixPath = pathlib.WindowsPath

    model_path = os.path.join(settings.BASE_DIR, 'models', 'weapon.pt')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at: {model_path}")

    sys.path.append(os.path.join(settings.BASE_DIR, 'yolov5'))
    from models.common import DetectMultiBackend
    model = DetectMultiBackend(model_path, device='cpu')
    model.eval()
    return model

# Helper to format date YYYY-MM-DD to DD/MM/YYYY
def format_date(date_str):
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        return dt.strftime("%d/%m/%Y")
    except Exception:
        return date_str

# Render home page
def home(request):
    return render(request, 'observations/home.html')

# Render FIR index page
def index(request):
    return render(request, 'observations/index.html')

# Generate PDF Complaint Report using Gemini and YOLO
@csrf_exempt
def generate_report(request):
    if request.method == 'POST':
        images = request.FILES.getlist('image')
        if len(images) != 1:
            return render(request, 'observations/index.html', {'error': 'Please upload exactly one crime scene image.'})

        image_file = images[0]

        # Extract Complainant Form Parameters
        sho_station = request.POST.get('sho_station', '').strip()
        sho_address = request.POST.get('sho_address', '').strip()
        complaint_date = format_date(request.POST.get('complaint_date', ''))
        writing_place = request.POST.get('writing_place', '').strip()
        subject = request.POST.get('subject', '').strip()
        
        complainant_name = request.POST.get('complainant_name', '').strip()
        relationship_type = request.POST.get('relationship_type', 'son of').strip()
        relationship_name = request.POST.get('relationship_name', '').strip()
        complainant_age = request.POST.get('complainant_age', '').strip()
        complainant_address = request.POST.get('complainant_address', '').strip()
        complainant_phone = request.POST.get('complainant_phone', '').strip()
        email = request.POST.get('email', '').strip()

        # Extract Incident Details
        incident_date = format_date(request.POST.get('incident_date', ''))
        incident_time = request.POST.get('incident_time', '').strip()
        incident_place = request.POST.get('incident_place', '').strip()
        suspects = request.POST.get('suspects', 'Unknown persons').strip()
        witnesses = request.POST.get('witnesses', 'None').strip()
        stolen_property = request.POST.get('stolen_property', '').strip()


        # Load YOLO model & image processing
        try:
            model = load_model()
        except Exception as e:
            return render(request, 'observations/index.html', {'error': f"Failed to load YOLOv5 model: {str(e)}"})

        stride = model.stride if isinstance(model.stride, int) else int(max(model.stride))
        imgsz = 640

        # Read image for YOLO
        try:
            img = Image.open(image_file).convert('RGB')
        except Exception as e:
            return render(request, 'observations/index.html', {'error': f"Invalid image file: {str(e)}"})

        img_np = np.array(img)

        # Import YOLO utility modules dynamically
        from utils.augmentations import letterbox
        from utils.general import non_max_suppression, scale_boxes
        from utils.plots import Annotator

        # Prepare image for model inference
        img_resized = letterbox(img_np, new_shape=imgsz, stride=stride)[0]
        img_resized = img_resized.transpose((2, 0, 1))
        img_resized = np.ascontiguousarray(img_resized)

        img_tensor = torch.from_numpy(img_resized).float() / 255.0
        if img_tensor.ndimension() == 3:
            img_tensor = img_tensor.unsqueeze(0)

        # Run inference
        with torch.no_grad():
            pred = model(img_tensor)
            pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45)

        annotator = Annotator(img_np.copy(), line_width=2)
        det = pred[0]

        detected_objects = []
        if det is not None and len(det):
            det[:, :4] = scale_boxes(img_tensor.shape[2:], det[:, :4], img_np.shape).round()
            for *xyxy, conf, cls in det:
                label = f'{model.names[int(cls)]}'
                detected_objects.append(f"{label} (confidence: {conf:.2f})")
                annotator.box_label(xyxy, f'{label} {conf:.2f}')

        # Save annotated image
        annotated_img = annotator.result()
        annotated_img_pil = Image.fromarray(annotated_img)
        temp_img_path = os.path.join(tempfile.gettempdir(), f"processed_{image_file.name}")
        annotated_img_pil.save(temp_img_path)

        # Format detection results for the description
        objects_str = ", ".join(detected_objects) if detected_objects else "No specific weapons/evidence objects were automatically identified by the detection model."
        description = f"Based on the preliminary forensic observation, the following items of evidence were detected at the scene: {objects_str}. Please find the attached annotated evidence photograph."

        # Generate the downloadable PDF using ReportLab Platypus
        try:
            pdf_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            doc = SimpleDocTemplate(
                pdf_file.name,
                pagesize=A4,
                rightMargin=54,
                leftMargin=54,
                topMargin=54,
                bottomMargin=54
            )

            styles = getSampleStyleSheet()
            
            # Base style configurations
            body_style = ParagraphStyle(
                'ComplaintBody',
                parent=styles['Normal'],
                fontName='Helvetica',
                fontSize=11,
                leading=15,
                spaceAfter=10
            )
            bold_style = ParagraphStyle(
                'ComplaintBold',
                parent=body_style,
                fontName='Helvetica-Bold'
            )

            story = []

            # Address SHO
            story.append(Paragraph("<b>To,</b>", body_style))
            story.append(Paragraph("<b>The Station House Officer (SHO),</b>", body_style))
            story.append(Paragraph(sho_station, body_style))
            story.append(Paragraph(sho_address, body_style))
            story.append(Spacer(1, 12))

            # Date and Place
            story.append(Paragraph(f"<b>Date:</b> {complaint_date}", body_style))
            story.append(Paragraph(f"<b>Place:</b> {writing_place}", body_style))
            story.append(Spacer(1, 12))

            # Subject
            story.append(Paragraph(f"<b>Subject: Complaint regarding {subject}</b>", body_style))
            story.append(Spacer(1, 12))

            # Respected Sir/Madam
            story.append(Paragraph("Respected Sir/Madam,", body_style))
            story.append(Spacer(1, 6))

            # Introduction details
            intro_text = (
                f"I, <b>{complainant_name}</b>, {relationship_type} <b>{relationship_name}</b>, "
                f"aged about {complainant_age} years, residing at {complainant_address}, "
                f"and contactable at {complainant_phone}, do hereby report the following incident:"
            )
            story.append(Paragraph(intro_text, body_style))
            story.append(Spacer(1, 10))

            # Incident metadata
            story.append(Paragraph(f"1. <b>Date and Time of Incident:</b> On {incident_date} at approximately {incident_time}.", body_style))
            story.append(Paragraph(f"2. <b>Place of Occurrence:</b> {incident_place}.", body_style))
            story.append(Paragraph(f"3. <b>Name of Accused/Suspects (if known):</b> {suspects}.", body_style))
            story.append(Paragraph(f"4. <b>Witness Details (if any):</b> {witnesses}.", body_style))
            story.append(Spacer(1, 10))

            # Description generated by AI
            story.append(Paragraph("<b>Description of the Incident:</b>", bold_style))
            formatted_desc = description.replace("\n", "<br/>")
            story.append(Paragraph(formatted_desc, body_style))
            story.append(Spacer(1, 10))

            # Stolen property details (if supplied)
            if stolen_property:
                story.append(Paragraph("<b>Details of Lost/Stolen Property (if applicable):</b>", bold_style))
                formatted_stolen = stolen_property.replace("\n", "<br/>")
                story.append(Paragraph(formatted_stolen, body_style))
                story.append(Spacer(1, 10))

            # Closing clauses
            closing_text = (
                "Therefore, I request you to kindly register a First Information Report (FIR) / "
                "Non-Cognizable Report (NCR) under the relevant sections of the law, "
                "initiate an investigation, and take appropriate action against the culprits."
            )
            story.append(Paragraph(closing_text, body_style))
            story.append(Paragraph("A copy of my ID proof [Aadhaar/PAN/Passport] is attached herewith.", body_style))
            story.append(Spacer(1, 12))

            story.append(Paragraph("Thanking you.", body_style))
            story.append(Spacer(1, 12))

            story.append(Paragraph("Yours faithfully,", body_style))
            story.append(Spacer(1, 24))
            story.append(Paragraph("_______________________", body_style))
            story.append(Paragraph("(Signature)", body_style))
            story.append(Paragraph(f"<b>Name:</b> {complainant_name}", body_style))
            story.append(Paragraph(f"<b>Contact Number:</b> {complainant_phone}", body_style))
            story.append(Paragraph(f"<b>Email ID:</b> {email}", body_style))

            # Append the annotated crime scene image to the report
            if os.path.exists(temp_img_path):
                story.append(Spacer(1, 20))
                story.append(Paragraph("<b>Evidence Photo (Annotated with YOLO Detections):</b>", bold_style))
                story.append(Spacer(1, 10))
                
                # Image sizing and constraints
                img_width = 420
                img_height = 315 # 4:3 Aspect Ratio
                story.append(RLImage(temp_img_path, width=img_width, height=img_height))

            # Build document
            doc.build(story)

            # Return downloadable file
            return FileResponse(open(pdf_file.name, 'rb'), as_attachment=True, filename=f"SHO_Complaint_Report_{complainant_name.replace(' ', '_')}.pdf")

        except Exception as e:
            return render(request, 'observations/index.html', {'error': f"Failed to generate PDF Report: {str(e)}"})

    return render(request, 'observations/index.html')

# Render forensic index page
def forensic_index(request):
    return render(request, 'observations/forensic.html')

@csrf_exempt
def generate_forensic_report(request):
    if request.method == 'POST':
        report_no = request.POST.get('report_no', '').strip()
        report_date = format_date(request.POST.get('report_date', ''))
        police_station = request.POST.get('police_station', '').strip()
        fir_no = request.POST.get('fir_no', '').strip()
        crime_no = request.POST.get('crime_no', '').strip()
        sections = request.POST.get('sections', '').strip()
        investigating_officer = request.POST.get('investigating_officer', '').strip()
        
        exhibits = []
        for i in range(1, 4):
            no = request.POST.get(f'exhibit_no_{i}', '').strip()
            desc = request.POST.get(f'exhibit_desc_{i}', '').strip()
            seal = request.POST.get(f'exhibit_seal_{i}', '').strip()
            if no or desc or seal:
                exhibits.append([no, desc, seal])
                
        purpose = request.POST.get('purpose', '').strip()
        methods = request.POST.get('methods', '').strip()
        observations = request.POST.get('observations', '').strip()
        results = request.POST.get('results', '').strip()
        conclusion = request.POST.get('conclusion', '').strip()
        
        cert_place = request.POST.get('cert_place', '').strip()
        cert_date = format_date(request.POST.get('cert_date', ''))
        expert_name = request.POST.get('expert_name', '').strip()
        expert_designation = request.POST.get('expert_designation', '').strip()
        
        temp_img_path = ""
        images = request.FILES.getlist('image')
        if images:
            image_file = images[0]
            try:
                model = load_model()
                stride = model.stride if isinstance(model.stride, int) else int(max(model.stride))
                imgsz = 640
                
                img = Image.open(image_file).convert('RGB')
                img_np = np.array(img)
                
                from utils.augmentations import letterbox
                from utils.general import non_max_suppression, scale_boxes
                from utils.plots import Annotator
                
                img_resized = letterbox(img_np, new_shape=imgsz, stride=stride)[0]
                img_resized = img_resized.transpose((2, 0, 1))
                img_resized = np.ascontiguousarray(img_resized)
                
                img_tensor = torch.from_numpy(img_resized).float() / 255.0
                if img_tensor.ndimension() == 3:
                    img_tensor = img_tensor.unsqueeze(0)
                    
                with torch.no_grad():
                    pred = model(img_tensor)
                    pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45)
                    
                annotator = Annotator(img_np.copy(), line_width=2)
                det = pred[0]
                
                if det is not None and len(det):
                    det[:, :4] = scale_boxes(img_tensor.shape[2:], det[:, :4], img_np.shape).round()
                    for *xyxy, conf, cls in det:
                        label = f'{model.names[int(cls)]}'
                        annotator.box_label(xyxy, f'{label} {conf:.2f}')
                        
                annotated_img = annotator.result()
                annotated_img_pil = Image.fromarray(annotated_img)
                temp_img_path = os.path.join(tempfile.gettempdir(), f"forensic_{image_file.name}")
                annotated_img_pil.save(temp_img_path)
            except Exception as e:
                pass
        
        try:
            pdf_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            doc = SimpleDocTemplate(
                pdf_file.name,
                pagesize=A4,
                rightMargin=54,
                leftMargin=54,
                topMargin=54,
                bottomMargin=54
            )
            
            styles = getSampleStyleSheet()
            body_style = ParagraphStyle(
                'ForensicBody',
                parent=styles['Normal'],
                fontName='Helvetica',
                fontSize=11,
                leading=15,
                spaceAfter=10
            )
            bold_style = ParagraphStyle(
                'ForensicBold',
                parent=body_style,
                fontName='Helvetica-Bold'
            )
            center_heading = ParagraphStyle(
                'ForensicHeading',
                parent=bold_style,
                fontSize=14,
                alignment=1,
                spaceAfter=20
            )
            
            story = []
            
            story.append(Paragraph("<b>FORENSIC SCIENCE LABORATORY REPORT</b>", center_heading))
            
            story.append(Paragraph(f"<b>Report No:</b> {report_no}", body_style))
            story.append(Paragraph(f"<b>Date:</b> {report_date}", body_style))
            story.append(Spacer(1, 15))
            
            story.append(Paragraph("<b>1. CASE DETAILS</b>", bold_style))
            story.append(Paragraph(f"<b>Police Station:</b> {police_station}", body_style))
            story.append(Paragraph(f"<b>FIR No:</b> {fir_no}", body_style))
            story.append(Paragraph(f"<b>Crime No:</b> {crime_no}", body_style))
            story.append(Paragraph(f"<b>Sections of Law:</b> {sections}", body_style))
            story.append(Paragraph(f"<b>Investigating Officer:</b> {investigating_officer}", body_style))
            story.append(Spacer(1, 15))
            
            story.append(Paragraph("<b>2. EXHIBITS RECEIVED</b>", bold_style))
            
            table_data = [['Exhibit No.', 'Description', 'Condition of Seal']]
            if not exhibits:
                table_data.append(['', '', ''])
            else:
                table_data.extend(exhibits)
                
            t = Table(table_data, colWidths=[80, 240, 150])
            t.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ]))
            story.append(t)
            story.append(Spacer(1, 15))
            
            story.append(Paragraph("<b>3. PURPOSE OF EXAMINATION</b>", bold_style))
            story.append(Paragraph(purpose.replace('\n', '<br/>'), body_style))
            story.append(Spacer(1, 10))
            
            story.append(Paragraph("<b>4. METHODS OF EXAMINATION</b>", bold_style))
            story.append(Paragraph(methods.replace('\n', '<br/>'), body_style))
            story.append(Spacer(1, 10))
            
            story.append(Paragraph("<b>5. OBSERVATIONS</b>", bold_style))
            story.append(Paragraph(observations.replace('\n', '<br/>'), body_style))
            story.append(Spacer(1, 10))
            
            story.append(Paragraph("<b>6. RESULTS</b>", bold_style))
            story.append(Paragraph(results.replace('\n', '<br/>'), body_style))
            story.append(Spacer(1, 10))
            
            story.append(Paragraph("<b>7. OPINION / CONCLUSION</b>", bold_style))
            story.append(Paragraph(conclusion.replace('\n', '<br/>'), body_style))
            story.append(Spacer(1, 15))
            
            story.append(Paragraph("<b>8. CERTIFICATION</b>", bold_style))
            cert_text = "I hereby certify that the exhibits described above were examined in this laboratory using accepted scientific methods and procedures. The findings reported herein are based upon the examinations conducted."
            story.append(Paragraph(cert_text, body_style))
            story.append(Spacer(1, 15))
            
            story.append(Paragraph(f"<b>Place:</b> {cert_place}", body_style))
            story.append(Paragraph(f"<b>Date:</b> {cert_date}", body_style))
            story.append(Spacer(1, 30))
            
            story.append(Paragraph("(Signature)", body_style))
            story.append(Spacer(1, 5))
            story.append(Paragraph(f"<b>Name of Expert:</b> {expert_name}", body_style))
            story.append(Paragraph(f"<b>Designation:</b> {expert_designation}", body_style))
            
            if temp_img_path and os.path.exists(temp_img_path):
                story.append(Spacer(1, 20))
                story.append(Paragraph("<b>9. EVIDENCE PHOTOGRAPH (YOLO Annotated)</b>", bold_style))
                story.append(Spacer(1, 10))
                story.append(RLImage(temp_img_path, width=420, height=315))
            
            doc.build(story)
            
            return FileResponse(open(pdf_file.name, 'rb'), as_attachment=True, filename=f"Forensic_Report_{report_no}.pdf")
            
        except Exception as e:
            return render(request, 'observations/forensic.html', {'error': f"Failed to generate PDF Report: {str(e)}"})
            
    return render(request, 'observations/forensic.html')
