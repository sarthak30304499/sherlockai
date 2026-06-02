# SherlockAi (Crime Scene Investigator and Report Generator)
 
> Custom YOLOv8 forensic object detector with automated reporting  
> `Python` `YOLOv8` `OpenCV` `Django` `PyTorch` `Object Detection` `ReportLab`
 
---
 
## 🎯 Problem
 
Forensic investigators manually review crime scene images to identify weapons, evidence, and suspicious items — then write reports by hand. This is slow, subjective, and creates documentation backlogs in active investigations.
 
---
 
## 💡 Solution
 
An AI pipeline that does two things automatically:
 
1. **Detects objects** in crime scene images using a custom-trained YOLOv8 model
2. **Generates structured forensic and FIR reports** from detection results, outputting downloadable PDFs instantly.
 
No manual annotation of findings. No manual report writing.
 
---

## 🔬 Model Details
 
### Object Detection — YOLOv8 (Custom Trained)
- **Not a generic pretrained model** — trained specifically on forensic domain imagery
- Detects: weapons, evidence items, suspicious objects
- Multiple training iterations with accuracy improvements across rounds
- Built on the YOLOv8 architecture for real-time capable inference
 
### Report Generation
- Processes detection results (class, confidence, bounding box) into structured reports.
- Supports both **First Information Reports (FIR)** and **Forensic Science Laboratory Reports**.
- Outputs beautifully formatted PDF documents automatically.
 
---

## 🏗️ Pipeline
 
```
Crime Scene Image
       │
       ▼
┌─────────────────┐
│  YOLOv8 Model   │  ←── Custom trained on forensic imagery
│  (Detection)    │
└────────┬────────┘
         │  Detection results (objects, confidence scores, locations)
         ▼
┌─────────────────┐
│  Report System  │  ←── Formats inputs and findings into PDF
└────────┬────────┘
         │
         ▼
  FIR or Forensic Report (automated)
```
 
---
## 🚀 Features

✅ AI-based crime scene documentation  
✅ Image processing for enhanced evidence capture  
✅ YOLO object detection integration  
✅ Automated PDF report generation (FIR and Forensic) for legal use  
✅ Simple web UI with 2 main generators  
✅ Ensures legal accuracy and integrity of evidence  

---

## 💻 Tech Stack

| Component | Technology |
|---|---|
| Object Detection | YOLOv8 · PyTorch |
| Web Application | Django · Python |
| Report Generation | ReportLab · Python |
| Image Processing | OpenCV · Python |
---

---


## 🛠️ Installation & Setup

1. **Clone the repository**

   ```bash
   git clone https://github.com/sarthak30304499/sherlockai.git
   cd sherlockai
   ```

2. **Create a virtual environment**

   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**

   ```bash
   python manage.py runserver
   ```

---


## 📊 Interface & Output

![SherlockAi Home](assets/home_screenshot.png)<br />

---

## 👨‍💻 Contributors

✨ **Sarthak Palgotra** ([sarthak30304499](https://github.com/sarthak30304499))

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---
