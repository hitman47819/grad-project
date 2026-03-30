# YOLO Signal Detection App

A GUI-based application for running YOLO object detection on images with preprocessing and visualization.

---

## 📦 Installation

Make sure you have Python 3.8+ installed.

### Install dependencies

```bash
pip install -r requirements.txt
```

### Notes

* `tkinter` comes pre-installed with Python on Windows
* On Linux, install it manually:

```bash
sudo apt install python3-tk
```

---

## ▶️ Usage

Run the application:

```bash
python main.py
```

---

## 📁 Features

* Image & folder selection
* YOLO-based detection
* Adjustable confidence threshold
* Progress bar
* Detection results saved to `detections.txt`
* Navigation between processed images

---

## 📦 Requirements

```
opencv-python
numpy
customtkinter
Pillow
ultralytics
torch
torchvision
```
