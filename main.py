import os
import cv2
import time
import numpy as np
import customtkinter as ctk
from tkinter import filedialog
from PIL import Image
from ultralytics import YOLO
from pathlib import Path
import threading
import torch

# ==============================
# Config
# ==============================
MODEL_PATH = Path(__file__).parent / "best.pt"
OUTPUT_TXT_NAME = "detections.txt"

# CUDA / CPU auto selection
DEVICE = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    print("✅ CUDA detected -> YOLO will run on GPU")
else:
    print("⚠️ CUDA not available -> YOLO will run on CPU")

# ==============================
# Load Model
# ==============================
model = YOLO(str(MODEL_PATH))

# ==============================
# Preprocess (same as training)
# ==============================
# ==============================
# Preprocess (controlled)
# ==============================
USE_EXTRA_PREPROCESS = True  

def preprocess_image(img_bgr):
    if img_bgr is None:
        return None

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # نفس training
    gray = np.log1p(gray)
    gray = (gray - gray.min()) / (gray.max() - gray.min() + 1e-6)
    gray = (gray * 255).astype(np.uint8)

    # optional enhancement (اللي كان عندك)
    if USE_EXTRA_PREPROCESS:
        gray = cv2.GaussianBlur(gray, (5,5), 0)
        gray = cv2.dilate(gray, np.ones((3,3), np.uint8))

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return gray_3ch
# ==============================
# Detection Logic
# ==============================
detected_images = []
current_index = 0

def run_detection(image_paths, save_dir):
    global detected_images

    temp_results = []
    total = len(image_paths)

    output_txt_path = os.path.join(save_dir, OUTPUT_TXT_NAME)

    total_start = time.perf_counter()

    with open(output_txt_path, "w", encoding="utf-8") as f:
        for idx, path in enumerate(image_paths):
            image_start = time.perf_counter()

            original = cv2.imread(path)
            if original is None:
                print(f"❌ Could not read: {path}")
                continue

            h_orig, w_orig = original.shape[:2]

            # اقرأ الصورة مرة واحدة فقط واشتغل عليها
            processed = preprocess_image(original)
            if processed is None:
                continue

            conf_value = float(conf_slider.get())

            with torch.inference_mode():
                results = model.predict(
                    source=processed,
                    imgsz=640,          # سيبتها زي ما هي
                    conf=conf_value,
                    iou=0.3,
                    device=DEVICE,
                    half=USE_HALF,
                    verbose=False
                )

            r = results[0]

            boxes = r.boxes
            f.write(f"\nImage: {os.path.basename(path)}\n")

            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                classes = boxes.cls.cpu().numpy()

                h_proc, w_proc = processed.shape[:2]
                scale_x = w_orig / w_proc
                scale_y = h_orig / h_proc

                for box, conf, cls in zip(xyxy, confs, classes):
                    x1, y1, x2, y2 = box

                    x1 = int(x1 * scale_x)
                    x2 = int(x2 * scale_x)
                    y1 = int(y1 * scale_y)
                    y2 = int(y2 * scale_y)

                    class_id = int(cls)
                    label_name = model.names[class_id]
                    label = f"{label_name} {conf:.2f}"

                    cv2.rectangle(original, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        original,
                        label,
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                    f.write(
                        f"Class: {label_name}, "
                        f"Conf: {conf:.4f}, "
                        f"Box: ({x1}, {y1}, {x2}, {y2})\n"
                    )
            else:
                f.write("No detections\n")

            temp_results.append(original.copy())

            progress = (idx + 1) / total
            app.after(0, progress_bar.set, progress)

            elapsed_img = time.perf_counter() - image_start
            print(f"✅ {os.path.basename(path)} processed in {elapsed_img:.2f}s")

    total_elapsed = time.perf_counter() - total_start
    print(f"\n⏱ Total detection time: {total_elapsed:.2f}s")

    app.after(0, finish_detection, temp_results)

def finish_detection(results):
    global detected_images, current_index

    detected_images = results
    current_index = 0

    if detected_images:
        show_image(detected_images[0])
    else:
        image_label.configure(image=None)
        image_label.image = None

    progress_bar.set(1)
    update_nav_buttons()

def threaded_detection(paths, save_dir):
    threading.Thread(
        target=run_detection,
        args=(paths, save_dir),
        daemon=True
    ).start()

# ==============================
# Image Display
# ==============================
def show_image(img_array):
    img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_pil = img_pil.resize((500, 400))

    ctk_img = ctk.CTkImage(light_image=img_pil, dark_image=img_pil, size=(500, 400))
    image_label.configure(image=ctk_img)
    image_label.image = ctk_img

# ==============================
# Navigation
# ==============================
def prev_image():
    global current_index
    if detected_images and current_index > 0:
        current_index -= 1
        show_image(detected_images[current_index])
        update_nav_buttons()

def next_image():
    global current_index
    if detected_images and current_index < len(detected_images) - 1:
        current_index += 1
        show_image(detected_images[current_index])
        update_nav_buttons()

def update_nav_buttons():
    global detected_images, current_index

    if not detected_images:
        prev_btn.configure(state="disabled")
        next_btn.configure(state="disabled")
        counter_label.configure(text="0/0")
        return

    prev_btn.configure(state="normal" if current_index > 0 else "disabled")
    next_btn.configure(state="normal" if current_index < len(detected_images) - 1 else "disabled")
    counter_label.configure(text=f"{current_index + 1}/{len(detected_images)}")

# ==============================
# File Selectors
# ==============================
def select_images():
    paths = filedialog.askopenfilenames(
        filetypes=[("Images", "*.jpg *.jpeg *.png")]
    )
    if paths:
        save_dir = os.path.dirname(paths[0])
        threaded_detection(paths, save_dir)

def select_folder():
    folder = filedialog.askdirectory()
    if folder:
        image_paths = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        threaded_detection(image_paths, folder)

# ==============================
# Slider
# ==============================
def update_conf_label(value):
    conf_value_label.configure(text=f"{float(value):.2f}")

# ==============================
# UI
# ==============================
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("YOLO Signal Detection Control")
app.geometry("600x750")

title = ctk.CTkLabel(app, text="YOLO Detection Panel", font=("Arial", 22))
title.pack(pady=10)

conf_frame = ctk.CTkFrame(app, fg_color="transparent")
conf_frame.pack(pady=5)

conf_label = ctk.CTkLabel(conf_frame, text="Confidence Threshold:")
conf_label.pack(side="left", padx=5)

conf_value_label = ctk.CTkLabel(conf_frame, text="0.25")
conf_value_label.pack(side="left", padx=5)

conf_slider = ctk.CTkSlider(app, from_=0.1, to=0.9, number_of_steps=80, command=update_conf_label)
conf_slider.set(0.25)
conf_slider.pack(pady=10)

btn_images = ctk.CTkButton(app, text="Select Images", command=select_images)
btn_images.pack(pady=5)

btn_folder = ctk.CTkButton(app, text="Select Folder", command=select_folder)
btn_folder.pack(pady=5)

progress_bar = ctk.CTkProgressBar(app, width=400)
progress_bar.pack(pady=15)
progress_bar.set(0)

image_label = ctk.CTkLabel(app, text="")
image_label.pack(pady=10)

nav_frame = ctk.CTkFrame(app)
nav_frame.pack(pady=10)

prev_btn = ctk.CTkButton(nav_frame, text="◀ Previous", width=120, command=prev_image)
prev_btn.pack(side="left", padx=10)

counter_label = ctk.CTkLabel(nav_frame, text="0/0")
counter_label.pack(side="left", padx=10)

next_btn = ctk.CTkButton(nav_frame, text="Next ▶", width=120, command=next_image)
next_btn.pack(side="left", padx=10)

prev_btn.configure(state="disabled")
next_btn.configure(state="disabled")

exit_btn = ctk.CTkButton(app, text="Exit", fg_color="red", command=app.destroy)
exit_btn.pack(pady=20)

app.mainloop()