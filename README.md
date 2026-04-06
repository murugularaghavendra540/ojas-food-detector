# 🍕 Ojas Food Detector

An AI-powered computer vision tool using the Ultralytics YOLOv8-World model. This application visually detects various food items in images and calculates their estimated calorie counts in a single forward pass, heavily optimized for a clean visual UI.

## ✨ Features
* **YOLO-World Object Detection**: Highly accurate, single-pass inference capable of recognizing a bespoke list of food items.
* **Indian Cuisine & Global Food Focus**: Fine-tuned dictionary targeting everything from Biryani and Dosa to universal fruits and fast foods.
* **Calorie Estimation Engine**: Automatically sums calories based on the quantity and specific type of food detected in the scene.
* **Clean Visual Rendering**: Dynamically scaling windows, auto-resizing, and clearly legible stylized text overlays without dark box artifacts.

## 🛠️ Built With
* Python 
* `ultralytics` (YOLOv8-World specifically)
* `cv2` (OpenCV)
* `numpy` & `tkinter`

## 🚀 Usage
1. Ensure you have the `yolov8s-world.pt` model weights downloaded.
2. Run `python food_detector.py`.
3. Select any food image via the file prompt.
4. The YOLO-World model will draw bounding boxes around recognized food and calculate total estimated calories on the top-left screen!
