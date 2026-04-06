import cv2
import numpy as np
from ultralytics import YOLOWorld
import tkinter as tk
from tkinter import filedialog

# -----------------------------
# FOOD LABELS (INDIAN FOCUS 🔥)
# -----------------------------
FOOD_LABELS = [
    # Indian Foods
    "biryani", "fried rice", "plain rice",
    "dal", "sambar", "curry",
    "roti", "chapati", "naan",
    "curd", "yogurt", "raita",
    "salad", "onion salad",
    "idli", "vada", "dosa",
    "upma", "poha",
    "sprouts", "oats",
    "pakoda", "samosa",
    "laddu", "sweet", "dessert",
    # Fruits
    "apple", "banana", "orange", "grape", "strawberry", 
    "kiwi", "mango", "pineapple", "watermelon", "papaya", 
    "blueberry", "peach", "cherry",
    # Vegetables
    "tomato", "potato", "onion", "carrot", "broccoli", 
    "cabbage", "spinach", "cucumber", "bell pepper", "corn",
    # Global & Fast Food
    "pizza", "burger", "sandwich", "hot dog", "french fries",
    "donut", "cake", "cookie", "chocolate", "ice cream",
    "pasta", "noodles", "sushi", "taco", "bread", "egg", "meat", "chicken"
]

# -----------------------------
# CALORIES
# -----------------------------
CALORIE_DB = {
    # Indian
    "biryani": 180, "fried rice": 170, "plain rice": 130,
    "dal": 120, "sambar": 100, "curry": 150,
    "roti": 100, "chapati": 100, "naan": 300,
    "curd": 60, "yogurt": 60, "raita": 70,
    "salad": 50, "onion salad": 40,
    "idli": 60, "vada": 150, "dosa": 120,
    "upma": 180, "poha": 150,
    "sprouts": 80, "oats": 150,
    "pakoda": 300, "samosa": 262,
    "laddu": 200, "sweet": 180, "dessert": 200,
    # Fruits (per 100g roughly or per medium item)
    "apple": 95, "banana": 105, "orange": 62, "grape": 3, "strawberry": 5, 
    "kiwi": 42, "mango": 202, "pineapple": 50, "watermelon": 30, "papaya": 43, 
    "blueberry": 2, "peach": 59, "cherry": 5,
    # Vegetables
    "tomato": 22, "potato": 161, "onion": 40, "carrot": 41, "broccoli": 31, 
    "cabbage": 22, "spinach": 7, "cucumber": 16, "bell pepper": 24, "corn": 86,
    # Global & Fast Food
    "pizza": 285, "burger": 295, "sandwich": 252, "hot dog": 314, "french fries": 312,
    "donut": 195, "cake": 235, "cookie": 53, "chocolate": 210, "ice cream": 207,
    "pasta": 131, "noodles": 138, "sushi": 200, "taco": 156, "bread": 79, 
    "egg": 78, "meat": 250, "chicken": 239
}

# -----------------------------
# LOAD MODELS
# -----------------------------
print("🚀 Loading YOLO-World...")
yolo = YOLOWorld("yolov8s-world.pt")
yolo.set_classes(FOOD_LABELS)



# -----------------------------
# MAIN PROCESS
# -----------------------------
def process_image(frame):
    # 1. Normalize image strictly to an 800px window so fonts and UI are ALWAYS perfectly sized
    # regardless of whether the user uploads a tiny 200px icon or a massive 4000px photo!
    img_h, img_w = frame.shape[:2]
    target_max = 800
    
    if img_w > img_h:
        target_w = target_max
        target_h = int(img_h * (target_max / float(img_w)))
    else:
        target_h = target_max
        target_w = int(img_w * (target_max / float(img_h)))
        
    frame = cv2.resize(frame, (target_w, target_h))

    # Pass 'conf' and 'iou' directly to YOLO to strictly remove any overlapping or weak boxes!
    results = yolo(frame, conf=0.35, iou=0.2)[0]

    food_counts = {}

    for box in results.boxes:
        # Get bounding box coordinates
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        
        # Get confidence and class id
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
            
        label = FOOD_LABELS[cls_id]

        if label not in food_counts:
            food_counts[label] = 1
        else:
            food_counts[label] += 1

        # draw JUST the bounding box, NO TEXT here and there (as requested)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # -----------------------------
    # UI (TOP LEFT LIST 🔥)
    # -----------------------------
    # ABSOLUTELY NO MORE DARK BACKGROUND BOX!
    y = 40
    total = 0
    
    # Helper to draw clean text with a neat outline
    def draw_text(text, y_pos, size, color):
        # A thinner outline (3) and thinner inside text (1) fixes the blurry distorted font!
        cv2.putText(frame, text, (30, y_pos), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 3) 
        cv2.putText(frame, text, (30, y_pos), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1)     
        
    draw_text("Detected Foods:", y, 0.8, (255, 255, 255))
    y += 40

    for food, count in food_counts.items():
        cal = CALORIE_DB.get(food, 120) * count
        total += cal

        text = f"-> {count}x {food.title()} - {cal} kcal"
        draw_text(text, y, 0.7, (0, 255, 255))
        y += 35

    draw_text(f"Total Calories: {total} kcal", y + 15, 0.85, (0, 255, 0))

    return frame


# -----------------------------
# MAIN APP
# -----------------------------
def main():
    import tkinter as tk
    from tkinter import filedialog
    
    root = tk.Tk()
    root.withdraw() # Simply withdraw, NO attributes modifying which is causing the ghost box bug!

    file_path = filedialog.askopenfilename(title="Select Food Image")
    root.destroy() # Ensure tkinter shuts down completely 

    if not file_path:
        print("No file selected")
        return

    frame = cv2.imread(file_path)

    if frame is None:
        print("Error loading image")
        return

    output = process_image(frame)

    # Inform the user how to exit to prevent the code from 'not ending'
    print("\n✅ Image processed! To exit and run again, please PRESS ANY KEY while the image window is open.")
    
    # Add a visual hint on the image itself so they don't click the 'X' button
    img_h, img_w = output.shape[:2]
    # Draw simple red text at the very bottom right instructing the user to press a key
    text = "Press ANY KEY to properly close"
    cv2.putText(output, text, (img_w - 350, img_h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    window_name = "Food Detection"
    # Create an active window that matches the EXACT dimensions of our newly resized neat image
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(window_name, output)
    
    # Wait strictly for a key press, which guarantees the script terminates!
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    main()