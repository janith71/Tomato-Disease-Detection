import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import tensorflow as tf
import numpy as np
from PIL import Image, ImageTk
import os

# --- Constants & Configuration ---
MODEL_PATH = "tomato_cnn_model.h5"
IMG_SIZE = (224, 224)

# Standard class names for Tomato Disease Classification (PlantVillage Dataset)
# NOTE: The order of classes matters. If your model was trained with a different
# order or different classes, please update this list accordingly.
CLASS_NAMES = [
    'Tomato_Bacterial_spot',
    'Tomato_Early_blight',
    'Tomato_Late_blight',
    'Tomato_Leaf_Mold',
    'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato_Target_Spot',
    'Tomato_Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato_Tomato_mosaic_virus',
    'Tomato_healthy'
]

class TomatoApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Tomato Disease Classifier")
        self.root.geometry("900x700")
        self.root.configure(bg="#f0f0f0")

        # Variables
        self.model = None
        self.current_image_path = None
        self.history_data = []
        self.confidence_threshold = 60.0  # Default threshold percentage

        # Load Model
        self.load_model()

        # UI Setup
        self.create_widgets()

    def load_model(self):
        """Loads the pre-trained Keras model."""
        if not os.path.exists(MODEL_PATH):
            messagebox.showerror("Error", f"Model file '{MODEL_PATH}' not found.\nPlease place it in the same directory as this script.")
            self.model = None
            return

        try:
            self.model = tf.keras.models.load_model(MODEL_PATH)
            print("Model loaded successfully.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model:\n{e}")
            self.model = None

    def create_widgets(self):
        """Creates the GUI elements."""
        # --- Main Layout (Left: Image & Controls, Right: History & Settings) ---
        main_frame = tk.Frame(self.root, bg="#f0f0f0")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        left_frame = tk.Frame(main_frame, bg="white", relief=tk.RIDGE, bd=2)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        right_frame = tk.Frame(main_frame, bg="#f0f0f0")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False)

        # --- Left Panel: Image Display & Controls ---
        
        # Title
        tk.Label(left_frame, text="Image Analysis", font=("Helvetica", 16, "bold"), bg="white").pack(pady=10)

        # Image Canvas
        self.image_label = tk.Label(left_frame, text="No Image Uploaded", bg="#e0e0e0", width=50, height=20)
        self.image_label.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)

        # Buttons Frame
        btn_frame = tk.Frame(left_frame, bg="white")
        btn_frame.pack(pady=20)

        tk.Button(btn_frame, text="Upload Image", command=self.upload_image, bg="#2196F3", fg="white", font=("Arial", 12), width=15).grid(row=0, column=0, padx=10)
        tk.Button(btn_frame, text="Analyze Image", command=self.analyze_image, bg="#4CAF50", fg="white", font=("Arial", 12), width=15).grid(row=0, column=1, padx=10)

        # Result Display
        self.result_label = tk.Label(left_frame, text="Result: Waiting...", font=("Arial", 14), bg="white", fg="#333")
        self.result_label.pack(pady=10)

        # --- Right Panel: Settings & History ---

        # Settings Section
        settings_frame = tk.LabelFrame(right_frame, text="Settings", font=("Arial", 10, "bold"), bg="white", padx=10, pady=10)
        settings_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(settings_frame, text="Confidence Threshold (%):", bg="white").pack(anchor=tk.W)
        self.threshold_var = tk.DoubleVar(value=self.confidence_threshold)
        tk.Scale(settings_frame, from_=0, to=100, orient=tk.HORIZONTAL, variable=self.threshold_var, bg="white").pack(fill=tk.X)


        # History Section
        history_frame = tk.LabelFrame(right_frame, text="History", font=("Arial", 10, "bold"), bg="white", padx=10, pady=10)
        history_frame.pack(fill=tk.BOTH, expand=True)

        # Treeview for History
        columns = ("Image", "Result", "Conf")
        self.history_tree = ttk.Treeview(history_frame, columns=columns, show="headings", height=15)
        self.history_tree.heading("Image", text="Image")
        self.history_tree.heading("Result", text="Result")
        self.history_tree.heading("Conf", text="Conf %")
        
        self.history_tree.column("Image", width=80)
        self.history_tree.column("Result", width=120)
        self.history_tree.column("Conf", width=60)

        self.history_tree.pack(fill=tk.BOTH, expand=True, pady=5)

        # Clear History Button
        tk.Button(history_frame, text="Clear History", command=self.clear_history, bg="#FF5722", fg="white").pack(pady=5, fill=tk.X)

    def upload_image(self):
        """Handles image uploading."""
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
        if not file_path:
            return

        self.current_image_path = file_path
        self.display_image(file_path)
        self.result_label.config(text="Result: Ready to Analyze", fg="#333")

    def display_image(self, file_path):
        """Resizes and displays the image on the label."""
        try:
            img = Image.open(file_path)
            # Resize for display (keep aspect ratio)
            img.thumbnail((400, 400))
            self.tk_image = ImageTk.PhotoImage(img)
            self.image_label.config(image=self.tk_image, text="")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open image:\n{e}")

    def analyze_image(self):
        """Preprocesses the image, runs the model, and updates UI."""
        if not self.model:
            messagebox.showerror("Error", "Model not loaded!")
            return

        if not self.current_image_path:
            messagebox.showwarning("Warning", "Please upload an image first!")
            return

        try:
            # 1. Load and Preprocess Image
            img = Image.open(self.current_image_path).convert('RGB')
            img = img.resize(IMG_SIZE)
            img_array = np.array(img)
            
            # Normalize (1/255)
            img_array = img_array / 255.0
            
            # Expand dims to match model input (1, 224, 224, 3)
            img_array = np.expand_dims(img_array, axis=0)

            # 2. Predict
            predictions = self.model.predict(img_array)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = np.max(predictions[0]) * 100

            # 3. Get Class Name
            if predicted_class_idx < len(CLASS_NAMES):
                predicted_label = CLASS_NAMES[predicted_class_idx]
            else:
                predicted_label = f"Class {predicted_class_idx}"

            # 4. Check Threshold
            threshold = self.threshold_var.get()
            result_text = f"{predicted_label} ({confidence:.2f}%)"
            
            if confidence < threshold:
                color = "#FF9800" # Orange for low confidence
                result_text += " [Low Confidence]"
            else:
                color = "#4CAF50" # Green for good confidence

            self.result_label.config(text=f"Result: {result_text}", fg=color)

            # 5. Update History
            self.add_to_history(os.path.basename(self.current_image_path), predicted_label, confidence)

        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed:\n{e}")

    def add_to_history(self, filename, result, confidence):
        """Adds a record to the history treeview."""
        self.history_tree.insert("", 0, values=(filename, result, f"{confidence:.1f}%"))
        self.history_data.append((filename, result, confidence))

    def clear_history(self):
        """Clears the history list."""
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        self.history_data = []

if __name__ == "__main__":
    root = tk.Tk()
    app = TomatoApp(root)
    root.mainloop()
