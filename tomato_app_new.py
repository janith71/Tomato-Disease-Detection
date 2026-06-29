import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox
import tensorflow as tf
import numpy as np
from PIL import Image, ImageTk
import os
from datetime import datetime

# --- Constants & Configuration ---
MODEL_PATH = "tomato_cnn_model.h5"
IMG_SIZE = (224, 224)

# Light Theme Settings
ctk.set_appearance_mode("Light")
ctk.set_default_color_theme("green")

# Light Theme Colors
COLOR_BG = "#F5F5F0"           # Light cream background
COLOR_WHITE = "#FFFFFF"         # Pure white for cards
COLOR_PRIMARY = "#2ECC71"       # Vibrant green (primary actions)
COLOR_PRIMARY_DARK = "#27AE60"  # Darker green (hover)
COLOR_SUCCESS = "#1E8449"       # Success states
COLOR_TEXT = "#2C3E50"          # Dark gray text
COLOR_TEXT_LIGHT = "#7F8C8D"    # Light gray (secondary text)
COLOR_BORDER = "#BDC3C7"        # Subtle borders
COLOR_DANGER = "#E74C3C"        # Red for diseases
COLOR_SIDEBAR = "#34495E"       # Dark sidebar

# Class Names
CLASS_NAMES = [
    'Tomato_Bacterial_spot', 'Tomato_Early_blight', 'Tomato_Late_blight',
    'Tomato_Leaf_Mold', 'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot', 'Tomato__Tomato_YellowLeaf__Curl_Virus',
    'Tomato__Tomato_mosaic_virus', 'Tomato_healthy'
]

# Disease Info Dictionary
DISEASE_INFO = {
    'Tomato_Bacterial_spot': {
        'name': 'Bacterial Spot',
        'pathogen': 'Xanthomonas campestris pv. vesicatoria',
        'action': 'Apply copper-based sprays. Remove infected plant debris. Practice crop rotation.'
    },
    'Tomato_Early_blight': {
        'name': 'Early Blight',
        'pathogen': 'Alternaria solani',
        'action': 'Apply fungicides like chlorothalonil or copper. Mulch to prevent soil splash.'
    },
    'Tomato_Late_blight': {
        'name': 'Late Blight',
        'pathogen': 'Phytophthora infestans',
        'action': 'Use fungicides. Destroy infected plants immediately. Avoid overhead watering.'
    },
    'Tomato_Leaf_Mold': {
        'name': 'Leaf Mold',
        'pathogen': 'Passalora fulva',
        'action': 'Improve air circulation. Reduce humidity. Apply fungicides if severe.'
    },
    'Tomato_Septoria_leaf_spot': {
        'name': 'Septoria Leaf Spot',
        'pathogen': 'Septoria lycopersici',
        'action': 'Remove infected leaves. Apply fungicides. Mulch around plants.'
    },
    'Tomato_Spider_mites_Two_spotted_spider_mite': {
        'name': 'Spider Mites',
        'pathogen': 'Tetranychus urticae',
        'action': 'Spray with water. Use insecticidal soap or neem oil. Introduce predatory mites.'
    },
    'Tomato__Target_Spot': {
        'name': 'Target Spot',
        'pathogen': 'Corynespora cassiicola',
        'action': 'Apply fungicides. Remove infected plant parts. Improve air circulation.'
    },
    'Tomato__Tomato_YellowLeaf__Curl_Virus': {
        'name': 'Yellow Leaf Curl Virus',
        'pathogen': 'Begomovirus',
        'action': 'Control whitefly vectors. Remove infected plants. Use resistant varieties.'
    },
    'Tomato__Tomato_mosaic_virus': {
        'name': 'Tomato Mosaic Virus',
        'pathogen': 'Tobamovirus',
        'action': 'Remove infected plants. Disinfect tools. Use virus-free seeds.'
    },
    'Tomato_healthy': {
        'name': 'Healthy Leaf',
        'pathogen': 'No pathogen detected',
        'action': 'Continue regular care and monitoring. Maintain good agricultural practices.'
    }
}

# --- Main Application ---
class TomatoApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Window Setup
        self.title("Tomato Leaf Disease Detection System")
        self.geometry("1200x750")
        self.resizable(True, True)
        self.configure(fg_color=COLOR_BG)

        # Variables
        self.model = None
        self.current_image_path = None
        self.history_data = []  # List of tuples: (datetime, image_path, disease_name, confidence)
        
        # Load Model
        self.load_model()

        # Navigation Container
        self.container = ctk.CTkFrame(self, fg_color="transparent")
        self.container.pack(fill="both", expand=True)

        # Views Dictionary
        self.views = {}
        self.current_view = None

        # Initialize Views
        self.create_views()
        self.show_view("HomePage")

    def load_model(self):
        if not os.path.exists(MODEL_PATH):
            messagebox.showerror("Error", f"Model file '{MODEL_PATH}' not found.")
            return
        try:
            self.model = tf.keras.models.load_model(MODEL_PATH)
            print("Model loaded successfully.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model:\n{e}")

    def create_views(self):
        for V in (HomePage, ScanPage, HistoryPage):
            view_name = V.__name__
            view = V(parent=self.container, controller=self)
            self.views[view_name] = view
            view.grid(row=0, column=0, sticky="nsew")
        
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)

    def show_view(self, view_name, **kwargs):
        view = self.views[view_name]
        view.tkraise()
        self.current_view = view_name
        if hasattr(view, 'on_show'):
            view.on_show(**kwargs)

# --- Home Page ---
class HomePage(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, fg_color=COLOR_BG)
        self.controller = controller
        
        # Main Container
        main_frame = ctk.CTkFrame(self, fg_color="transparent")
        main_frame.place(relx=0.5, rely=0.5, anchor="center")

        # Title
        title = ctk.CTkLabel(
            main_frame,
            text="Tomato Leaf Disease Detection System",
            font=("Roboto", 36, "bold"),
            text_color=COLOR_TEXT
        )
        title.pack(pady=(0, 10))

        # Subtitle
        subtitle = ctk.CTkLabel(
            main_frame,
            text="AI-based plant disease identification for farmers and students",
            font=("Roboto", 16),
            text_color=COLOR_TEXT_LIGHT
        )
        subtitle.pack(pady=(0, 40))

        # Hero Image Placeholder (Circular Frame)
        hero_frame = ctk.CTkFrame(
            main_frame,
            width=300,
            height=300,
            corner_radius=150,
            fg_color=COLOR_WHITE,
            border_width=4,
            border_color=COLOR_PRIMARY
        )
        hero_frame.pack(pady=(0, 40))
        hero_frame.pack_propagate(False)

        # Hero Icon/Text
        hero_label = ctk.CTkLabel(
            hero_frame,
            text="🍅\n\nTomato\nHealth\nAnalyzer",
            font=("Roboto", 24, "bold"),
            text_color=COLOR_PRIMARY,
            justify="center"
        )
        hero_label.place(relx=0.5, rely=0.5, anchor="center")

        # Status Badge
        status_frame = ctk.CTkFrame(main_frame, fg_color=COLOR_WHITE, corner_radius=10)
        status_frame.pack(pady=(0, 40))
        
        status_label = ctk.CTkLabel(
            status_frame,
            text="✓ System Ready",
            font=("Roboto", 14, "bold"),
            text_color=COLOR_SUCCESS
        )
        status_label.pack(padx=20, pady=10)

        # Button Grid
        button_frame = ctk.CTkFrame(main_frame, fg_color="transparent")
        button_frame.pack()

        button_frame.grid_columnconfigure((0, 1), weight=1)

        # Start Scan Button (Primary)
        btn_scan = ctk.CTkButton(
            button_frame,
            text="🔍 Start Scan",
            width=240,
            height=80,
            corner_radius=15,
            fg_color=COLOR_PRIMARY,
            hover_color=COLOR_PRIMARY_DARK,
            text_color="white",
            font=("Roboto", 18, "bold"),
            command=lambda: controller.show_view("ScanPage")
        )
        btn_scan.grid(row=0, column=0, padx=10, pady=10)

        # View History Button
        btn_history = ctk.CTkButton(
            button_frame,
            text="📋 View History",
            width=240,
            height=80,
            corner_radius=15,
            fg_color=COLOR_WHITE,
            hover_color=COLOR_BORDER,
            text_color=COLOR_TEXT,
            font=("Roboto", 18, "bold"),
            border_width=2,
            border_color=COLOR_BORDER,
            command=lambda: controller.show_view("HistoryPage")
        )
        btn_history.grid(row=0, column=1, padx=10, pady=10)

        # Exit Button
        btn_exit = ctk.CTkButton(
            button_frame,
            text="🚪 Exit",
            width=240,
            height=60,
            corner_radius=15,
            fg_color=COLOR_WHITE,
            hover_color=COLOR_BORDER,
            text_color=COLOR_DANGER,
            font=("Roboto", 16, "bold"),
            border_width=2,
            border_color=COLOR_BORDER,
            command=controller.destroy
        )
        btn_exit.grid(row=1, column=0, columnspan=2, padx=10, pady=10)

        # Footer
        footer = ctk.CTkLabel(
            main_frame,
            text="POWERED BY AI & MOBILENETV2",
            font=("Roboto", 12, "bold"),
            text_color=COLOR_TEXT_LIGHT
        )
        footer.pack(pady=(40, 0))

# --- Scan Page ---
class ScanPage(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, fg_color=COLOR_BG)
        self.controller = controller
        
        # Grid Configuration
        self.grid_columnconfigure(0, weight=0)  # Sidebar
        self.grid_columnconfigure(1, weight=1)  # Main content
        self.grid_rowconfigure(0, weight=1)

        # --- Sidebar ---
        self.create_sidebar()

        # --- Main Content ---
        main_content = ctk.CTkFrame(self, fg_color="transparent")
        main_content.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
        
        main_content.grid_columnconfigure(0, weight=1)
        main_content.grid_columnconfigure(1, weight=1)
        main_content.grid_rowconfigure(1, weight=1)

        # Header
        header = ctk.CTkLabel(
            main_content,
            text="Scan Tomato Leaf",
            font=("Roboto", 32, "bold"),
            text_color=COLOR_TEXT
        )
        header.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))

        subtitle = ctk.CTkLabel(
            main_content,
            text="Upload an image to identify health status and diseases instantly.",
            font=("Roboto", 16),
            text_color=COLOR_TEXT_LIGHT
        )
        subtitle.grid(row=0, column=0, columnspan=2, sticky="w", pady=(30, 20))

        # --- Left Column: Upload Section ---
        upload_section = ctk.CTkFrame(main_content, fg_color=COLOR_WHITE, corner_radius=15)
        upload_section.grid(row=1, column=0, sticky="nsew", padx=(0, 10))

        # Upload Area
        self.upload_frame = ctk.CTkFrame(
            upload_section,
            fg_color=COLOR_BG,
            corner_radius=10,
            border_width=3,
            border_color=COLOR_PRIMARY
        )
        self.upload_frame.pack(fill="both", expand=True, padx=20, pady=20)

        # Upload Icon/Text
        self.upload_label = ctk.CTkLabel(
            self.upload_frame,
            text="",
            bg_color="transparent"
        )
        self.upload_label.place(relx=0.5, rely=0.5, anchor="center")

        # Default upload text
        self.upload_text = ctk.CTkLabel(
            self.upload_frame,
            text="📤\n\nUpload Image\n\nDrag and drop or click to browse\n(JPG, PNG up to 10MB)",
            font=("Roboto", 16),
            text_color=COLOR_TEXT_LIGHT,
            justify="center"
        )
        self.upload_text.place(relx=0.5, rely=0.5, anchor="center")

        # Browse Button
        btn_browse = ctk.CTkButton(
            upload_section,
            text="Browse Files",
            width=200,
            height=50,
            corner_radius=10,
            fg_color=COLOR_PRIMARY,
            hover_color=COLOR_PRIMARY_DARK,
            text_color="white",
            font=("Roboto", 16, "bold"),
            command=self.upload_image
        )
        btn_browse.pack(pady=(0, 20))

        # Analyze Button
        self.btn_analyze = ctk.CTkButton(
            upload_section,
            text="🔬 Analyze Image",
            width=200,
            height=60,
            corner_radius=10,
            fg_color=COLOR_SUCCESS,
            hover_color=COLOR_PRIMARY_DARK,
            text_color="white",
            font=("Roboto", 18, "bold"),
            command=self.analyze_image,
            state="disabled"
        )
        self.btn_analyze.pack(pady=(0, 20))

        # --- Right Column: Results Section ---
        self.results_section = ctk.CTkScrollableFrame(
            main_content,
            fg_color=COLOR_WHITE,
            corner_radius=15,
            label_text="Analysis Results",
            label_font=("Roboto", 20, "bold"),
            label_fg_color=COLOR_WHITE,
            label_text_color=COLOR_TEXT
        )
        self.results_section.grid(row=1, column=1, sticky="nsew", padx=(10, 0))

        # Results content (initially hidden)
        self.results_content = ctk.CTkFrame(self.results_section, fg_color="transparent")
        
        # Disease Name
        self.lbl_disease = ctk.CTkLabel(
            self.results_content,
            text="Awaiting Analysis...",
            font=("Roboto", 28, "bold"),
            text_color=COLOR_TEXT,
            wraplength=400,
            justify="left"
        )
        self.lbl_disease.pack(anchor="w", pady=(10, 5))

        # Status Badge
        self.status_badge = ctk.CTkFrame(self.results_content, fg_color=COLOR_SUCCESS, corner_radius=20)
        self.status_label = ctk.CTkLabel(
            self.status_badge,
            text="● HEALTHY",
            font=("Roboto", 14, "bold"),
            text_color="white"
        )
        self.status_label.pack(padx=15, pady=5)

        # Confidence Section
        conf_frame = ctk.CTkFrame(self.results_content, fg_color=COLOR_BG, corner_radius=10)
        conf_frame.pack(fill="x", pady=20)

        ctk.CTkLabel(
            conf_frame,
            text="Confidence Score",
            font=("Roboto", 14),
            text_color=COLOR_TEXT_LIGHT
        ).pack(side="left", padx=15, pady=10)

        self.lbl_confidence = ctk.CTkLabel(
            conf_frame,
            text="0.0%",
            font=("Roboto", 24, "bold"),
            text_color=COLOR_PRIMARY
        )
        self.lbl_confidence.pack(side="right", padx=15, pady=10)

        # Progress Bar
        self.progress_bar = ctk.CTkProgressBar(
            self.results_content,
            height=12,
            progress_color=COLOR_PRIMARY
        )
        self.progress_bar.pack(fill="x", pady=(0, 20))
        self.progress_bar.set(0)

        # Analysis Summary
        summary_label = ctk.CTkLabel(
            self.results_content,
            text="● Analysis Summary",
            font=("Roboto", 16, "bold"),
            text_color=COLOR_PRIMARY
        )
        summary_label.pack(anchor="w", pady=(10, 5))

        self.lbl_summary = ctk.CTkLabel(
            self.results_content,
            text="Upload and analyze an image to see detailed results here.",
            font=("Roboto", 14),
            text_color=COLOR_TEXT,
            wraplength=400,
            justify="left"
        )
        self.lbl_summary.pack(anchor="w", pady=(0, 20))

        # Info Boxes
        self.info_pathogen = self.create_info_box("Pathogen", "N/A")
        self.info_action = self.create_info_box("Recommended Action", "N/A")

        # Action Buttons
        action_frame = ctk.CTkFrame(self.results_content, fg_color="transparent")
        action_frame.pack(fill="x", pady=20)

        self.btn_save = ctk.CTkButton(
            action_frame,
            text="💾 Save Result",
            height=50,
            corner_radius=10,
            fg_color=COLOR_SIDEBAR,
            hover_color=COLOR_TEXT,
            text_color="white",
            font=("Roboto", 16, "bold"),
            command=self.save_result,
            state="disabled"
        )
        self.btn_save.pack(fill="x", pady=5)

        btn_new_scan = ctk.CTkButton(
            action_frame,
            text="🔄 Scan Another",
            height=50,
            corner_radius=10,
            fg_color=COLOR_WHITE,
            hover_color=COLOR_BORDER,
            text_color=COLOR_TEXT,
            font=("Roboto", 16, "bold"),
            border_width=2,
            border_color=COLOR_BORDER,
            command=self.reset_scan
        )
        btn_new_scan.pack(fill="x", pady=5)

    def create_sidebar(self):
        sidebar = ctk.CTkFrame(self, width=200, fg_color=COLOR_SIDEBAR, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)

        # Logo
        logo = ctk.CTkLabel(
            sidebar,
            text="🍅 AgriScan",
            font=("Roboto", 20, "bold"),
            text_color="white"
        )
        logo.pack(pady=(30, 50))

        # Navigation Buttons
        btn_home = ctk.CTkButton(
            sidebar,
            text="🏠 Dashboard",
            width=180,
            height=50,
            corner_radius=10,
            fg_color="transparent",
            hover_color=COLOR_TEXT,
            text_color="white",
            font=("Roboto", 16),
            anchor="w",
            command=lambda: self.controller.show_view("HomePage")
        )
        btn_home.pack(pady=5, padx=10)

        btn_scan = ctk.CTkButton(
            sidebar,
            text="🔍 Scan Leaf",
            width=180,
            height=50,
            corner_radius=10,
            fg_color=COLOR_PRIMARY,
            hover_color=COLOR_PRIMARY_DARK,
            text_color="white",
            font=("Roboto", 16, "bold"),
            anchor="w"
        )
        btn_scan.pack(pady=5, padx=10)

        btn_history = ctk.CTkButton(
            sidebar,
            text="📋 Scan History",
            width=180,
            height=50,
            corner_radius=10,
            fg_color="transparent",
            hover_color=COLOR_TEXT,
            text_color="white",
            font=("Roboto", 16),
            anchor="w",
            command=lambda: self.controller.show_view("HistoryPage")
        )
        btn_history.pack(pady=5, padx=10)

    def create_info_box(self, title, text):
        frame = ctk.CTkFrame(self.results_content, fg_color=COLOR_BG, corner_radius=10)
        frame.pack(fill="x", pady=5)

        ctk.CTkLabel(
            frame,
            text=title,
            font=("Roboto", 14, "bold"),
            text_color=COLOR_PRIMARY
        ).pack(anchor="w", padx=15, pady=(15, 5))

        lbl = ctk.CTkLabel(
            frame,
            text=text,
            font=("Roboto", 14),
            text_color=COLOR_TEXT,
            wraplength=400,
            justify="left"
        )
        lbl.pack(anchor="w", padx=15, pady=(0, 15))
        
        return lbl

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")]
        )
        if file_path:
            self.controller.current_image_path = file_path
            self.display_image(file_path)
            self.btn_analyze.configure(state="normal")
            self.upload_text.configure(text="")

    def display_image(self, file_path):
        try:
            img = Image.open(file_path)
            
            # Resize for display
            max_size = 400
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            
            # Create CTkImage
            self.tk_image = ctk.CTkImage(
                light_image=img,
                dark_image=img,
                size=(img.width, img.height)
            )
            self.upload_label.configure(image=self.tk_image)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display image:\n{e}")

    def analyze_image(self):
        if not self.controller.current_image_path:
            messagebox.showwarning("Warning", "Please upload an image first!")
            return
            
        if not self.controller.model:
            messagebox.showerror("Error", "Model not loaded!")
            return

        try:
            # Show results section
            self.results_content.pack(fill="both", expand=True, padx=20, pady=20)
            
            # Inference
            img = Image.open(self.controller.current_image_path).convert('RGB')
            img = img.resize(IMG_SIZE)
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            predictions = self.controller.model.predict(img_array)
            idx = np.argmax(predictions[0])
            conf = np.max(predictions[0]) * 100
            
            raw_label = CLASS_NAMES[idx]
            info = DISEASE_INFO.get(raw_label, {
                'name': raw_label,
                'pathogen': 'Unknown',
                'action': 'Consult an expert.'
            })

            # Update UI
            self.lbl_disease.configure(text=info['name'])
            self.lbl_confidence.configure(text=f"{conf:.1f}%")
            self.progress_bar.set(conf / 100)
            
            # Update status badge
            if "Healthy" in info['name'] or "healthy" in info['name']:
                self.status_badge.configure(fg_color=COLOR_SUCCESS)
                self.status_label.configure(text="● HEALTHY")
                self.lbl_confidence.configure(text_color=COLOR_SUCCESS)
                self.progress_bar.configure(progress_color=COLOR_SUCCESS)
                summary = "The AI has detected no visible signs of disease. The leaf appears healthy."
            else:
                self.status_badge.configure(fg_color=COLOR_DANGER)
                self.status_label.configure(text="● DISEASED")
                self.lbl_confidence.configure(text_color=COLOR_DANGER)
                self.progress_bar.configure(progress_color=COLOR_DANGER)
                summary = f"Disease detected: {info['name']}. Please review the recommended actions below."
            
            self.status_badge.pack(anchor="w", pady=(5, 20))
            self.lbl_summary.configure(text=summary)
            
            self.info_pathogen.configure(text=info['pathogen'])
            self.info_action.configure(text=info['action'])
            
            # Enable save button
            self.btn_save.configure(state="normal")
            
            # Store current result for saving
            self.current_result = {
                'datetime': datetime.now(),
                'image_path': self.controller.current_image_path,
                'disease': info['name'],
                'confidence': conf
            }

        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed:\n{e}")

    def save_result(self):
        if hasattr(self, 'current_result'):
            self.controller.history_data.append((
                self.current_result['datetime'],
                self.current_result['image_path'],
                self.current_result['disease'],
                self.current_result['confidence']
            ))
            messagebox.showinfo("Success", "Result saved to history!")
            self.btn_save.configure(state="disabled")

    def reset_scan(self):
        self.controller.current_image_path = None
        self.upload_label.configure(image="")
        self.upload_text.configure(
            text="📤\n\nUpload Image\n\nDrag and drop or click to browse\n(JPG, PNG up to 10MB)"
        )
        self.btn_analyze.configure(state="disabled")
        self.btn_save.configure(state="disabled")
        self.results_content.pack_forget()

    def on_show(self):
        # Reset if needed
        pass

# --- History Page ---
class HistoryPage(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, fg_color=COLOR_BG)
        self.controller = controller
        
        # Grid Configuration
        self.grid_columnconfigure(0, weight=0)  # Sidebar
        self.grid_columnconfigure(1, weight=1)  # Main content
        self.grid_rowconfigure(0, weight=1)

        # --- Sidebar ---
        self.create_sidebar()

        # --- Main Content ---
        main_content = ctk.CTkFrame(self, fg_color="transparent")
        main_content.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
        
        main_content.grid_rowconfigure(1, weight=1)
        main_content.grid_columnconfigure(0, weight=1)

        # Header
        header_frame = ctk.CTkFrame(main_content, fg_color="transparent")
        header_frame.grid(row=0, column=0, sticky="ew", pady=(0, 20))
        header_frame.grid_columnconfigure(0, weight=1)

        header = ctk.CTkLabel(
            header_frame,
            text="Scan History",
            font=("Roboto", 32, "bold"),
            text_color=COLOR_TEXT
        )
        header.grid(row=0, column=0, sticky="w")

        btn_clear = ctk.CTkButton(
            header_frame,
            text="🗑️ Clear History",
            width=150,
            height=40,
            corner_radius=10,
            fg_color=COLOR_DANGER,
            hover_color="#C0392B",
            text_color="white",
            font=("Roboto", 14, "bold"),
            command=self.clear_history
        )
        btn_clear.grid(row=0, column=1, sticky="e", padx=10)

        # History Table Container
        self.table_container = ctk.CTkScrollableFrame(
            main_content,
            fg_color=COLOR_WHITE,
            corner_radius=15
        )
        self.table_container.grid(row=1, column=0, sticky="nsew")

    def create_sidebar(self):
        sidebar = ctk.CTkFrame(self, width=200, fg_color=COLOR_SIDEBAR, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)

        # Logo
        logo = ctk.CTkLabel(
            sidebar,
            text="🍅 AgriScan",
            font=("Roboto", 20, "bold"),
            text_color="white"
        )
        logo.pack(pady=(30, 50))

        # Navigation Buttons
        btn_home = ctk.CTkButton(
            sidebar,
            text="🏠 Dashboard",
            width=180,
            height=50,
            corner_radius=10,
            fg_color="transparent",
            hover_color=COLOR_TEXT,
            text_color="white",
            font=("Roboto", 16),
            anchor="w",
            command=lambda: self.controller.show_view("HomePage")
        )
        btn_home.pack(pady=5, padx=10)

        btn_scan = ctk.CTkButton(
            sidebar,
            text="🔍 Scan Leaf",
            width=180,
            height=50,
            corner_radius=10,
            fg_color="transparent",
            hover_color=COLOR_TEXT,
            text_color="white",
            font=("Roboto", 16),
            anchor="w",
            command=lambda: self.controller.show_view("ScanPage")
        )
        btn_scan.pack(pady=5, padx=10)

        btn_history = ctk.CTkButton(
            sidebar,
            text="📋 Scan History",
            width=180,
            height=50,
            corner_radius=10,
            fg_color=COLOR_PRIMARY,
            hover_color=COLOR_PRIMARY_DARK,
            text_color="white",
            font=("Roboto", 16, "bold"),
            anchor="w"
        )
        btn_history.pack(pady=5, padx=10)

    def on_show(self):
        # Clear existing content
        for widget in self.table_container.winfo_children():
            widget.destroy()

        if not self.controller.history_data:
            # Empty state
            empty_label = ctk.CTkLabel(
                self.table_container,
                text="📭\n\nNo scan history yet\n\nStart scanning to see your results here",
                font=("Roboto", 18),
                text_color=COLOR_TEXT_LIGHT,
                justify="center"
            )
            empty_label.pack(expand=True, pady=100)
        else:
            # Table Header
            header_frame = ctk.CTkFrame(self.table_container, fg_color=COLOR_PRIMARY, corner_radius=10)
            header_frame.pack(fill="x", padx=10, pady=(10, 5))

            headers = ["Date & Time", "Image", "Disease Result", "Confidence", "Actions"]
            weights = [2, 1, 2, 1, 1]
            
            for i, (header, weight) in enumerate(zip(headers, weights)):
                header_frame.grid_columnconfigure(i, weight=weight)
                lbl = ctk.CTkLabel(
                    header_frame,
                    text=header,
                    font=("Roboto", 14, "bold"),
                    text_color="white"
                )
                lbl.grid(row=0, column=i, padx=10, pady=10, sticky="w")

            # Table Rows
            for idx, (dt, img_path, disease, conf) in enumerate(reversed(self.controller.history_data)):
                row_frame = ctk.CTkFrame(
                    self.table_container,
                    fg_color=COLOR_BG if idx % 2 == 0 else COLOR_WHITE,
                    corner_radius=5
                )
                row_frame.pack(fill="x", padx=10, pady=2)

                for i in range(5):
                    row_frame.grid_columnconfigure(i, weight=weights[i])

                # Date & Time
                dt_str = dt.strftime("%Y-%m-%d %H:%M:%S")
                ctk.CTkLabel(
                    row_frame,
                    text=dt_str,
                    font=("Roboto", 12),
                    text_color=COLOR_TEXT
                ).grid(row=0, column=0, padx=10, pady=10, sticky="w")

                # Image Name
                img_name = os.path.basename(img_path)
                ctk.CTkLabel(
                    row_frame,
                    text=img_name[:20] + "..." if len(img_name) > 20 else img_name,
                    font=("Roboto", 12),
                    text_color=COLOR_TEXT
                ).grid(row=0, column=1, padx=10, pady=10, sticky="w")

                # Disease
                ctk.CTkLabel(
                    row_frame,
                    text=disease,
                    font=("Roboto", 12, "bold"),
                    text_color=COLOR_SUCCESS if "Healthy" in disease else COLOR_DANGER
                ).grid(row=0, column=2, padx=10, pady=10, sticky="w")

                # Confidence
                ctk.CTkLabel(
                    row_frame,
                    text=f"{conf:.1f}%",
                    font=("Roboto", 12),
                    text_color=COLOR_TEXT
                ).grid(row=0, column=3, padx=10, pady=10, sticky="w")

                # Actions
                btn_delete = ctk.CTkButton(
                    row_frame,
                    text="Delete",
                    width=80,
                    height=30,
                    corner_radius=5,
                    fg_color=COLOR_DANGER,
                    hover_color="#C0392B",
                    text_color="white",
                    font=("Roboto", 12),
                    command=lambda i=len(self.controller.history_data)-1-idx: self.delete_record(i)
                )
                btn_delete.grid(row=0, column=4, padx=10, pady=10)

    def delete_record(self, index):
        if messagebox.askyesno("Confirm", "Delete this record?"):
            self.controller.history_data.pop(index)
            self.on_show()

    def clear_history(self):
        if messagebox.askyesno("Confirm", "Clear all history?"):
            self.controller.history_data.clear()
            self.on_show()

# --- Run Application ---
if __name__ == "__main__":
    app = TomatoApp()
    app.mainloop()
