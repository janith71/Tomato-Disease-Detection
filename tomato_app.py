import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox
import tensorflow as tf
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFilter
import os
from datetime import datetime

# --- Constants & Configuration ---
MODEL_PATH = "tomato_cnn_model.h5"
IMG_SIZE = (224, 224)

# Light Theme Settings
ctk.set_appearance_mode("Light")
ctk.set_default_color_theme("green")

# Exact Colors from Design
COLOR_BG = "#EFF3F0"           # Light mint background
COLOR_WHITE = "#FFFFFF"         # Pure white
COLOR_PRIMARY = "#00D563"       # Bright green (main CTA)
COLOR_PRIMARY_DARK = "#00B852"  # Darker green
COLOR_SUCCESS = "#1E8449"       # Success
COLOR_TEXT = "#1A1A1A"          # Almost black
COLOR_TEXT_LIGHT = "#6B7280"    # Gray text
COLOR_BORDER = "#D1D5DB"        # Light border
COLOR_DANGER = "#EF4444"        # Red
COLOR_SIDEBAR = "#1F2937"       # Dark sidebar
COLOR_CARD_BG = "#F9FAFB"       # Card background

# Class Names
CLASS_NAMES = [
    'Tomato_Bacterial_spot', 'Tomato_Early_blight', 'Tomato_Late_blight',
    'Tomato_Leaf_Mold', 'Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot', 'Tomato__Tomato_YellowLeaf__Curl_Virus',
    'Tomato__Tomato_mosaic_virus', 'Tomato_healthy'
]

# Disease Info
DISEASE_INFO = {
    'Tomato_Bacterial_spot': {'name': 'Bacterial Spot', 'pathogen': 'Xanthomonas campestris', 'action': 'Apply copper-based sprays. Remove infected debris.'},
    'Tomato_Early_blight': {'name': 'Early Blight', 'pathogen': 'Alternaria solani', 'action': 'Apply fungicides. Mulch to prevent soil splash.'},
    'Tomato_Late_blight': {'name': 'Late Blight', 'pathogen': 'Phytophthora infestans', 'action': 'Use fungicides. Destroy infected plants immediately.'},
    'Tomato_Leaf_Mold': {'name': 'Leaf Mold', 'pathogen': 'Passalora fulva', 'action': 'Improve air circulation. Reduce humidity.'},
    'Tomato_Septoria_leaf_spot': {'name': 'Septoria Leaf Spot', 'pathogen': 'Septoria lycopersici', 'action': 'Remove infected leaves. Apply fungicides.'},
    'Tomato_Spider_mites_Two_spotted_spider_mite': {'name': 'Spider Mites', 'pathogen': 'Tetranychus urticae', 'action': 'Spray with water. Use insecticidal soap.'},
    'Tomato__Target_Spot': {'name': 'Target Spot', 'pathogen': 'Corynespora cassiicola', 'action': 'Apply fungicides. Improve air circulation.'},
    'Tomato__Tomato_YellowLeaf__Curl_Virus': {'name': 'Yellow Leaf Curl Virus', 'pathogen': 'Begomovirus', 'action': 'Control whitefly vectors. Remove infected plants.'},
    'Tomato__Tomato_mosaic_virus': {'name': 'Tomato Mosaic Virus', 'pathogen': 'Tobamovirus', 'action': 'Remove infected plants. Disinfect tools.'},
    'Tomato_healthy': {'name': 'Tomato Healthy Leaf', 'pathogen': 'No pathogen detected', 'action': 'Continue regular care and monitoring.'}
}

# --- Main Application ---
class TomatoApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Tomato Leaf Disease Detection")
        self.geometry("1100x750")
        self.resizable(True, True)
        self.configure(fg_color=COLOR_BG)

        self.model = None
        self.current_image_path = None
        self.history_data = []
        
        self.load_model()

        self.container = ctk.CTkFrame(self, fg_color="transparent")
        self.container.pack(fill="both", expand=True)

        self.views = {}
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
            view = V(parent=self.container, controller=self)
            self.views[V.__name__] = view
            view.grid(row=0, column=0, sticky="nsew")
        
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)

    def show_view(self, view_name, **kwargs):
        view = self.views[view_name]
        view.tkraise()
        if hasattr(view, 'on_show'):
            view.on_show(**kwargs)

# --- Home Page (Exact Match to Screenshot 1) ---
class HomePage(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, fg_color="transparent")
        self.controller = controller
        
        # Background Image (Full Screen for Dashboard)
        self.bg_label = ctk.CTkLabel(self, text="", fg_color="transparent")
        self.bg_label.place(x=0, y=0, relwidth=1, relheight=1)
        
        # Load background
        script_dir = os.path.dirname(os.path.abspath(__file__))
        bg_path = os.path.join(script_dir, "background.png")
        if os.path.exists(bg_path):
            try:
                bg_img = Image.open(bg_path)
                bg_ctk = ctk.CTkImage(light_image=bg_img, dark_image=bg_img, size=(1100, 750))
                self.bg_label.configure(image=bg_ctk)
                self.bg_label.image = bg_ctk
            except Exception as e:
                print(f"Error loading background: {e}")
        
        # Center container (on top of background)
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.place(relx=0.5, rely=0.5, anchor="center")

        # Single Start Button (Large and Prominent)
        btn_start = ctk.CTkButton(
            main,
            text="Start Scanning",
            width=350,
            height=75,
            corner_radius=38,
            fg_color=COLOR_PRIMARY,
            hover_color=COLOR_PRIMARY_DARK,
            text_color="white",
            font=("Inter", 24, "bold"),
            command=lambda: controller.show_view("ScanPage")
        )
        btn_start.pack()

# --- Scan Page (Exact Match to Screenshot 2) ---
class ScanPage(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, fg_color=COLOR_BG)
        self.controller = controller
        
        # Grid layout
        self.grid_columnconfigure(0, weight=0)  # Sidebar
        self.grid_columnconfigure(1, weight=1)  # Content
        self.grid_rowconfigure(0, weight=1)

        # Sidebar
        self.create_sidebar()

        # Main content
        content = ctk.CTkFrame(self, fg_color="transparent")
        content.grid(row=0, column=1, sticky="nsew", padx=30, pady=30)
        
        content.grid_columnconfigure(0, weight=1)
        content.grid_columnconfigure(1, weight=1)
        content.grid_rowconfigure(1, weight=1)

        # Header with user profile
        header = ctk.CTkFrame(content, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 20))
        header.grid_columnconfigure(0, weight=1)

        header_left = ctk.CTkFrame(header, fg_color="transparent")
        header_left.grid(row=0, column=0, sticky="w")
        
        ctk.CTkLabel(
            header_left,
            text="Scan Tomato Leaf",
            font=("Inter", 28, "bold"),
            text_color=COLOR_TEXT
        ).pack(anchor="w")
        
        ctk.CTkLabel(
            header_left,
            text="Upload an image to identify health status and diseases instantly.",
            font=("Inter", 14),
            text_color=COLOR_TEXT_LIGHT
        ).pack(anchor="w")

        # Left: Upload Section
        upload_section = ctk.CTkFrame(content, fg_color="transparent", corner_radius=20)
        upload_section.grid(row=1, column=0, sticky="nsew", padx=(0, 15))
        
        # Upload zone
        self.upload_zone = ctk.CTkFrame(
            upload_section,
            fg_color=COLOR_WHITE,
            corner_radius=15,
            border_width=3,
            border_color=COLOR_PRIMARY
        )
        self.upload_zone.pack(fill="both", expand=True, padx=20, pady=20)

        # Upload icon and label
        self.upload_content = ctk.CTkFrame(self.upload_zone, fg_color="transparent")
        self.upload_content.place(relx=0.5, rely=0.5, anchor="center")
        
        # Upload icon (image with arrow)
        upload_icon = ctk.CTkFrame(self.upload_content, width=80, height=80, corner_radius=40, fg_color=COLOR_PRIMARY)
        upload_icon.pack()
        upload_icon.pack_propagate(False)
        ctk.CTkLabel(upload_icon, text="📁", font=("Arial", 40)).place(relx=0.5, rely=0.5, anchor="center")
        
        self.upload_text = ctk.CTkLabel(
            self.upload_content,
            text="Upload Image\n\nDrag and drop or click to browse\n(JPG, PNG up to 10MB)",
            font=("Inter", 14),
            text_color=COLOR_TEXT_LIGHT,
            justify="center"
        )
        self.upload_text.pack(pady=(15, 0))

        # Image label for preview
        self.img_label = ctk.CTkLabel(self.upload_zone, text="")
        
        # Preview label
        self.preview_label = ctk.CTkLabel(
            upload_section,
            text="PREVIEW",
            font=("Inter", 11, "bold"),
            text_color=COLOR_TEXT_LIGHT
        )

        # Browse button
        btn_browse = ctk.CTkButton(
            upload_section,
            text="Browse Files",
            width=200,
            height=50,
            corner_radius=12,
            fg_color=COLOR_PRIMARY,
            hover_color=COLOR_PRIMARY_DARK,
            text_color="white",
            font=("Inter", 15, "bold"),
            command=self.upload_image
        )
        btn_browse.pack(pady=(10, 15))

        # Analyze button
        self.btn_analyze = ctk.CTkButton(
            upload_section,
            text="🔬 Analyze Image",
            width=200,
            height=55,
            corner_radius=12,
            fg_color=COLOR_PRIMARY,
            hover_color=COLOR_PRIMARY_DARK,
            text_color="white",
            font=("Inter", 16, "bold"),
            command=self.analyze_image,
            state="disabled"
        )
        self.btn_analyze.pack(pady=(0, 20))

        # Right: Results Section (hidden initially)
        self.results_scroll = ctk.CTkScrollableFrame(
            content,
            fg_color="transparent",
            corner_radius=20
        )
        # Don't grid it initially - will be shown after analysis

        # Results header
        ctk.CTkLabel(
            self.results_scroll,
            text="Analysis Results",
            font=("Inter", 22, "bold"),
            text_color=COLOR_TEXT
        ).pack(anchor="w", padx=25, pady=(25, 10))

        # Predicted Health State
        ctk.CTkLabel(
            self.results_scroll,
            text="Predicted Health State",
            font=("Inter", 12),
            text_color=COLOR_TEXT_LIGHT
        ).pack(anchor="w", padx=25, pady=(10, 5))

        self.lbl_disease = ctk.CTkLabel(
            self.results_scroll,
            text="Tomato Healthy Leaf",
            font=("Inter", 26, "bold"),
            text_color=COLOR_TEXT,
            wraplength=400,
            justify="left"
        )
        self.lbl_disease.pack(anchor="w", padx=25, pady=(0, 15))

        # Status badge
        self.status_frame = ctk.CTkFrame(self.results_scroll, fg_color=COLOR_SUCCESS, corner_radius=20)
        self.status_frame.pack(anchor="w", padx=25, pady=(0, 20))
        
        self.status_label = ctk.CTkLabel(
            self.status_frame,
            text="● HEALTHY",
            font=("Inter", 13, "bold"),
            text_color="white"
        )
        self.status_label.pack(padx=18, pady=6)

        # Confidence Score
        conf_card = ctk.CTkFrame(self.results_scroll, fg_color=COLOR_CARD_BG, corner_radius=12)
        conf_card.pack(fill="x", padx=25, pady=(0, 15))
        
        conf_inner = ctk.CTkFrame(conf_card, fg_color="transparent")
        conf_inner.pack(fill="x", padx=20, pady=15)
        
        ctk.CTkLabel(
            conf_inner,
            text="Confidence Score",
            font=("Inter", 13),
            text_color=COLOR_TEXT_LIGHT
        ).pack(side="left")
        
        self.lbl_confidence = ctk.CTkLabel(
            conf_inner,
            text="96.45%",
            font=("Inter", 22, "bold"),
            text_color=COLOR_PRIMARY
        )
        self.lbl_confidence.pack(side="right")

        # Progress bar
        self.progress = ctk.CTkProgressBar(
            self.results_scroll,
            height=10,
            progress_color=COLOR_PRIMARY
        )
        self.progress.pack(fill="x", padx=25, pady=(0, 20))
        self.progress.set(0.96)

        # Analysis Summary
        summary_header = ctk.CTkFrame(self.results_scroll, fg_color="transparent")
        summary_header.pack(fill="x", padx=25, pady=(10, 5))
        
        ctk.CTkLabel(
            summary_header,
            text="● Analysis Summary",
            font=("Inter", 15, "bold"),
            text_color=COLOR_PRIMARY
        ).pack(side="left")

        self.lbl_summary = ctk.CTkLabel(
            self.results_scroll,
            text="The AI has detected no visible signs of Early Blight, Late Blight, or Bacterial Spot. The leaf chlorophyll density appears optimal. Continue regular irrigation and monitoring.",
            font=("Inter", 13),
            text_color=COLOR_TEXT,
            wraplength=450,
            justify="left"
        )
        self.lbl_summary.pack(anchor="w", padx=25, pady=(0, 20))

        # Info boxes
        self.info_pathogen = self.create_info_box(self.results_scroll, "Pathogen", "No pathogen detected")
        self.info_action = self.create_info_box(self.results_scroll, "Recommended Action", "Continue regular care")

        # Action buttons
        self.btn_save = ctk.CTkButton(
            self.results_scroll,
            text="💾 Save Result to History",
            height=50,
            corner_radius=12,
            fg_color=COLOR_SIDEBAR,
            hover_color="#374151",
            text_color="white",
            font=("Inter", 15, "bold"),
            command=self.save_result,
            state="disabled"
        )
        self.btn_save.pack(fill="x", padx=25, pady=(10, 8))

        btn_new = ctk.CTkButton(
            self.results_scroll,
            text="🔄 Scan Another",
            height=45,
            corner_radius=12,
            fg_color=COLOR_WHITE,
            hover_color=COLOR_CARD_BG,
            text_color=COLOR_TEXT,
            font=("Inter", 14, "bold"),
            border_width=2,
            border_color=COLOR_BORDER,
            command=self.reset_scan
        )
        btn_new.pack(fill="x", padx=25, pady=(0, 8))

        btn_home = ctk.CTkButton(
            self.results_scroll,
            text="🏠 Back to Home",
            height=45,
            corner_radius=12,
            fg_color=COLOR_WHITE,
            hover_color=COLOR_CARD_BG,
            text_color=COLOR_TEXT,
            font=("Inter", 14, "bold"),
            border_width=2,
            border_color=COLOR_BORDER,
            command=lambda: controller.show_view("HomePage")
        )
        btn_home.pack(fill="x", padx=25, pady=(0, 20))

        # Tips at bottom
        tips_frame = ctk.CTkFrame(self.results_scroll, fg_color=COLOR_CARD_BG, corner_radius=12)
        tips_frame.pack(fill="x", padx=25, pady=(10, 25))
        
        tips = [
            ("💡", "Lighting Tip", "For best results, take photos in indirect natural daylight to avoid harsh shadows."),
            ("🎯", "Focus Help", "Ensure the leaf is flat and fills at least 70% of the camera frame."),
            ("🍃", "Multiple Leaves", "Found a spot? Scan multiple leaves from the same plant to confirm the diagnosis.")
        ]
        
        for icon, title, desc in tips:
            tip = ctk.CTkFrame(tips_frame, fg_color="transparent")
            tip.pack(fill="x", padx=15, pady=10)
            
            ctk.CTkLabel(tip, text=icon, font=("Arial", 20)).pack(side="left", padx=(0, 10))
            
            tip_text = ctk.CTkFrame(tip, fg_color="transparent")
            tip_text.pack(side="left", fill="x", expand=True)
            
            ctk.CTkLabel(tip_text, text=title, font=("Inter", 12, "bold"), text_color=COLOR_TEXT).pack(anchor="w")
            ctk.CTkLabel(tip_text, text=desc, font=("Inter", 11), text_color=COLOR_TEXT_LIGHT, wraplength=350, justify="left").pack(anchor="w")

    def create_sidebar(self):
        sidebar = ctk.CTkFrame(self, width=200, fg_color=COLOR_SIDEBAR, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)

        # Logo
        logo_path = "logo.png"
        if os.path.exists(logo_path):
            try:
                logo_img = Image.open(logo_path)
                logo_ctk = ctk.CTkImage(light_image=logo_img, dark_image=logo_img, size=(160, 100))
                logo_label = ctk.CTkLabel(sidebar, image=logo_ctk, text="")
                logo_label.pack(pady=(20, 30))
                logo_label.image = logo_ctk
            except Exception as e:
                print(f"Error loading logo: {e}")
                # Fallback to emoji
                logo_frame = ctk.CTkFrame(sidebar, fg_color=COLOR_PRIMARY, width=40, height=40, corner_radius=10)
                logo_frame.pack(pady=(30, 10))
                logo_frame.pack_propagate(False)
                ctk.CTkLabel(logo_frame, text="🍅", font=("Arial", 24)).place(relx=0.5, rely=0.5, anchor="center")
                ctk.CTkLabel(sidebar, text="AgriScan", font=("Inter", 18, "bold"), text_color="white").pack(pady=(0, 40))
        else:
            # Fallback to emoji if logo not found
            logo_frame = ctk.CTkFrame(sidebar, fg_color=COLOR_PRIMARY, width=40, height=40, corner_radius=10)
            logo_frame.pack(pady=(30, 10))
            logo_frame.pack_propagate(False)
            ctk.CTkLabel(logo_frame, text="🍅", font=("Arial", 24)).place(relx=0.5, rely=0.5, anchor="center")
            ctk.CTkLabel(sidebar, text="AgriScan", font=("Inter", 18, "bold"), text_color="white").pack(pady=(0, 40))

        # Nav buttons
        for text, icon, active, cmd in [
            ("Dashboard", "🏠", False, lambda: self.controller.show_view("HomePage")),
            ("Scan Leaf", "🔍", True, None),
            ("Scan History", "📋", False, lambda: self.controller.show_view("HistoryPage")),
            ("Learning Hub", "📚", False, None)
        ]:
            btn = ctk.CTkButton(
                sidebar,
                text=f"{icon}  {text}",
                width=180,
                height=48,
                corner_radius=10,
                fg_color=COLOR_PRIMARY if active else "transparent",
                hover_color=COLOR_PRIMARY_DARK if active else "#374151",
                text_color="white",
                font=("Inter", 14, "bold" if active else "normal"),
                anchor="w",
                command=cmd
            )
            btn.pack(pady=4, padx=10)

        # Settings at bottom
        ctk.CTkFrame(sidebar, height=1, fg_color="#374151").pack(side="bottom", fill="x", pady=(0, 20))
        
        btn_settings = ctk.CTkButton(
            sidebar,
            text="⚙️  Settings",
            width=180,
            height=48,
            corner_radius=10,
            fg_color="transparent",
            hover_color="#374151",
            text_color="white",
            font=("Inter", 14),
            anchor="w"
        )
        btn_settings.pack(side="bottom", pady=4, padx=10)

    def create_info_box(self, parent, title, text):
        frame = ctk.CTkFrame(parent, fg_color=COLOR_SIDEBAR, corner_radius=12)
        frame.pack(fill="x", padx=25, pady=6)
        
        ctk.CTkLabel(
            frame,
            text=title,
            font=("Inter", 13, "bold"),
            text_color=COLOR_PRIMARY
        ).pack(anchor="w", padx=18, pady=(15, 5))
        
        lbl = ctk.CTkLabel(
            frame,
            text=text,
            font=("Inter", 13),
            text_color="#D1D5DB",
            wraplength=450,
            justify="left"
        )
        lbl.pack(anchor="w", padx=18, pady=(0, 15))
        
        return lbl

    def upload_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
        if file_path:
            self.controller.current_image_path = file_path
            self.display_image(file_path)
            self.btn_analyze.configure(state="normal")

    def display_image(self, file_path):
        try:
            img = Image.open(file_path)
            
            # Hide upload content, show preview label
            self.upload_content.place_forget()
            self.preview_label.pack(anchor="w", padx=25, pady=(0, 5))
            
            # Resize for display
            max_size = 350
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            
            self.tk_image = ctk.CTkImage(light_image=img, dark_image=img, size=(img.width, img.height))
            self.img_label.configure(image=self.tk_image)
            self.img_label.place(relx=0.5, rely=0.5, anchor="center")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display image:\n{e}")

    def analyze_image(self):
        if not self.controller.current_image_path or not self.controller.model:
            return

        try:
            img = Image.open(self.controller.current_image_path).convert('RGB')
            img_resized = img.resize(IMG_SIZE)
            img_array = np.array(img_resized) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            predictions = self.controller.model.predict(img_array)
            idx = np.argmax(predictions[0])
            conf = np.max(predictions[0]) * 100
            
            raw_label = CLASS_NAMES[idx]
            info = DISEASE_INFO.get(raw_label, {'name': raw_label, 'pathogen': 'Unknown', 'action': 'Consult expert.'})

            # Show results panel
            self.results_scroll.grid(row=1, column=1, sticky="nsew", padx=(15, 0))
            
            # Update UI
            self.lbl_disease.configure(text=info['name'])
            self.lbl_confidence.configure(text=f"{conf:.2f}%")
            self.progress.set(conf / 100)
            
            if "Healthy" in info['name'] or "healthy" in info['name']:
                self.status_frame.configure(fg_color=COLOR_SUCCESS)
                self.status_label.configure(text="● HEALTHY")
                self.lbl_confidence.configure(text_color=COLOR_SUCCESS)
                self.progress.configure(progress_color=COLOR_SUCCESS)
                summary = "The AI has detected no visible signs of disease. The leaf appears healthy."
            else:
                self.status_frame.configure(fg_color=COLOR_DANGER)
                self.status_label.configure(text="● DISEASED")
                self.lbl_confidence.configure(text_color=COLOR_DANGER)
                self.progress.configure(progress_color=COLOR_DANGER)
                summary = f"Disease detected: {info['name']}. Please review recommended actions."
            
            self.lbl_summary.configure(text=summary)
            self.info_pathogen.configure(text=info['pathogen'])
            self.info_action.configure(text=info['action'])
            
            self.btn_save.configure(state="normal")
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
        self.img_label.place_forget()
        self.preview_label.pack_forget()
        self.upload_content.place(relx=0.5, rely=0.5, anchor="center")
        self.btn_analyze.configure(state="disabled")
        self.btn_save.configure(state="disabled")
        
        # Hide results panel
        self.results_scroll.grid_forget()

    def on_show(self):
        pass

# --- History Page ---
class HistoryPage(ctk.CTkFrame):
    def __init__(self, parent, controller):
        super().__init__(parent, fg_color=COLOR_BG)
        self.controller = controller
        
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.create_sidebar()

        content = ctk.CTkFrame(self, fg_color="transparent")
        content.grid(row=0, column=1, sticky="nsew", padx=30, pady=30)
        
        content.grid_rowconfigure(1, weight=1)
        content.grid_columnconfigure(0, weight=1)

        # Header
        header = ctk.CTkFrame(content, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 20))
        header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            header,
            text="Scan History",
            font=("Inter", 28, "bold"),
            text_color=COLOR_TEXT
        ).grid(row=0, column=0, sticky="w")

        btn_clear = ctk.CTkButton(
            header,
            text="🗑️ Clear History",
            width=140,
            height=42,
            corner_radius=12,
            fg_color=COLOR_DANGER,
            hover_color="#DC2626",
            text_color="white",
            font=("Inter", 14, "bold"),
            command=self.clear_history
        )
        btn_clear.grid(row=0, column=1, sticky="e")

        # Table
        self.table_container = ctk.CTkScrollableFrame(content, fg_color=COLOR_WHITE, corner_radius=20)
        self.table_container.grid(row=1, column=0, sticky="nsew")

    def create_sidebar(self):
        sidebar = ctk.CTkFrame(self, width=200, fg_color=COLOR_SIDEBAR, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)

        # Logo
        logo_path = "logo.png"
        if os.path.exists(logo_path):
            try:
                logo_img = Image.open(logo_path)
                logo_ctk = ctk.CTkImage(light_image=logo_img, dark_image=logo_img, size=(160, 100))
                logo_label = ctk.CTkLabel(sidebar, image=logo_ctk, text="")
                logo_label.pack(pady=(20, 30))
                logo_label.image = logo_ctk
            except Exception as e:
                print(f"Error loading logo: {e}")
                logo_frame = ctk.CTkFrame(sidebar, fg_color=COLOR_PRIMARY, width=40, height=40, corner_radius=10)
                logo_frame.pack(pady=(30, 10))
                logo_frame.pack_propagate(False)
                ctk.CTkLabel(logo_frame, text="🍅", font=("Arial", 24)).place(relx=0.5, rely=0.5, anchor="center")
                ctk.CTkLabel(sidebar, text="AgriScan", font=("Inter", 18, "bold"), text_color="white").pack(pady=(0, 40))
        else:
            logo_frame = ctk.CTkFrame(sidebar, fg_color=COLOR_PRIMARY, width=40, height=40, corner_radius=10)
            logo_frame.pack(pady=(30, 10))
            logo_frame.pack_propagate(False)
            ctk.CTkLabel(logo_frame, text="🍅", font=("Arial", 24)).place(relx=0.5, rely=0.5, anchor="center")
            ctk.CTkLabel(sidebar, text="AgriScan", font=("Inter", 18, "bold"), text_color="white").pack(pady=(0, 40))

        for text, icon, active, cmd in [
            ("Dashboard", "🏠", False, lambda: self.controller.show_view("HomePage")),
            ("Scan Leaf", "🔍", False, lambda: self.controller.show_view("ScanPage")),
            ("Scan History", "📋", True, None),
            ("Learning Hub", "📚", False, None)
        ]:
            btn = ctk.CTkButton(
                sidebar,
                text=f"{icon}  {text}",
                width=180,
                height=48,
                corner_radius=10,
                fg_color=COLOR_PRIMARY if active else "transparent",
                hover_color=COLOR_PRIMARY_DARK if active else "#374151",
                text_color="white",
                font=("Inter", 14, "bold" if active else "normal"),
                anchor="w",
                command=cmd
            )
            btn.pack(pady=4, padx=10)

    def on_show(self):
        for widget in self.table_container.winfo_children():
            widget.destroy()

        if not self.controller.history_data:
            ctk.CTkLabel(
                self.table_container,
                text="📭\n\nNo scan history yet\n\nStart scanning to see your results here",
                font=("Inter", 18),
                text_color=COLOR_TEXT_LIGHT,
                justify="center"
            ).pack(expand=True, pady=100)
        else:
            # Header
            header = ctk.CTkFrame(self.table_container, fg_color=COLOR_PRIMARY, corner_radius=12)
            header.pack(fill="x", padx=15, pady=(15, 8))

            headers = ["Date & Time", "Image", "Disease Result", "Confidence", "Actions"]
            weights = [2, 1, 2, 1, 1]
            
            for i, (h, w) in enumerate(zip(headers, weights)):
                header.grid_columnconfigure(i, weight=w)
                ctk.CTkLabel(header, text=h, font=("Inter", 13, "bold"), text_color="white").grid(row=0, column=i, padx=12, pady=12, sticky="w")

            # Rows
            for idx, (dt, img_path, disease, conf) in enumerate(reversed(self.controller.history_data)):
                row = ctk.CTkFrame(self.table_container, fg_color=COLOR_CARD_BG if idx % 2 == 0 else COLOR_WHITE, corner_radius=8)
                row.pack(fill="x", padx=15, pady=3)

                for i in range(5):
                    row.grid_columnconfigure(i, weight=weights[i])

                ctk.CTkLabel(row, text=dt.strftime("%Y-%m-%d %H:%M"), font=("Inter", 12), text_color=COLOR_TEXT).grid(row=0, column=0, padx=12, pady=12, sticky="w")
                
                img_name = os.path.basename(img_path)
                ctk.CTkLabel(row, text=img_name[:18]+"..." if len(img_name)>18 else img_name, font=("Inter", 12), text_color=COLOR_TEXT).grid(row=0, column=1, padx=12, pady=12, sticky="w")
                
                ctk.CTkLabel(row, text=disease, font=("Inter", 12, "bold"), text_color=COLOR_SUCCESS if "Healthy" in disease else COLOR_DANGER).grid(row=0, column=2, padx=12, pady=12, sticky="w")
                
                ctk.CTkLabel(row, text=f"{conf:.1f}%", font=("Inter", 12), text_color=COLOR_TEXT).grid(row=0, column=3, padx=12, pady=12, sticky="w")
                
                ctk.CTkButton(
                    row,
                    text="Delete",
                    width=75,
                    height=32,
                    corner_radius=8,
                    fg_color=COLOR_DANGER,
                    hover_color="#DC2626",
                    text_color="white",
                    font=("Inter", 12),
                    command=lambda i=len(self.controller.history_data)-1-idx: self.delete_record(i)
                ).grid(row=0, column=4, padx=12, pady=8)

    def delete_record(self, index):
        if messagebox.askyesno("Confirm", "Delete this record?"):
            self.controller.history_data.pop(index)
            self.on_show()

    def clear_history(self):
        if messagebox.askyesno("Confirm", "Clear all history?"):
            self.controller.history_data.clear()
            self.on_show()

if __name__ == "__main__":
    app = TomatoApp()
    app.mainloop()
