# Software Project Report – TICT 3153

## 1. Project Overview
*   **Project Title:** Tomato Leaf Disease Detection System
*   **Prepared by:** [Your Name]
*   **Department / Faculty:** [Your Department / Faculty]
*   **University Name:** [Your University Name]
*   **Submission Date:** 2026-02-13

## 2. Objectives & Scope
*   **Objectives:**
    *   To develop an AI-powered desktop application capable of identifying tomato leaf diseases from images.
    *   To provide instant actionable advice (pathogen identification and treatment steps) to users.
    *   To create a user-friendly interface suitable for both farmers and agricultural students.
*   **Scope:**
    *   **Functional:**
        *   Image uploading via local file system.
        *   Deep learning-based classification into 10 distinct categories (9 disease types + healthy).
        *   Detailed display of confidence scores and mitigation strategies.
        *   Local session history to track previous scans.
    *   **Non-functional:**
        *   Modern, responsive GUI using `CustomTkinter`.
        *   Scalable model architecture (MobileNetV2 based).
        *   Offline capability for usage in areas with limited internet connectivity.

## 3. Technology Stack
*   **Frontend:** CustomTkinter (Python)
*   **Backend:** Python
*   **AI/ML Framework:** TensorFlow, Keras
*   **Computer Vision:** PIL (Pillow), NumPy
*   **Dataset/Model:** Custom-trained CNN based on MobileNetV2 architecture.

## 4. Features & Functionalities

| Feature | Description |
| :--- | :--- |
| **User Dashboard** | centralized landing page providing quick access to scanning and history. |
| **Instant Analysis** | Uses a pre-trained CNN model to predict diseases with high confidence scores. |
| **Disease Encyclopedia** | Displays pathogen names and specific recommended actions for each detected disease. |
| **Scan History** | Maintains a record of current session scans for comparative analysis. |
| **Visual Feedback** | Dynamic progress bars and status badges (Healthy/Diseased) for intuitive results. |

## 5. UI/UX Screenshots
*(Note: Please attach your actual screenshots here)*

*   **Dashboard:** Shows the primary navigation with vibrant "Start Scan" and "View History" buttons.
*   **Analysis View:** Displays the uploaded leaf image alongside classification results and treatment tips.
*   **History View:** A tabular representation of all previous scans in the session.

## 6. Challenges & Resolutions

| Challenge | Resolution |
| :--- | :--- |
| **Model Size & Loading** | The model file (.h5) was large; implemented efficient loading and error handling to ensure application stability. |
| **UI Responsiveness** | Traditional Tkinter looked dated; switched to `CustomTkinter` with modern styling tokens and responsive layouts. |
| **Class Imbalance** | Handled during model training to ensure high accuracy across all 10 tomato leaf categories. |

## 7. Conclusion
The Tomato Leaf Disease Detection System successfully merges AI technology with agricultural needs. By providing a modern, desktop-based diagnostic tool, the project demonstrates how machine learning can offer immediate value to growers. The system is robust, easy to navigate, and provides critical information that can help prevent crop loss.

## 8. Future Enhancements
*   **Mobile App Integration:** Porting the core logic to Android/iOS for field-side diagnostics.
*   **Live Camera Feed:** Enabling real-time detection via webcams or mobile camera integrations.
*   **Cloud Sync:** Storing history permanently in a cloud database and enabling multi-device access.
*   **Expert Consultation:** Adding a feature to send reports directly to agricultural experts via email or WhatsApp.
