# 🏏 DeepGrip: Cricket Grip Prediction using Deep Learning

DeepGrip is a computer vision project designed to predict **cricket bat grip styles** using **deep learning and webcam-based real-time detection**.  
This system helps players and coaches analyze grip posture to improve batting techniques through AI-powered insights.

---

## 🚀 Project Overview

- **Goal:** Predict a player’s batting grip style (e.g., correct, incorrect, neutral) from an image or live webcam feed.  
- **Approach:** A custom **Convolutional Neural Network (CNN)** model trained on images of different grip types.
- **Deployment:** Supports both **Jupyter Notebook** and **Python (.py)** script execution.
- **Use Cases:** 
  - Sports analytics and coaching  
  - AI-assisted performance tracking  
  - Gesture detection research

---

## 🧠 Tech Stack

| Category | Tools & Technologies |
|-----------|----------------------|
| **Language** | Python |
| **Libraries** | TensorFlow / Keras, OpenCV, NumPy, Matplotlib |
| **Dataset** | Custom grip image dataset |
| **Model Type** | CNN-based image classification |
| **Interface** | Jupyter Notebook + Webcam-based real-time prediction |
| **Version Control** | Git & GitHub |

---

## 📂 Project Structure
```DeepGrip/
│
├── Dataset/ # Training and testing image datasets
├── model/ # Saved trained model files (.h5 or .pkl)
├── testImages/ # Sample test images
│
├── Augmentation.py # Data augmentation script
├── GripPrediction.ipynb # Jupyter notebook for training & evaluation
├── GripPrediction.html # Notebook HTML export
├── WebCamGripPrediction.py # Real-time webcam prediction script
├── testtrain.py # Model testing script
├── requirements.txt # Python dependencies
├── run.bat # Batch file to launch scripts
├── runWebcam.bat # Batch file for webcam prediction
└── SCREENS.docx # Screenshots or documentation


---

## ⚙️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/AmarnathreddyV/Deep_grip_cricket_prediction.git
   cd Deep_grip_cricket_prediction
Create a virtual environment (optional but recommended)

bash
Copy code
python -m venv venv
venv\Scripts\activate
Install dependencies

bash
Copy code
pip install -r requirements.txt
🧩 How to Run
🖥️ 1. Train the Model
Run the notebook:

bash
Copy code
jupyter notebook GripPrediction.ipynb
or execute:

bash
Copy code
python testtrain.py
🎥 2. Real-Time Grip Prediction
Use your webcam:

bash
Copy code
python WebCamGripPrediction.py
or run the batch file:

bash
Copy code
runWebcam.bat
📊 Example Output
Displays predicted grip type (Correct / Incorrect) in real time.

Provides accuracy, loss graphs, and confusion matrix in notebook training.

🧑‍💻 Author
👤 Amarnath Reddy V
🎓 B.Tech CSE (AIML) | Data Science & AI Enthusiast
🔗 GitHub Profile

🏁 Future Enhancements
Integration with mobile camera app

Advanced transfer learning (e.g., MobileNetV3)

Model deployment with Streamlit / Flask

Extended gesture recognition for other cricket actions
