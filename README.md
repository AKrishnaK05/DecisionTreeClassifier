# Decision Tree Classifier: FastAPI + Gradio Production App

This project demonstrates a production-style deployment of a machine learning model. It uses **FastAPI** for a robust backend and **Gradio** for an interactive, user-friendly frontend.

## 🚀 Architecture Overview
The application follows a modular architecture:
1. **Machine Learning Layer**: A scikit-learn Decision Tree model trained on the Iris dataset.
2. **Backend API (FastAPI)**: Loads the pre-trained model and provides a validated `/predict` endpoint.
3. **Frontend UI (Gradio)**: A web-based interface that communicates with the API via HTTP requests.

### Data Flow
`UI (Sliders)` ➔ `JSON Payload` ➔ `FastAPI (/predict)` ➔ `Model Inference` ➔ `JSON Response` ➔ `UI (Result)`

---

## 🛠️ How it Works: The Decision Tree
A **Decision Tree** works like a flowchart. It asks a series of questions about the data (e.g., *"Is the petal length > 2.45cm?"*) to narrow down the possibilities until it reaches a final classification. 
- **Explainable**: Unlike "black box" models, you can trace exactly why a decision was made.
- **Fast**: Inference is extremely quick, making it ideal for real-time APIs.

---

## 📂 Project Structure
```text
decision-tree-fastapi-gradio/
├── model/
│   ├── train.py     # ML training logic
│   └── model.pkl    # Serialized model
├── api/
│   └── main.py      # FastAPI server
├── ui/
│   └── app.py       # Gradio web app
├── requirements.txt # Dependencies
└── README.md        # This guide
```

---

## ⚙️ Setup & Run Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model (Optional)
The model is already saved, but you can retrain it:
```bash
python model/train.py
```

### 3. Start the Backend API
```bash
python api/main.py
```
*The API will run at `http://localhost:8000`.*

### 4. Start the Frontend UI
In a new terminal:
```bash
python ui/app.py
```
*The UI will be accessible at `http://localhost:7860`.*

---