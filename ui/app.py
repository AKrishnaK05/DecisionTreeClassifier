import gradio as gr
import requests
import json

# API URL
API_URL = "http://127.0.0.1:8001/predict"

def get_prediction(sepal_length, sepal_width, petal_length, petal_width):
    """
    Call the FastAPI backend to get a prediction.
    """
    payload = {
        "features": [sepal_length, sepal_width, petal_length, petal_width]
    }
    
    try:
        response = requests.post(API_URL, json=payload)
        response.raise_for_status()
        data = response.json()
        
        prediction = data["prediction"]
        probability = data["probability"]
        
        # Human-readable explanation
        explanation = f"The model is {probability*100:.1f}% confident that this flower is an **Iris {prediction}**."
        if prediction == "setosa":
            explanation += "\n\nSetosa flowers often have shorter petals and wider sepals."
        elif prediction == "versicolor":
            explanation += "\n\nVersicolor flowers have medium-sized petals and sepals."
        else:
            explanation += "\n\nVirginica flowers are known for having the longest petals."
            
        return prediction, f"{probability:.2f}", explanation
        
    except requests.exceptions.ConnectionError:
        return "Error", "0.00", "Could not connect to the Backend API. Make sure FastAPI is running on port 8000."
    except Exception as e:
        return "Error", "0.00", f"An unexpected error occurred: {str(e)}"

# Define the Gradio Interface
with gr.Blocks(theme=gr.themes.Soft(primary_hue="emerald")) as demo:
    gr.Markdown(
        """
        # 🌸 Iris Species Classifier
        This application uses a **Decision Tree Classifier** served via a **FastAPI** backend to identify iris flower species.
        """
    )
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Input Features (cm)")
            sl = gr.Slider(4.0, 8.0, value=5.1, label="Sepal Length")
            sw = gr.Slider(2.0, 4.5, value=3.5, label="Sepal Width")
            pl = gr.Slider(1.0, 7.0, value=1.4, label="Petal Length")
            pw = gr.Slider(0.1, 2.5, value=0.2, label="Petal Width")
            submit_btn = gr.Button("Classify Flower", variant="primary")
            
        with gr.Column():
            gr.Markdown("### Prediction Results")
            out_label = gr.Textbox(label="Predicted Species")
            out_confidence = gr.Textbox(label="Confidence Score")
            out_explanation = gr.Markdown(label="Explanation")
            
    submit_btn.click(
        fn=get_prediction,
        inputs=[sl, sw, pl, pw],
        outputs=[out_label, out_confidence, out_explanation]
    )
    
    gr.Markdown(
        """
        ---
        ### How it works:
        1. **UI Layer**: Gradio captures numerical inputs.
        2. **Networking**: The UI sends a JSON payload to the FastAPI backend.
        3. **Inference Layer**: FastAPI uses the pre-trained scikit-learn model to predict the class.
        4. **Return**: The API returns the result, which is displayed above.
        """
    )

if __name__ == "__main__":
    demo.launch(server_port=7860)
