import bentoml
import gradio as gr


def predict_iris(sepal_length, sepal_width, petal_length, petal_width):
    """
    Wrapper function for Gradio interface
    """
    try:
        # Validate inputs
        features = [sepal_length, sepal_width, petal_length, petal_width]
        
        # Check for reasonable ranges (typical iris measurements)
        if not all(0.1 <= f <= 10.0 for f in features):
            return "❌ Please enter values between 0.1 and 10.0 cm"
        
        # Make prediction
        svc_instance = bentoml.get_current_service()
        prediction = svc_instance.predict([features])[0]
        
        # Format output with emoji for better UX
        species_emoji = {
            "setosa": "🌸",
            "versicolor": "🌺", 
            "virginica": "🌻"
        }
        
        emoji = species_emoji.get(prediction.lower(), "🌼")
        return f"{emoji} Predicted species: **{prediction.title()}**"
        
    except Exception as e:
        return f"❌ Error making prediction: {str(e)}"

# Create Gradio interface
with gr.Blocks(title="Iris Species Predictor", theme=gr.themes.Soft()) as demo:
    
    gr.Markdown("# 🌸 Iris Species Predictor")
    gr.Markdown("Enter the measurements of an iris flower to predict its species (Setosa, Versicolor, or Virginica)")
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 📏 Flower Measurements (cm)")
            
            sepal_length = gr.Slider(
                minimum=4.0, maximum=8.0, value=5.0, step=0.1,
                label="Sepal Length",
                info="Length of the sepal in centimeters"
            )
            
            sepal_width = gr.Slider(
                minimum=2.0, maximum=5.0, value=3.0, step=0.1,
                label="Sepal Width", 
                info="Width of the sepal in centimeters"
            )
            
            petal_length = gr.Slider(
                minimum=1.0, maximum=7.0, value=3.0, step=0.1,
                label="Petal Length",
                info="Length of the petal in centimeters"
            )
            
            petal_width = gr.Slider(
                minimum=0.1, maximum=3.0, value=1.0, step=0.1,
                label="Petal Width",
                info="Width of the petal in centimeters"
            )
            
            predict_btn = gr.Button("🔮 Predict Species", variant="primary")
        
        with gr.Column():
            gr.Markdown("### 🎯 Prediction Result")
            output = gr.Markdown(value="Enter measurements and click predict!")
            
            # Add some example measurements
            gr.Markdown("### 📋 Example Measurements")
            gr.Markdown("""
            **Setosa**: 5.1, 3.5, 1.4, 0.2  
            **Versicolor**: 6.0, 2.7, 4.2, 1.3  
            **Virginica**: 6.5, 3.0, 5.8, 2.2
            """)
            
            # Quick example buttons
            with gr.Row():
                setosa_btn = gr.Button("Try Setosa", size="sm")
                versicolor_btn = gr.Button("Try Versicolor", size="sm") 
                virginica_btn = gr.Button("Try Virginica", size="sm")
    
    # Event handlers
    predict_btn.click(
        fn=predict_iris,
        inputs=[sepal_length, sepal_width, petal_length, petal_width],
        outputs=output
    )
    
    # Example button handlers
    setosa_btn.click(
        lambda: (5.1, 3.5, 1.4, 0.2),
        outputs=[sepal_length, sepal_width, petal_length, petal_width]
    )
    
    versicolor_btn.click(
        lambda: (6.0, 2.7, 4.2, 1.3),
        outputs=[sepal_length, sepal_width, petal_length, petal_width]
    )
    
    virginica_btn.click(
        lambda: (6.5, 3.0, 5.8, 2.2),
        outputs=[sepal_length, sepal_width, petal_length, petal_width]
    )
    
    gr.Markdown("---")
    gr.Markdown("*❤️ Gradio and Bento Demo*")
