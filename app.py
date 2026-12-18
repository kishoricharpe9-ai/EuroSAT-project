import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pandas as pd
import plotly.express as px

# 1. Page title
st.title("🛰️ EuroSAT Satellite Classifier")
st.write("Upload a satellite image to classify the land type.")

# 2. Load model once (cached so it stays fast)
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('best_model.keras')

model = load_model()

class_names = [
    'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
    'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake'
]

# 3. File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show the uploaded image
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption="Uploaded Image", use_container_width=True)

    # Preprocess (resize to 128x128 & add batch dimension)
    img_resized = img.resize((128, 128))
    img_batch = np.expand_dims(np.array(img_resized), axis=0)

    # Predict
    probs = model.predict(img_batch, verbose=0)[0]
    pred_class = class_names[np.argmax(probs)]
    confidence = np.max(probs) * 100

    st.text(probs)
    # Get indices of top 3 predictions

    #predictions.shape = (1, 10),probs = predictions[0],probs.shape = (10,) .... 1=image , 10= proabailties
    #argsort converts in table where x is indices y is probabilities
    #-3 selects last 3rd one [::-1] steps from last till -3rd
    top_3_indices = np.argsort(probs)[-3:][::-1]
    
    # Create DataFrame
    top_3_df = pd.DataFrame({
        "Land Cover Class": [class_names[i] for i in top_3_indices],
        "Probability": [probs[i] * 100 for i in top_3_indices]
    })
    
    
    st.subheader("Top 3 Predictions")
    cols = st.columns(3)
    
    for i, (_, row) in enumerate(top_3_df.iterrows()):
        with cols[i]:
            st.metric(
                label=f"Rank {i+1}: {row['Land Cover Class']}",
                value=f"{row['Probability']:.2f}%"
            )
    
    
    fig = px.bar(
    top_3_df,
    x="Probability",
    y="Land Cover Class",
    orientation="h",
    text="Probability",
    title="Top 3 Prediction Probabilities"
    )
    
    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )
    
    fig.update_layout(
        xaxis_title="Probability (%)",
        yaxis_title="",
        showlegend=False
    )
    
    st.plotly_chart(fig, use_container_width=True)
        # Show result
    st.success(f"**Prediction:** {pred_class}")
    st.info(f"**Confidence:** {confidence:.2f}%")
