# EuroSAT Land Cover Classification using CNN and Transfer Learning

A deep learning project focused on classifying satellite images into 10 land-cover categories using Convolutional Neural Networks (CNNs) and Transfer Learning with EfficientNetB0.

The project explores different model architectures, feature extraction, fine-tuning strategies, and data augmentation. It also includes an interactive Streamlit application for satellite image classification.

## Project Overview

Satellite image classification plays an important role in land-use analysis, environmental monitoring, and geographic applications.

In this project, I worked with the EuroSAT dataset to classify satellite images into 10 different land-cover categories. I built a baseline CNN and compared its performance with an ImageNet-pretrained EfficientNetB0 model through multiple transfer learning experiments.
## Live Demo

🚀 [Try the EuroSAT Land Cover Classification App](https://eurosat-project-iyc8nrqfkyisgeljntkj6n.streamlit.app/)
## Dataset

**EuroSAT Dataset**

- 10 land-cover categories.
- Satellite imagery for land-use and land-cover classification.
- RGB image classification.
- Input image size: 128 × 128 pixels.

Dataset: [EuroSAT – Original Project Repository](https://github.com/phelber/EuroSAT)

## Models and Experiments

Four model configurations were implemented and compared:

1. **Baseline CNN:** Built a custom convolutional neural network from scratch.
2. **EfficientNetB0 – Feature Extraction:** Used ImageNet-pretrained EfficientNetB0 as a frozen feature extractor and trained a custom classification head.
3. **EfficientNetB0 – Fine-Tuning:** Unfroze selected pretrained layers and trained using RMSProp with a learning rate of 1e-5.
4. **Fine-Tuning with Data Augmentation:** Applied random flipping, rotation, and zoom augmentation, along with fine-tuning selected EfficientNetB0 layers.

## Model Performance

| Model | Best Epoch | Training Accuracy | Validation Accuracy |
|---|---:|---:|---:|
| Baseline CNN | 10 | 83.46% | 83.61% |
| EfficientNetB0 – Feature Extraction | 9 | 94.09% | 93.96% |
| EfficientNetB0 – Fine-Tuning (RMSProp, 1e-5) | 10 | 95.34% | **96.00%** |
| Fine-Tuning + Data Augmentation | 9 | 94.47% | 95.91% |

## Final Model Evaluation

The selected EfficientNetB0 fine-tuned model achieved:

- **Test Accuracy: 96.78%**
- **Test Loss: 0.0989**

The additional fine-tuning experiment with data augmentation achieved:

- Test Accuracy: 96.59%

The selected fine-tuned model was further evaluated using a confusion matrix on the held-out test dataset to examine classification performance across the 10 land-cover categories.

## Streamlit Application

An interactive Streamlit application was developed to make predictions using the trained model.

**Application features:**

- Upload a satellite image for classification.
- View the predicted land-cover category.
- View the prediction score.
- Explore the top 3 predicted classes.

## Tech Stack

- **Programming Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Model Architecture:** CNN, EfficientNetB0
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Evaluation:** Scikit-learn
- **Deployment:** Streamlit

## Run Locally

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd EuroSAT-Land-Cover-Classification
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit application

```bash
streamlit run app.py
```

Upload a satellite image to explore the model's predictions.

## Key Takeaways

- Implemented CNN-based image classification from scratch.
- Explored transfer learning using pretrained EfficientNetB0.
- Compared feature extraction and fine-tuning approaches.
- Experimented with data augmentation and selective layer unfreezing.
- Evaluated model performance using training, validation, and test metrics.
- Used a confusion matrix to examine class-wise prediction performance.
- Deployed the trained model through an interactive Streamlit application.

---

This project provided practical experience in building, comparing, evaluating, and deploying deep learning models for satellite image classification.
