# Plant Disease Detection Using Deep Learning

A deep learning-based plant disease classification system using CNN and MobileNetV2 transfer learning. The project classifies plant leaf images into 38 disease and healthy categories, with Grad-CAM visualizations for model interpretability and a Streamlit web application for interactive predictions.

## Project Overview

Plant diseases can significantly affect agricultural productivity and crop quality. Early identification can help farmers and agricultural researchers take appropriate preventive measures.

This project develops an image-based classification system that analyses plant leaf images and predicts their corresponding disease categories.

The trained model is integrated into a Streamlit application, allowing users to upload leaf images and receive predictions with confidence scores and visual explanations.

## Key Features

- Plant disease classification across 38 categories.
- Custom CNN baseline model.
- MobileNetV2 transfer learning.
- Fine-tuning of pretrained model layers.
- Top-3 disease predictions.
- Model evaluation using precision, recall and F1-score.
- Confusion matrix visualization.
- Grad-CAM-based explainable AI.
- Interactive Streamlit web application.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow / Keras |
| Model Architectures | CNN, MobileNetV2 |
| Explainable AI | Grad-CAM |
| Visualization | Matplotlib |
| Web Application | Streamlit |
| Development Environment | Google Colab |
| Version Control | Git and GitHub |

## Dataset

**PlantVillage Dataset**

The project uses the PlantVillage color-image dataset.

Dataset details:
- Total images: 54,305
- Classification categories: 38
- Training images: 43,444
- Validation images: 10,861
- Training-validation split: 80:20

Dataset source: [PlantVillage Dataset – GitHub](https://github.com/spMohanty/PlantVillage-Dataset)

## Project Workflow

1. Dataset acquisition and preprocessing.
2. Image resizing to 224 × 224 pixels.
3. Training and validation dataset preparation.
4. Building a CNN baseline classifier.
5. Implementing MobileNetV2 transfer learning.
6. Fine-tuning selected pretrained layers.
7. Evaluating model performance.
8. Generating Grad-CAM visualizations.
9. Integrating the trained model into a Streamlit application.

## Model Architectures

### 1. CNN Baseline

A custom Convolutional Neural Network was developed to establish baseline classification performance.

Architecture components:
- Convolutional layers
- ReLU activation
- Max pooling
- Global average pooling
- Fully connected layers
- Dropout regularization
- Softmax output layer

**Validation Accuracy: 96.63%**

### 2. MobileNetV2 Transfer Learning

MobileNetV2 was implemented using pretrained ImageNet weights.

The pretrained feature extractor was initially frozen while a custom classification head was trained.

Training involved:
- Loading ImageNet pretrained weights.
- Freezing the pretrained feature extraction layers.
- Training a custom classification head.
- Fine-tuning selected pretrained layers.
- Using a lower learning rate for fine-tuning.

**Initial Transfer Learning Validation Accuracy: 95.24%**

### 3. Fine-Tuned MobileNetV2

The final model was obtained by unfreezing selected MobileNetV2 layers and fine-tuning them with a learning rate of 0.00001.

**Best Validation Accuracy: 97.50%**

## Model Performance Comparison

| Model | Validation Accuracy |
|---|---:|
| CNN Baseline | 96.63% |
| MobileNetV2 Transfer Learning | 95.24% |
| Fine-Tuned MobileNetV2 | **97.50%** |

Fine-tuning improved the validation accuracy of MobileNetV2 and produced the best-performing model among the three evaluated configurations.

## Classification Evaluation

The fine-tuned MobileNetV2 model was evaluated using a classification report and confusion matrix.

| Metric | Macro Average | Weighted Average |
|---|---:|---:|
| Precision | 0.97 | 0.98 |
| Recall | 0.96 | 0.97 |
| F1-score | 0.96 | 0.97 |

Overall classification accuracy was approximately 97%, rounded to two decimal places in the classification report.

## Explainable AI – Grad-CAM

Gradient-weighted Class Activation Mapping (Grad-CAM) was implemented to visualize image regions influencing the model's classification output.

The heatmap provides an interpretation of where the model focuses when predicting a disease category.

This improves the interpretability of the classification system, although highlighted regions do not represent verified disease boundaries.

## Web Application

The trained fine-tuned MobileNetV2 model is integrated into a Streamlit web application.

Application functionality:

1. Upload a plant leaf image.
2. Preprocess the image.
3. Generate disease classification predictions.
4. Display prediction confidence.
5. Show the top three predicted categories.
6. Generate Grad-CAM visualizations.

## Project Structure

```text
Plant-Disease-Detection/
│
├── app.py
├── Plant_Disease_Detection.ipynb
├── plant_disease_model.keras
├── class_names.json
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/vaishnaviperu/plant-disease-detection.git

cd plant-disease-detection
```

### 2. Create a virtual environment

```bash
python3 -m venv plantenv

source plantenv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

Open the application at:

```text
http://localhost:8501
```

## Limitations

- Predictions are limited to the 38 categories represented in the training dataset.
- Validation results may not reflect performance on real-world field images.
- The dataset uses an image-level random split rather than a separate independent test dataset.
- Softmax confidence scores are not calibrated probabilities.
- Grad-CAM provides visual explanations but does not perform disease segmentation.

## Future Enhancements

- Evaluate performance on independent real-world plant images.
- Improve generalization under different lighting and background conditions.
- Add disease descriptions and prevention recommendations.
- Explore additional plant disease datasets.
- Deploy the application online.
