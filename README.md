# Plant Disease Detection Using Deep Learning

An image-based plant disease classification system built using Convolutional Neural Networks (CNN) and MobileNetV2 transfer learning. The project identifies plant disease categories from leaf images and uses Grad-CAM to visualize the regions influencing model predictions.

## Project Overview

Plant diseases can significantly affect agricultural productivity and crop quality. Early identification can help farmers and agricultural researchers take appropriate preventive measures.

This project develops a deep learning-based image classification system that analyses plant leaf images and predicts their corresponding disease categories.

The trained model is integrated into a Streamlit web application, allowing users to upload leaf images and receive classification results through a simple interface.

## Features

- Plant disease classification using leaf images.
- CNN-based baseline classification model.
- MobileNetV2 transfer learning.
- Fine-tuning of pretrained model layers.
- Top-3 disease prediction results.
- Model evaluation using accuracy, precision, recall and F1-score.
- Confusion matrix visualization.
- Grad-CAM-based explainable AI visualization.
- Interactive Streamlit web application.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow / Keras |
| Model Architecture | CNN, MobileNetV2 |
| Computer Vision | Image Processing |
| Explainable AI | Grad-CAM |
| Data Visualization | Matplotlib |
| Web Application | Streamlit |
| Development Environment | Google Colab |
| Version Control | Git and GitHub |

## Dataset

**PlantVillage Dataset**

The PlantVillage dataset contains images of healthy and diseased plant leaves across multiple crop and disease categories.

Dataset characteristics:

- Approximately 54,000 images in the commonly used PlantVillage collection.
- 38 classification categories in the standard color-image version.
- Images of healthy and diseased plant leaves.

The dataset is used to train and evaluate the classification models.

Dataset source: [PlantVillage Dataset – GitHub](https://github.com/spMohanty/PlantVillage-Dataset)

## Project Workflow

1. Dataset acquisition and preprocessing.
2. Image resizing and label preparation.
3. Training a CNN baseline model.
4. Implementing MobileNetV2 transfer learning.
5. Fine-tuning selected pretrained layers.
6. Evaluating model performance.
7. Generating Grad-CAM visualizations.
8. Integrating the trained model into a Streamlit application.

## Model Architecture

### 1. CNN Baseline

A custom Convolutional Neural Network is implemented to establish baseline classification performance.

Architecture:

- Convolutional layers
- ReLU activation
- Max pooling
- Global average pooling
- Fully connected layers
- Dropout regularization
- Softmax output layer

### 2. MobileNetV2

MobileNetV2 is used as the primary transfer learning architecture.

The pretrained ImageNet feature extractor is combined with a custom classification head.

Training involves:

- Loading ImageNet pretrained weights.
- Freezing pretrained layers initially.
- Training the custom classification head.
- Unfreezing selected layers.
- Fine-tuning with a lower learning rate.

## Explainable AI – Grad-CAM

Gradient-weighted Class Activation Mapping (Grad-CAM) is implemented to visualize image regions that influence the model's classification output.

This provides an additional level of interpretability by highlighting areas that contribute to a prediction.

## Web Application

The trained MobileNetV2 model is integrated into a Streamlit application.

Application functionality:

1. Upload a plant leaf image.
2. Preprocess the uploaded image.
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

The application will be available at:

```text
http://localhost:8501
```

## Model Evaluation

The project evaluates model performance using:

- Training accuracy
- Validation accuracy
- Training and validation loss
- Precision
- Recall
- F1-score
- Confusion matrix

### Model Performance

| Model | Validation Accuracy |
|---|---|
| CNN Baseline | To be updated |
| MobileNetV2 | To be updated |
| MobileNetV2 Fine-tuned | To be updated |

*Replace these placeholders with the actual results from your notebook.*

## Future Enhancements

- Test model performance on real-world field images.
- Improve generalization across different lighting and background conditions.
- Add detailed disease descriptions.
- Include disease prevention and management recommendations.
- Deploy the application online.
- Explore additional plant disease datasets.

## Limitations

- Predictions are limited to the disease categories represented in the training dataset.
- Performance on real-world images may differ from validation performance.
- Softmax confidence scores are not calibrated probabilities.
- Grad-CAM highlights influential image regions but does not provide precise disease segmentation.
