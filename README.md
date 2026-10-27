# 🧠 Brain Tumor Detection Using MRI

## 📌 Project Overview

**Brain Tumor Detection Using MRI** is a deep learning project that uses Magnetic Resonance Imaging (MRI) scans to classify brain images into different categories. The project uses **Python, PyTorch, and Convolutional Neural Networks (CNNs)**, including ResNet18-based models, to learn patterns from MRI images and predict their class.

The goal of this project is to explore how deep learning and computer vision can support automated brain MRI image classification.

## 🎯 Objectives

- Develop a deep learning model for brain MRI image classification.
- Detect and classify different types of brain tumors from MRI images.
- Experiment with a custom deep learning model and pretrained ResNet18 models.
- Apply transfer learning and fine-tuning to improve model performance.
- Make predictions on individual MRI images using a trained model.
- Evaluate model performance using appropriate classification metrics.

## 🧠 Classification Categories

The project is designed around four MRI image classes:

1. **Glioma** – A type of tumor that develops from glial cells.
2. **Meningioma** – A tumor that develops from the membranes surrounding the brain and spinal cord.
3. **Pituitary Tumor** – A tumor that develops in or around the pituitary gland.
4. **No Tumor** – MRI images categorized as having no tumor in the dataset.

The model predicts a dataset category based on the input image. Its predictions are experimental and must not be treated as a medical diagnosis.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning framework |
| Torchvision | Image transformations and pretrained models |
| ResNet18 | Transfer learning and image classification |
| NumPy | Numerical computations |
| Matplotlib | Visualization and plotting |
| Pandas | Data analysis, where needed |
| Pillow (PIL) | Image loading and processing |
| Jupyter Notebook | Model development and experimentation |
| VS Code | Development environment |

## 📂 Project Structure

```text
brain-tumor-detection-using-mri/
│
├── .venv/                              # Python virtual environment
│
├── brain Data/                         # Brain MRI dataset
│
├── test_images/                        # Images for testing predictions
│
├── best_brain_tumor_model.pth          # Saved trained model weights
│
├── best_brain_tumor_resnet18_finetuned.pth
│                                       # Fine-tuned ResNet18 weights
│
├── best_brain_tumor_resnet18.pth       # ResNet18 model weights
│
├── main.ipynb                          # Main experimentation notebook
├── main2.ipynb                         # Additional experiments
├── note.ipynb                          # Notes and experiments
│
├── README.md                           # Project documentation
└── requirements.txt                    # Python dependencies
```

*Note: The descriptions of the notebook and model files are based on their filenames. Their exact contents and training configurations may differ.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd brain-tumor-detection-using-mri
```

Replace `<YOUR_GITHUB_REPOSITORY_URL>` with your repository URL.

If the project is already on your computer, open its folder in VS Code instead.

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

If the requirements file does not contain all the necessary libraries, install them using:

```bash
pip install torch torchvision numpy matplotlib pandas pillow scikit-learn jupyter
```

For GPU acceleration, install a PyTorch version compatible with your NVIDIA GPU and CUDA environment. Refer to the official installation guide:

https://pytorch.org/get-started/locally/

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Alternatively, open `main.ipynb`, `main2.ipynb`, or `note.ipynb` directly in VS Code with the Jupyter extension installed.

Select the Python interpreter associated with your `.venv` environment.

## 🚀 Project Workflow

The typical workflow for this project consists of the following stages.

### Step 1: Dataset Preparation

- Load brain MRI images from the dataset directory.
- Organize images according to their class labels.
- Separate training, validation, and testing data as appropriate.
- Check class distribution and image quality.

### Step 2: Image Preprocessing

MRI images are resized to the input dimensions required by the selected model. For ResNet18, a common input size is `224 × 224` pixels.

Typical preprocessing operations include:

- Image resizing.
- Conversion to RGB when required by the model.
- Conversion of images into PyTorch tensors.
- Normalization using the appropriate mean and standard deviation.
- Data augmentation during training, where appropriate.

### Step 3: Model Development

The project contains saved model files associated with a custom model and ResNet18 experiments.

**ResNet18** is a convolutional neural network architecture that uses residual connections. A pretrained ResNet18 model can be adapted for a four-class classification task by replacing its final fully connected layer.

Example:

```python
import torch.nn as nn
from torchvision import models

num_classes = 4

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, num_classes)
```

This example initializes ResNet18 without pretrained weights. To use pretrained ImageNet weights, initialize it with the appropriate pretrained weights and replace the final layer. The architecture must match the saved checkpoint when loading trained weights.

### Step 4: Model Training

During training, the model learns features from the MRI images using a suitable loss function and optimizer.

Typical training components include:

- Cross-entropy loss for multiclass classification.
- Adam or another suitable optimizer.
- Training and validation loops.
- Accuracy and loss tracking.
- Model checkpointing.
- Early stopping, if implemented.

### Step 5: Model Evaluation

Evaluate the trained model on a separate test dataset.

Useful evaluation metrics include:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.

For a multiclass classification task, per-class metrics can help identify classes that are more difficult for the model to distinguish.

### Step 6: Prediction on a Single Image

The saved model weights can be loaded into the corresponding model architecture to predict the category of an MRI image.

A typical inference workflow is:

1. Initialize the correct model architecture.
2. Load the trained model weights.
3. Apply the same preprocessing used during evaluation.
4. Add a batch dimension to the input tensor.
5. Run inference using `torch.inference_mode()`.
6. Convert the model output into a predicted class.

The predicted class names must match the class-to-index mapping used during training.

## 💾 Saved Models

The project directory contains the following checkpoint files:

| File | Description |
|---|---|
| `best_brain_tumor_model.pth` | Saved checkpoint for a brain tumor classification model |
| `best_brain_tumor_resnet18.pth` | Saved checkpoint associated with a ResNet18 model |
| `best_brain_tumor_resnet18_finetuned.pth` | Saved checkpoint associated with a fine-tuned ResNet18 model |

These files may contain model weights or other training information, depending on how they were saved. The corresponding model architecture and class mapping must be used when loading them.

## 📊 Expected Output

When an MRI image is provided, the inference code should return a predicted class, such as:

```text
Input Image: sample_mri.jpg

Predicted Class: Glioma
```

The example above illustrates the output format only. It is not a real prediction or a guarantee of model accuracy.

## 🔬 Future Improvements

Potential improvements to this project include:

- Building a simple web interface using Streamlit or Flask.
- Comparing ResNet18 with other pretrained architectures.
- Adding more comprehensive model evaluation.
- Improving class balance and data quality.
- Adding prediction confidence scores with appropriate calibration.
- Using explainability techniques such as Grad-CAM to visualize influential image regions.
- Testing robustness on independent MRI datasets.
- Improving reproducibility through saved configurations and fixed random seeds.

## ⚠️ Medical Disclaimer

This project is intended for **educational and research purposes only**.

The model has not been established as a clinically validated diagnostic system. Its predictions may be incorrect and must not be used to diagnose, rule out, or make treatment decisions about brain tumors.

Medical interpretation and diagnosis must be performed by qualified healthcare professionals using appropriate clinical evidence.

## 👨‍💻 Author

**Debjit Das**

B.Tech in Computer Science and Engineering  
Specialization: Artificial Intelligence and Machine Learning

## 📄 License

A license has not yet been specified for this project. Add an appropriate license file before distributing or permitting reuse of the source code.

---

⭐ If you find this project useful for learning about deep learning and medical image classification, consider starring the repository on GitHub.
