# 🛰️ Aerial Object Classification & Detection: Bird vs Drone

A deep learning project that classifies aerial images as **Bird** or **Drone** and can also locate them with bounding boxes using YOLOv8. The best classifier (ResNet50) reaches **99.53% test accuracy**, and everything is available in an interactive **Streamlit** app.

---

## 📌 Overview

Birds and drones look alike in aerial footage, but confusing them has real consequences: a drone in restricted airspace is a security risk, and a bird near a runway or wind farm is a safety risk. This project builds and compares four classification models and adds an optional YOLOv8 object detector.

**Use cases**
- 🦅 **Wildlife protection:** detect birds near wind farms and airports
- 🛡️ **Security and defense:** identify drones in restricted airspace
- ✈️ **Airport safety:** monitor runway zones for bird-strike risk
- 🌿 **Environmental research:** track bird populations from aerial footage

---

## 🧠 Models

| Model | Type |
|---|---|
| Custom CNN | 4 conv blocks (32→64→128→256) with BatchNorm, MaxPooling, Dropout, GlobalAveragePooling, Dense output |
| MobileNetV2 | Transfer learning (ImageNet), two-stage fine-tuning |
| ResNet50 | Transfer learning (ImageNet), two-stage fine-tuning |
| EfficientNetB0 | Transfer learning (ImageNet), two-stage fine-tuning |
| YOLOv8n | Object detection (optional) |

Transfer learning models were trained in two stages: first the classifier head with the base frozen (lr 1e-3), then the top 30 layers fine-tuned (lr 1e-5).

---

## 📊 Results (Classification, test set of 215 images)

| Model | Accuracy | Precision | Recall | F1-score | Training time | Parameters |
|---|---|---|---|---|---|---|
| **ResNet50** ⭐ | **99.53%** | 1.0000 | 0.9894 | **0.9947** | 43.8 min | 23.9 M |
| MobileNetV2 | 99.07% | 1.0000 | 0.9787 | 0.9892 | 37.0 min | 2.4 M |
| EfficientNetB0 | 98.14% | 0.9891 | 0.9681 | 0.9785 | 34.1 min | 4.2 M |
| Custom CNN | 90.70% | 0.9205 | 0.8617 | 0.8901 | 198.7 min | 0.42 M |

*Precision, recall and F1 are for the Drone class. All models were trained on a laptop CPU (no GPU).*

**Key findings**
- Transfer learning beats the Custom CNN by 7 to 9 percentage points and trains 4 to 6 times faster.
- ResNet50 misclassified only **1 of 215** test images and never labelled a bird as a drone.
- ResNet50 and MobileNetV2 differ by one image; MobileNetV2 is about 10× smaller, so it suits speed-sensitive use.
- The Custom CNN missed 13 of 94 drones (recall 86.2%), the most serious error type for security use.
- Validation and test accuracy are very close for all models, so there is no sign of overfitting.


---

## 🗂️ Datasets

**Classification dataset** (Bird / Drone, RGB `.jpg`, 416×416)

| Split | Bird | Drone |
|---|---|---|
| Train | 1,414 | 1,248 |
| Validation | 217 | 225 |
| Test | 121 | 94 |

**Object detection dataset** (YOLOv8 format): 2,728 train / 448 validation / 224 test images, classes `Bird` and `drone`. Source: [Drones and Birds on Roboflow Universe](https://universe.roboflow.com/new-workspace-x00wt/drones-and-birds-0muie) (CC BY 4.0).

> The datasets are not included in this repository because of their size. Download them and place them in the `data/` folder as shown below. Classification dataset source: [add link here].

---

## 🔧 Preprocessing and Augmentation

- Images resized to **224 × 224**; pixel values normalized (each pretrained model uses its own required preprocessing).
- Augmentation on the training set only: rotation (±25°), horizontal flip, zoom (20%), brightness (0.7 to 1.3), shifts (10%), shear (10%).
- Class weights used to handle the mild bird/drone imbalance.
- Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau.

---

## 📁 Project Structure

```
aerial-object-project/
├── data/                                   (not in repo, download separately)
│   ├── classification_dataset/             train / valid / test, each with bird/ and drone/
│   └── object_detection_Dataset/           YOLOv8 images, labels and data.yaml
├── notebooks/
│   ├── 01_dataset_understanding.ipynb
│   ├── 02_preprocessing_augmentation.ipynb
│   ├── 03_custom_cnn.ipynb
│   ├── 04_transfer_learning.ipynb
│   ├── 05_evaluation_comparison.ipynb
│   └── 06_yolov8_detection.ipynb
├── models/
│   ├── best_model.keras                    (ResNet50)
│   ├── best_model_info.json
│   └── yolov8_best.pt
├── outputs/                                plots, confusion matrices, results JSON/CSV
├── app.py                                  Streamlit app
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

**1. Clone the repository**
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

**2. Create and activate a virtual environment**
```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Run the Streamlit app**
```bash
python -m streamlit run app.py
```
The app opens at `http://localhost:8501`.

> To retrain the models, download the datasets into `data/` and run the notebooks in order (01 to 06).

---

## 🖥️ Streamlit App

- Upload a `.jpg` or `.png` image
- Get the prediction (**Bird** or **Drone**) with a **confidence score** and class probabilities
- Choose between **Classification**, **Detection (YOLOv8)** and **Both** modes
- Adjust the detection confidence threshold and view bounding boxes

---

## Project Report
(https://drive.google.com/drive/folders/176rgUYs5I5s2IUnJH56ZUfau7AhP80f8)

---

## ⚠️ Limitations

- The test set is small (215 images), so one image changes accuracy by about 0.5%. Small gaps between top models should not be over-interpreted.
- Data comes from a single source; performance on other cameras, distances, lighting or weather is untested.
- The classifier only knows two classes, so other objects (aircraft, kites) will still be labelled as bird or drone.
- Models were trained on CPU, which limited the number of experiments.

## 🔮 Future Work

- Test on more varied footage (night, fog, long range) and add more classes
- Train larger YOLO models (YOLOv8s/m) on a GPU
- Convert the model to a lighter format for edge devices and real-time video

---

## 🛠️ Tech Stack

Python · TensorFlow/Keras · Ultralytics YOLOv8 · scikit-learn · OpenCV · Matplotlib · Seaborn · Streamlit

---
