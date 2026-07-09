# Road Lane Detection 🛣️

An end-to-end semantic segmentation pipeline to accurately identify road lanes (left and right) from driving images. This project utilizes a lightweight U-Net architecture with a MobileNetV2 encoder to achieve real-time performance, successfully overcoming extreme class imbalances in the dataset.


## 🧠 Model Architecture
- **Framework:** PyTorch (`segmentation-models-pytorch`)
- **Architecture:** U-Net
- **Encoder:** MobileNetV2 (lightweight, ~6.6M parameters, ideal for edge devices)
- **Task:** Pixel-wise semantic segmentation (Classes: Background, Left Lane, Right Lane)

## 📊 Performance & Training
The model was trained on the [Lane Detection for Carla Driving Simulator dataset on Kaggle](https://www.kaggle.com/datasets/thomasfermi/lane-detection-for-carla-driving-simulator) (3,075 training images), using data augmentations and weighted cross-entropy loss to handle severe class imbalance (background ~97.7%, lanes <2.5%).

- **Best Validation mIoU:** `0.7437`
- **Background IoU:** `0.991` | **Left Lane IoU:** `0.600` | **Right Lane IoU:** `0.640`



## 🖥️ Web Application Interface
The project includes an interactive frontend developed using **Streamlit**, featuring:
- A modern "glassmorphism" UI with an earthy dark-mode gradient background.
- Dynamic file uploader for testing custom road images.
- Quick-start sample image gallery.
- Overlay logic to highlight semantic segmentation output visually.

### How to Run Locally

1. Install the required dependencies:
   ```bash
   pip install streamlit torch torchvision pillow numpy pandas
   ```
2. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```
3. Open `http://localhost:8501` in your browser.

## 📂 Project Structure
- `app.py` - The Streamlit application interface.
- `lane_detection_colab.ipynb` - The full training and evaluation pipeline designed for Google Colab.

