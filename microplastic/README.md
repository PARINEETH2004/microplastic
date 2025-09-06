# Microplastic Detection System

A complete end-to-end microplastic detection system using YOLOv8n, optimized for mobile deployment with Android CameraX integration.

## 🚀 Quick Start (10 Steps)

### 1. Setup Environment
```bash
# Clone the repository
git clone <your-repo-url>
cd microplastic-detection

# Install Python dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset
```bash
# Place your microplastic images in data/images/
# Place annotations in data/labels/
# Run preprocessing
python preprocess.py
```

### 3. Data Augmentation
```bash
# Generate augmented dataset (3k → 10k images)
python augment.py
```

### 4. Configure Training
```bash
# Update dataset paths in data/dataset.yaml
# Adjust hyperparameters as needed
```

### 5. Train Model
```bash
# Open train.ipynb in Google Colab
# Upload your dataset and run all cells
# Model will be saved as best.pt
```

### 6. Export to TFLite
```bash
# Run TFLite export script
python export_tflite.py
# Generates: microplastic_fp16.tflite, microplastic_int8.tflite
```

### 7. Setup Android Studio
```bash
# Open android/ folder in Android Studio
# Sync Gradle dependencies
```

### 8. Add Model to Android
```bash
# Copy .tflite files to android/app/src/main/assets/
# Update model path in Detector.kt
```

### 9. Build Android App
```bash
# Build debug APK
./gradlew assembleDebug
# Or build release APK
./gradlew assembleRelease
```

### 10. Deploy and Test
```bash
# Install APK on Android device
# Grant camera permissions
# Point camera at microplastic samples
```

## 📁 Project Structure

```
microplastic-detection/
├── data/
│   ├── dataset.yaml
│   ├── images/
│   └── labels/
├── src/
│   ├── augment.py
│   ├── preprocess.py
│   ├── export_tflite.py
│   └── train.ipynb
├── android/
│   ├── app/
│   │   ├── src/main/
│   │   │   ├── java/com/microplastic/detection/
│   │   │   │   ├── Detector.java
│   │   │   │   └── MainActivity.java
│   │   │   ├── kotlin/com/microplastic/detection/
│   │   │   │   ├── Detector.kt
│   │   │   │   └── MainActivity.kt
│   │   │   ├── res/
│   │   │   │   ├── layout/activity_main.xml
│   │   │   │   ├── values/strings.xml
│   │   │   │   ├── values/colors.xml
│   │   │   │   └── values/themes.xml
│   │   │   ├── assets/
│   │   │   │   └── README.md
│   │   │   └── AndroidManifest.xml
│   │   ├── build.gradle
│   │   └── proguard-rules.pro
│   ├── build.gradle
│   ├── settings.gradle
│   └── gradle.properties
├── requirements.txt
└── README.md
```

## 🔧 Features

- **YOLOv8n**: Lightweight object detection model
- **Data Augmentation**: Albumentations for 3k→10k dataset expansion
- **Preprocessing**: Otsu thresholding for image enhancement
- **TFLite Export**: FP16 and INT8 quantization support
- **Android Integration**: CameraX with Kotlin/Java support
- **Real-time Detection**: Live camera feed processing
- **Cross-platform**: Both Kotlin and Java implementations
- **GPU Acceleration**: TensorFlow Lite GPU delegate support
- **Modern UI**: Material Design 3 with CameraX integration

## 📊 Model Performance

- **Input Size**: 640x640
- **Classes**: Microplastic particles
- **Quantization**: FP16 (faster) / INT8 (smaller)
- **Inference Time**: <50ms on modern Android devices
- **Model Size**: FP16 (~6-8MB) / INT8 (~3-4MB)
- **Accuracy**: mAP50 > 0.8 (depending on training data)

## 🛠️ Dependencies

### Python
- ultralytics>=8.0.0
- albumentations>=1.3.0
- opencv-python>=4.8.0
- tensorflow>=2.13.0
- numpy>=1.24.0
- pillow>=9.5.0

### Android
- CameraX 1.3.1
- TensorFlow Lite 2.13.0
- Kotlin 1.9.10
- Java 8+
- Android API 24+

## 📱 Android Requirements

- Android 7.0+ (API 24+)
- Camera permission
- 2GB+ RAM recommended

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Commit changes
4. Push to branch
5. Create Pull Request

## 📄 License

MIT License - see LICENSE file for details

## 📚 Additional Resources

### Training Data Preparation
1. **Collect microplastic images** with various lighting conditions
2. **Annotate using tools** like LabelImg, CVAT, or Roboflow
3. **Use YOLO format** for annotations
4. **Apply preprocessing** with Otsu thresholding for better contrast

### Model Optimization Tips
- **Use FP16 for speed** on modern devices
- **Use INT8 for size** on older devices
- **Fine-tune confidence threshold** based on your use case
- **Adjust IoU threshold** for overlapping detections

### Troubleshooting
- **Model not loading**: Check file paths in assets directory
- **Poor detection**: Increase training data diversity
- **Slow inference**: Enable GPU acceleration
- **Memory issues**: Use INT8 model or reduce input size

## 🙏 Acknowledgments

- Ultralytics for YOLOv8
- Google for TensorFlow Lite and CameraX
- Albumentations team for data augmentation
- OpenCV community for computer vision tools
- Android team for modern camera APIs

