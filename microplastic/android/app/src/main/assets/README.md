# Android Assets Directory

Place your trained TFLite models and metadata files in this directory:

## Required Files:
- `microplastic_fp16.tflite` - FP16 quantized model
- `microplastic_int8.tflite` - INT8 quantized model
- `microplastic_fp16.json` - FP16 model metadata
- `microplastic_int8.json` - INT8 model metadata
- `labels.txt` - Class labels file

## How to add models:
1. Train your model using the Colab notebook
2. Export to TFLite format using the export script
3. Copy the generated files to this directory
4. Build and run the Android app

## File sizes (approximate):
- FP16 model: ~6-8 MB
- INT8 model: ~3-4 MB
- Metadata files: <1 KB each
- Labels file: <1 KB
