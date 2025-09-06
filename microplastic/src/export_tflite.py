#!/usr/bin/env python3
"""
TFLite Export Script for Microplastic Detection
Exports YOLOv8n model to TFLite format with FP16 and INT8 quantization
"""

import os
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import tensorflow as tf
from typing import Optional, Dict, Any
import argparse
import json
import shutil

class TFLiteExporter:
    """TFLite export class for YOLOv8 microplastic detection model"""
    
    def __init__(self, model_path: str, output_dir: str = "models"):
        self.model_path = Path(model_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load YOLO model
        self.model = YOLO(str(self.model_path))
        
        # Model metadata
        self.metadata = {
            "model_name": "microplastic_detection",
            "version": "1.0.0",
            "input_size": [640, 640, 3],
            "num_classes": 1,
            "class_names": ["microplastic"],
            "confidence_threshold": 0.5,
            "iou_threshold": 0.45,
            "max_detections": 100
        }
    
    def export_fp16(self) -> str:
        """Export model with FP16 quantization"""
        print("Exporting FP16 quantized model...")
        
        try:
            # Export to TFLite with FP16 quantization
            fp16_path = self.model.export(
                format='tflite',
                imgsz=640,
                int8=False,  # Disable INT8 for FP16
                half=True,   # Enable FP16
                optimize=True,
                dynamic=False,
                simplify=True,
                opset=None,
                workspace=4,
                nms=True,
                batch=1
            )
            
            # Move to output directory
            output_path = self.output_dir / "microplastic_fp16.tflite"
            if Path(fp16_path).exists():
                Path(fp16_path).rename(output_path)
                print(f"FP16 model saved to: {output_path}")
                return str(output_path)
            else:
                raise FileNotFoundError("FP16 export failed")
                
        except Exception as e:
            print(f"Error exporting FP16 model: {e}")
            return None
    
    def export_int8(self) -> str:
        """Export model with INT8 quantization"""
        print("Exporting INT8 quantized model...")
        
        try:
            # Export to TFLite with INT8 quantization
            int8_path = self.model.export(
                format='tflite',
                imgsz=640,
                int8=True,   # Enable INT8
                half=False,  # Disable FP16 for INT8
                optimize=True,
                dynamic=False,
                simplify=True,
                opset=None,
                workspace=4,
                nms=True,
                batch=1
            )
            
            # Move to output directory
            output_path = self.output_dir / "microplastic_int8.tflite"
            if Path(int8_path).exists():
                Path(int8_path).rename(output_path)
                print(f"INT8 model saved to: {output_path}")
                return str(output_path)
            else:
                raise FileNotFoundError("INT8 export failed")
                
        except Exception as e:
            print(f"Error exporting INT8 model: {e}")
            return None
    
    def create_metadata_file(self, model_path: str, quantization_type: str):
        """Create metadata JSON file for the model"""
        metadata = self.metadata.copy()
        metadata["quantization"] = quantization_type
        metadata["model_file"] = Path(model_path).name
        
        # Add quantization-specific info
        if quantization_type == "fp16":
            metadata["precision"] = "16-bit floating point"
            metadata["size_mb"] = self.get_model_size_mb(model_path)
        elif quantization_type == "int8":
            metadata["precision"] = "8-bit integer"
            metadata["size_mb"] = self.get_model_size_mb(model_path)
        
        # Save metadata
        metadata_path = Path(model_path).with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Metadata saved to: {metadata_path}")
    
    def get_model_size_mb(self, model_path: str) -> float:
        """Get model size in MB"""
        return Path(model_path).stat().st_size / (1024 * 1024)
    
    def create_android_assets(self):
        """Create Android assets directory with models and metadata"""
        assets_dir = Path("android/app/src/main/assets")
        assets_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy TFLite models
        for model_file in self.output_dir.glob("*.tflite"):
            shutil.copy2(model_file, assets_dir)
            print(f"Copied {model_file.name} to Android assets")
        
        # Copy metadata files
        for metadata_file in self.output_dir.glob("*.json"):
            shutil.copy2(metadata_file, assets_dir)
            print(f"Copied {metadata_file.name} to Android assets")
        
        # Create labels.txt for Android
        labels_path = assets_dir / "labels.txt"
        with open(labels_path, 'w') as f:
            for class_name in self.metadata["class_names"]:
                f.write(f"{class_name}\n")
        
        print(f"Created labels.txt in Android assets")
    
    def validate_model(self, model_path: str) -> bool:
        """Validate TFLite model"""
        try:
            # Load TFLite model
            interpreter = tf.lite.Interpreter(model_path=str(model_path))
            interpreter.allocate_tensors()
            
            # Get input and output details
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            
            print(f"Model validation successful:")
            print(f"  Input shape: {input_details[0]['shape']}")
            print(f"  Input type: {input_details[0]['dtype']}")
            print(f"  Output count: {len(output_details)}")
            
            # Test with dummy input
            input_shape = input_details[0]['shape']
            dummy_input = np.random.random(input_shape).astype(input_details[0]['dtype'])
            
            interpreter.set_tensor(input_details[0]['index'], dummy_input)
            interpreter.invoke()
            
            print("  Dummy inference test passed")
            return True
            
        except Exception as e:
            print(f"Model validation failed: {e}")
            return False
    
    def export_all(self, create_android_assets: bool = True):
        """Export all model variants"""
        print("Starting TFLite export process...")
        print("=" * 50)
        
        # Export FP16 model
        fp16_path = self.export_fp16()
        if fp16_path:
            self.create_metadata_file(fp16_path, "fp16")
            self.validate_model(fp16_path)
        
        # Export INT8 model
        int8_path = self.export_int8()
        if int8_path:
            self.create_metadata_file(int8_path, "int8")
            self.validate_model(int8_path)
        
        # Create Android assets if requested
        if create_android_assets:
            self.create_android_assets()
        
        print("\nExport process completed!")
        print(f"Models saved to: {self.output_dir}")
        
        # Print model comparison
        if fp16_path and int8_path:
            fp16_size = self.get_model_size_mb(fp16_path)
            int8_size = self.get_model_size_mb(int8_path)
            
            print(f"\nModel size comparison:")
            print(f"  FP16 model: {fp16_size:.2f} MB")
            print(f"  INT8 model: {int8_size:.2f} MB")
            print(f"  Size reduction: {((fp16_size - int8_size) / fp16_size * 100):.1f}%")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Export YOLOv8 model to TFLite")
    parser.add_argument("--model", "-m", required=True, help="Path to trained YOLO model (.pt file)")
    parser.add_argument("--output", "-o", default="models", help="Output directory for TFLite models")
    parser.add_argument("--no-android", action="store_true", 
                       help="Don't create Android assets")
    
    args = parser.parse_args()
    
    print("Microplastic Detection - TFLite Export")
    print("=" * 50)
    print(f"Model: {args.model}")
    print(f"Output: {args.output}")
    
    # Create exporter
    exporter = TFLiteExporter(args.model, args.output)
    
    # Export all variants
    exporter.export_all(create_android_assets=not args.no_android)
    
    print("\nTFLite export completed successfully!")

if __name__ == "__main__":
    main()
