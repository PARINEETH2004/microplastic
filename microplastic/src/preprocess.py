#!/usr/bin/env python3
"""
Preprocessing Script for Microplastic Detection
Uses Otsu thresholding and other techniques to enhance microplastic visibility
"""

import os
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional
import argparse
import shutil
from tqdm import tqdm
import yaml

class MicroplasticPreprocessor:
    """Preprocessing class for microplastic detection dataset"""
    
    def __init__(self, input_dir: str, output_dir: str):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        
        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "images").mkdir(exist_ok=True)
        (self.output_dir / "labels").mkdir(exist_ok=True)
    
    def otsu_threshold(self, image: np.ndarray) -> np.ndarray:
        """Apply Otsu thresholding to enhance microplastic contrast"""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply Otsu thresholding
        _, otsu_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Invert mask if needed (microplastics are typically darker)
        # This depends on your specific dataset characteristics
        otsu_mask = cv2.bitwise_not(otsu_mask)
        
        return otsu_mask
    
    def adaptive_threshold(self, image: np.ndarray) -> np.ndarray:
        """Apply adaptive thresholding for better local contrast"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply adaptive thresholding
        adaptive_mask = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        return adaptive_mask
    
    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)"""
        if len(image.shape) == 3:
            # Convert to LAB color space
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            
            # Merge channels and convert back to BGR
            enhanced = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        else:
            # Apply CLAHE to grayscale image
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(image)
        
        return enhanced
    
    def remove_background(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Remove background using the threshold mask"""
        if len(image.shape) == 3:
            # Apply mask to each channel
            result = image.copy()
            for i in range(3):
                result[:, :, i] = np.where(mask == 255, image[:, :, i], 0)
        else:
            result = np.where(mask == 255, image, 0)
        
        return result
    
    def morphological_operations(self, mask: np.ndarray) -> np.ndarray:
        """Apply morphological operations to clean up the mask"""
        # Define kernel for morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        
        # Remove noise
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Fill holes
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        
        return cleaned
    
    def watershed_segmentation(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Apply watershed segmentation to separate touching objects"""
        # Distance transform
        dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        
        # Find local maxima
        _, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        
        # Find unknown region
        unknown = cv2.subtract(mask, sure_fg)
        
        # Marker labelling
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        
        # Apply watershed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        markers = cv2.watershed(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), markers)
        
        # Create final mask
        watershed_mask = np.zeros_like(mask)
        watershed_mask[markers > 1] = 255
        
        return watershed_mask
    
    def preprocess_image(self, image_path: Path, method: str = "otsu") -> Tuple[np.ndarray, np.ndarray]:
        """Preprocess a single image"""
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Resize to standard size (640x640 for YOLO)
        image = cv2.resize(image, (640, 640))
        
        # Apply preprocessing based on method
        if method == "otsu":
            # Otsu thresholding
            mask = self.otsu_threshold(image)
        elif method == "adaptive":
            # Adaptive thresholding
            mask = self.adaptive_threshold(image)
        elif method == "combined":
            # Combined approach
            otsu_mask = self.otsu_threshold(image)
            adaptive_mask = self.adaptive_threshold(image)
            mask = cv2.bitwise_or(otsu_mask, adaptive_mask)
        else:
            raise ValueError(f"Unknown preprocessing method: {method}")
        
        # Apply morphological operations
        mask = self.morphological_operations(mask)
        
        # Apply watershed segmentation if needed
        if method in ["otsu", "combined"]:
            mask = self.watershed_segmentation(image, mask)
        
        # Enhance contrast
        enhanced_image = self.enhance_contrast(image)
        
        # Remove background
        processed_image = self.remove_background(enhanced_image, mask)
        
        return processed_image, mask
    
    def copy_labels(self):
        """Copy label files to output directory"""
        source_labels = self.input_dir / "labels"
        target_labels = self.output_dir / "labels"
        
        if source_labels.exists():
            for label_file in source_labels.glob("*.txt"):
                shutil.copy2(label_file, target_labels)
    
    def process_dataset(self, method: str = "otsu", copy_labels: bool = True):
        """Process entire dataset"""
        print(f"Processing dataset with method: {method}")
        
        # Get list of images
        source_images = self.input_dir / "images"
        if not source_images.exists():
            raise ValueError(f"Images directory not found: {source_images}")
        
        image_files = list(source_images.glob("*.jpg")) + list(source_images.glob("*.png"))
        if not image_files:
            raise ValueError("No images found in source directory")
        
        print(f"Found {len(image_files)} images to process")
        
        # Process each image
        processed_count = 0
        for img_file in tqdm(image_files, desc="Processing images"):
            try:
                # Process image
                processed_image, mask = self.preprocess_image(img_file, method)
                
                # Save processed image
                output_path = self.output_dir / "images" / f"{img_file.stem}_processed.jpg"
                cv2.imwrite(str(output_path), processed_image)
                
                # Save mask for debugging (optional)
                mask_path = self.output_dir / "masks" / f"{img_file.stem}_mask.jpg"
                mask_path.parent.mkdir(exist_ok=True)
                cv2.imwrite(str(mask_path), mask)
                
                processed_count += 1
                
            except Exception as e:
                print(f"Error processing {img_file}: {e}")
                continue
        
        # Copy labels if requested
        if copy_labels:
            self.copy_labels()
        
        print(f"Processing complete! Processed {processed_count} images")
        print(f"Processed images saved to: {self.output_dir / 'images'}")
        
        # Update dataset configuration
        self.update_dataset_config()
    
    def update_dataset_config(self):
        """Update dataset.yaml with processed dataset paths"""
        config_path = self.input_dir.parent / "dataset.yaml"
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            # Update paths to point to processed dataset
            config['path'] = str(self.output_dir)
            config['train'] = 'images'
            config['val'] = 'images'
            
            # Save updated config
            with open(config_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False)
            
            print(f"Updated {config_path} with processed dataset paths")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Preprocess microplastic detection dataset")
    parser.add_argument("--input", "-i", default="data", help="Input dataset directory")
    parser.add_argument("--output", "-o", default="data_processed", help="Output dataset directory")
    parser.add_argument("--method", "-m", default="otsu", 
                       choices=["otsu", "adaptive", "combined"],
                       help="Preprocessing method")
    parser.add_argument("--no-labels", action="store_true", 
                       help="Don't copy label files")
    
    args = parser.parse_args()
    
    print("Microplastic Detection - Dataset Preprocessing")
    print("=" * 50)
    print(f"Input directory: {args.input}")
    print(f"Output directory: {args.output}")
    print(f"Method: {args.method}")
    
    # Create preprocessor
    preprocessor = MicroplasticPreprocessor(args.input, args.output)
    
    # Process dataset
    preprocessor.process_dataset(
        method=args.method,
        copy_labels=not args.no_labels
    )
    
    print("\nPreprocessing completed successfully!")

if __name__ == "__main__":
    main()
