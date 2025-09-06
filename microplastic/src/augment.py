#!/usr/bin/env python3
"""
Data Augmentation Script for Microplastic Detection
Uses Albumentations to expand dataset from 3k to 10k images
"""

import os
import cv2
import yaml
import random
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
import albumentations as A
from albumentations.pytorch import ToTensorV2
import shutil
from tqdm import tqdm

class MicroplasticAugmenter:
    """Data augmentation class for microplastic detection dataset"""
    
    def __init__(self, source_dir: str, target_dir: str, target_count: int = 10000):
        self.source_dir = Path(source_dir)
        self.target_dir = Path(target_dir)
        self.target_count = target_count
        
        # Create target directories
        self.target_dir.mkdir(parents=True, exist_ok=True)
        (self.target_dir / "images").mkdir(exist_ok=True)
        (self.target_dir / "labels").mkdir(exist_ok=True)
        
        # Define augmentation pipeline
        self.augmentation_pipeline = A.Compose([
            # Geometric transformations
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.Rotate(limit=45, p=0.7),
            A.Transpose(p=0.3),
            
            # Scale and crop
            A.RandomScale(scale_limit=0.2, p=0.5),
            A.RandomCrop(height=640, width=640, p=0.3),
            A.Resize(height=640, width=640, p=1.0),
            
            # Color and brightness adjustments
            A.RandomBrightnessContrast(
                brightness_limit=0.3, 
                contrast_limit=0.3, 
                p=0.7
            ),
            A.HueSaturationValue(
                hue_shift_limit=20,
                sat_shift_limit=30,
                val_shift_limit=20,
                p=0.5
            ),
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
            
            # Noise and blur
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            A.MotionBlur(blur_limit=7, p=0.2),
            
            # Weather effects (simulate different lighting conditions)
            A.RandomRain(
                slant_lower=-10,
                slant_upper=10,
                drop_length=20,
                drop_width=1,
                drop_color=(200, 200, 200),
                blur_value=0,
                brightness_coefficient=0.7,
                rain_type="drizzle",
                p=0.1
            ),
            A.RandomShadow(
                shadow_roi=(0, 0.5, 1, 1),
                num_shadows_lower=1,
                num_shadows_upper=2,
                shadow_dimension=5,
                p=0.2
            ),
            
            # Elastic and perspective transforms
            A.ElasticTransform(
                alpha=1,
                sigma=50,
                alpha_affine=50,
                p=0.3
            ),
            A.Perspective(scale=(0.05, 0.1), p=0.2),
            
            # Grid distortion
            A.GridDistortion(
                num_steps=5,
                distort_limit=0.3,
                p=0.2
            ),
            
            # Optical distortion
            A.OpticalDistortion(
                distort_limit=0.05,
                shift_limit=0.05,
                p=0.2
            ),
            
            # Cutout and CoarseDropout
            A.CoarseDropout(
                max_holes=8,
                max_height=32,
                max_width=32,
                min_holes=1,
                min_height=8,
                min_width=8,
                fill_value=0,
                p=0.3
            ),
            
            # Normalize for YOLO format
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                p=1.0
            )
        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels'],
            min_visibility=0.1
        ))
    
    def load_yolo_annotations(self, label_path: Path) -> Tuple[List, List]:
        """Load YOLO format annotations"""
        boxes = []
        class_labels = []
        
        if not label_path.exists():
            return boxes, class_labels
            
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    boxes.append([x_center, y_center, width, height])
                    class_labels.append(class_id)
        
        return boxes, class_labels
    
    def save_yolo_annotations(self, boxes: List, class_labels: List, label_path: Path):
        """Save annotations in YOLO format"""
        with open(label_path, 'w') as f:
            for box, class_id in zip(boxes, class_labels):
                x_center, y_center, width, height = box
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
    
    def augment_image(self, image_path: Path, label_path: Path, output_prefix: str) -> int:
        """Augment a single image and its annotations"""
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Warning: Could not load image {image_path}")
            return 0
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load annotations
        boxes, class_labels = self.load_yolo_annotations(label_path)
        
        # Apply augmentation
        augmented = self.augmentation_pipeline(
            image=image,
            bboxes=boxes,
            class_labels=class_labels
        )
        
        # Save augmented image
        aug_image = augmented['image']
        if isinstance(aug_image, np.ndarray):
            # Denormalize if normalized
            if aug_image.dtype == np.float32:
                aug_image = (aug_image * 255).astype(np.uint8)
            
            aug_image = cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
            output_image_path = self.target_dir / "images" / f"{output_prefix}.jpg"
            cv2.imwrite(str(output_image_path), aug_image)
        
        # Save augmented annotations
        aug_boxes = augmented['bboxes']
        aug_class_labels = augmented['class_labels']
        output_label_path = self.target_dir / "labels" / f"{output_prefix}.txt"
        self.save_yolo_annotations(aug_boxes, aug_class_labels, output_label_path)
        
        return 1
    
    def copy_original_data(self):
        """Copy original images and labels to target directory"""
        print("Copying original data...")
        
        # Copy images
        source_images = self.source_dir / "images"
        target_images = self.target_dir / "images"
        
        if source_images.exists():
            for img_file in tqdm(source_images.glob("*.jpg"), desc="Copying images"):
                shutil.copy2(img_file, target_images)
        
        # Copy labels
        source_labels = self.source_dir / "labels"
        target_labels = self.target_dir / "labels"
        
        if source_labels.exists():
            for label_file in tqdm(source_labels.glob("*.txt"), desc="Copying labels"):
                shutil.copy2(label_file, target_labels)
    
    def augment_dataset(self):
        """Main augmentation process"""
        print(f"Starting augmentation: target {self.target_count} images")
        
        # Copy original data first
        self.copy_original_data()
        
        # Get list of original images
        source_images = self.source_dir / "images"
        if not source_images.exists():
            print(f"Error: Source images directory {source_images} not found")
            return
        
        image_files = list(source_images.glob("*.jpg"))
        if not image_files:
            print("No .jpg images found in source directory")
            return
        
        print(f"Found {len(image_files)} original images")
        
        # Calculate how many augmentations per image
        current_count = len(image_files)
        remaining_count = self.target_count - current_count
        augs_per_image = max(1, remaining_count // len(image_files))
        
        print(f"Will generate {augs_per_image} augmentations per image")
        
        # Generate augmentations
        augmentation_count = 0
        for img_file in tqdm(image_files, desc="Augmenting images"):
            label_file = self.source_dir / "labels" / f"{img_file.stem}.txt"
            
            for i in range(augs_per_image):
                if augmentation_count >= remaining_count:
                    break
                
                output_prefix = f"{img_file.stem}_aug_{i:03d}"
                success = self.augment_image(img_file, label_file, output_prefix)
                augmentation_count += success
            
            if augmentation_count >= remaining_count:
                break
        
        print(f"Augmentation complete! Generated {augmentation_count} new images")
        print(f"Total images: {current_count + augmentation_count}")
        
        # Update dataset.yaml
        self.update_dataset_yaml()
    
    def update_dataset_yaml(self):
        """Update dataset.yaml with new paths"""
        yaml_path = self.source_dir.parent / "dataset.yaml"
        if yaml_path.exists():
            with open(yaml_path, 'r') as f:
                config = yaml.safe_load(f)
            
            # Update paths to point to augmented dataset
            config['path'] = str(self.target_dir)
            config['train'] = 'images'
            config['val'] = 'images'  # For simplicity, using same directory
            
            # Save updated config
            with open(yaml_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False)
            
            print(f"Updated {yaml_path} with augmented dataset paths")

def main():
    """Main function"""
    # Configuration
    SOURCE_DIR = "data"  # Original dataset directory
    TARGET_DIR = "data_augmented"  # Augmented dataset directory
    TARGET_COUNT = 10000  # Target number of images
    
    print("Microplastic Detection - Data Augmentation")
    print("=" * 50)
    
    # Create augmenter
    augmenter = MicroplasticAugmenter(SOURCE_DIR, TARGET_DIR, TARGET_COUNT)
    
    # Run augmentation
    augmenter.augment_dataset()
    
    print("\nAugmentation completed successfully!")
    print(f"Augmented dataset saved to: {TARGET_DIR}")

if __name__ == "__main__":
    main()

