package com.microplastic.detection;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.RectF;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.gpu.CompatibilityList;
import org.tensorflow.lite.gpu.GpuDelegate;

import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;

/**
 * Microplastic detection using TensorFlow Lite
 * Supports both FP16 and INT8 quantized models
 * Java equivalent of Detector.kt
 */
public class Detector {
    
    private Context context;
    private Interpreter interpreter;
    private ModelType modelType = ModelType.FP16;
    private boolean isModelLoaded = false;
    
    // Model configuration
    private static final int INPUT_SIZE = 640;
    private static final int NUM_CLASSES = 1;
    private static final float CONFIDENCE_THRESHOLD = 0.5f;
    private static final float IOU_THRESHOLD = 0.45f;
    private static final int MAX_DETECTIONS = 100;
    
    // Input and output buffers
    private ByteBuffer inputBuffer;
    private float[][][] outputBuffer;
    
    public enum ModelType {
        FP16, INT8
    }
    
    public static class Detection {
        public final RectF boundingBox;
        public final float confidence;
        public final int classId;
        public final String className;
        
        public Detection(RectF boundingBox, float confidence, int classId, String className) {
            this.boundingBox = boundingBox;
            this.confidence = confidence;
            this.classId = classId;
            this.className = className;
        }
    }
    
    public Detector(Context context) {
        this.context = context;
    }
    
    /**
     * Load TFLite model
     */
    public boolean loadModel(ModelType modelType) {
        try {
            this.modelType = modelType;
            String modelPath = (modelType == ModelType.FP16) ? 
                "microplastic_fp16.tflite" : "microplastic_int8.tflite";
            
            MappedByteBuffer modelBuffer = loadModelFile(modelPath);
            Interpreter.Options options = new Interpreter.Options();
            
            // Enable GPU acceleration if available
            CompatibilityList compatList = new CompatibilityList();
            if (compatList.isDelegateSupportedOnThisDevice()) {
                GpuDelegate gpuDelegate = new GpuDelegate(compatList.bestOptionsForThisDevice);
                options.addDelegate(gpuDelegate);
            }
            
            // Set number of threads
            options.setNumThreads(4);
            
            interpreter = new Interpreter(modelBuffer, options);
            
            // Initialize input and output buffers
            initializeBuffers();
            
            isModelLoaded = true;
            return true;
        } catch (Exception e) {
            e.printStackTrace();
            return false;
        }
    }
    
    /**
     * Load model file from assets
     */
    private MappedByteBuffer loadModelFile(String modelPath) throws IOException {
        FileInputStream inputStream = new FileInputStream(
            context.getAssets().openFd(modelPath).getFileDescriptor()
        );
        FileChannel fileChannel = inputStream.getChannel();
        long startOffset = context.getAssets().openFd(modelPath).getStartOffset();
        long declaredLength = context.getAssets().openFd(modelPath).getDeclaredLength();
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength);
    }
    
    /**
     * Initialize input and output buffers
     */
    private void initializeBuffers() {
        // Input buffer: [1, 640, 640, 3]
        inputBuffer = ByteBuffer.allocateDirect(4 * INPUT_SIZE * INPUT_SIZE * 3);
        inputBuffer.order(ByteOrder.nativeOrder());
        
        // Output buffer: [1, 25200, 6]
        outputBuffer = new float[1][25200][6];
    }
    
    /**
     * Detect microplastics in image
     */
    public List<Detection> detect(Bitmap bitmap) {
        if (!isModelLoaded || interpreter == null) {
            return new ArrayList<>();
        }
        
        try {
            // Preprocess image
            Bitmap processedBitmap = preprocessImage(bitmap);
            
            // Run inference
            float[][][] detections = runInference(processedBitmap);
            
            // Post-process results
            return postProcessDetections(detections, bitmap.getWidth(), bitmap.getHeight());
        } catch (Exception e) {
            e.printStackTrace();
            return new ArrayList<>();
        }
    }
    
    /**
     * Preprocess image for YOLO input
     */
    private Bitmap preprocessImage(Bitmap bitmap) {
        // Resize to model input size
        Bitmap resizedBitmap = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true);
        
        // Convert to RGB and normalize
        int[] pixels = new int[INPUT_SIZE * INPUT_SIZE];
        resizedBitmap.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE);
        
        inputBuffer.rewind();
        for (int pixel : pixels) {
            float r = ((pixel >> 16) & 0xFF) / 255.0f;
            float g = ((pixel >> 8) & 0xFF) / 255.0f;
            float b = (pixel & 0xFF) / 255.0f;
            
            inputBuffer.putFloat(r);
            inputBuffer.putFloat(g);
            inputBuffer.putFloat(b);
        }
        
        return resizedBitmap;
    }
    
    /**
     * Run TensorFlow Lite inference
     */
    private float[][][] runInference(Bitmap bitmap) {
        inputBuffer.rewind();
        interpreter.run(inputBuffer, outputBuffer);
        return outputBuffer;
    }
    
    /**
     * Post-process detection results
     */
    private List<Detection> postProcessDetections(
            float[][][] rawDetections,
            int imageWidth,
            int imageHeight
    ) {
        List<Detection> detections = new ArrayList<>();
        
        if (rawDetections.length == 0 || rawDetections[0].length == 0) {
            return detections;
        }
        
        float[][] detectionArray = rawDetections[0];
        
        for (float[] detection : detectionArray) {
            if (detection.length < 6) continue;
            
            float xCenter = detection[0];
            float yCenter = detection[1];
            float width = detection[2];
            float height = detection[3];
            float confidence = detection[4];
            float classScore = detection[5];
            
            float finalConfidence = confidence * classScore;
            
            if (finalConfidence >= CONFIDENCE_THRESHOLD) {
                // Convert from normalized coordinates to pixel coordinates
                float left = (xCenter - width / 2) * imageWidth;
                float top = (yCenter - height / 2) * imageHeight;
                float right = (xCenter + width / 2) * imageWidth;
                float bottom = (yCenter + height / 2) * imageHeight;
                
                RectF boundingBox = new RectF(
                    Math.max(0f, left),
                    Math.max(0f, top),
                    Math.min(imageWidth, right),
                    Math.min(imageHeight, bottom)
                );
                
                detections.add(new Detection(
                    boundingBox,
                    finalConfidence,
                    0,
                    "microplastic"
                ));
            }
        }
        
        // Apply Non-Maximum Suppression
        return applyNMS(detections);
    }
    
    /**
     * Apply Non-Maximum Suppression to remove duplicate detections
     */
    private List<Detection> applyNMS(List<Detection> detections) {
        // Sort by confidence
        Collections.sort(detections, new Comparator<Detection>() {
            @Override
            public int compare(Detection a, Detection b) {
                return Float.compare(b.confidence, a.confidence);
            }
        });
        
        List<Detection> selectedDetections = new ArrayList<>();
        
        for (Detection detection : detections) {
            boolean shouldAdd = true;
            
            for (Detection selected : selectedDetections) {
                float iou = calculateIoU(detection.boundingBox, selected.boundingBox);
                if (iou > IOU_THRESHOLD) {
                    shouldAdd = false;
                    break;
                }
            }
            
            if (shouldAdd) {
                selectedDetections.add(detection);
                if (selectedDetections.size() >= MAX_DETECTIONS) {
                    break;
                }
            }
        }
        
        return selectedDetections;
    }
    
    /**
     * Calculate Intersection over Union (IoU) between two bounding boxes
     */
    private float calculateIoU(RectF box1, RectF box2) {
        if (!RectF.intersects(box1, box2)) return 0f;
        
        float intersectionArea = Math.max(0f, 
            Math.min(box1.right, box2.right) - Math.max(box1.left, box2.left)) *
            Math.max(0f, 
            Math.min(box1.bottom, box2.bottom) - Math.max(box1.top, box2.top));
        
        float box1Area = (box1.right - box1.left) * (box1.bottom - box1.top);
        float box2Area = (box2.right - box2.left) * (box2.bottom - box2.top);
        float unionArea = box1Area + box2Area - intersectionArea;
        
        return unionArea > 0 ? intersectionArea / unionArea : 0f;
    }
    
    /**
     * Check if model is loaded
     */
    public boolean isModelLoaded() {
        return isModelLoaded;
    }
    
    /**
     * Get current model type
     */
    public ModelType getModelType() {
        return modelType;
    }
    
    /**
     * Release resources
     */
    public void release() {
        if (interpreter != null) {
            interpreter.close();
            interpreter = null;
        }
        isModelLoaded = false;
    }
}
