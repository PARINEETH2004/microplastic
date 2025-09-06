package com.microplastic.detection

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min

/**
 * Microplastic detection using TensorFlow Lite
 * Supports both FP16 and INT8 quantized models
 */
class Detector(private val context: Context) {
    
    private var interpreter: Interpreter? = null
    private var modelType: ModelType = ModelType.FP16
    private var isModelLoaded = false
    
    // Model configuration
    private val inputSize = 640
    private val numClasses = 1
    private val confidenceThreshold = 0.5f
    private val iouThreshold = 0.45f
    private val maxDetections = 100
    
    // Input and output buffers
    private var inputBuffer: ByteBuffer? = null
    private var outputBuffer: Array<Array<FloatArray>>? = null
    
    enum class ModelType {
        FP16, INT8
    }
    
    data class Detection(
        val boundingBox: RectF,
        val confidence: Float,
        val classId: Int,
        val className: String = "microplastic"
    )
    
    /**
     * Load TFLite model
     */
    fun loadModel(modelType: ModelType): Boolean {
        return try {
            this.modelType = modelType
            val modelPath = when (modelType) {
                ModelType.FP16 -> "microplastic_fp16.tflite"
                ModelType.INT8 -> "microplastic_int8.tflite"
            }
            
            val modelBuffer = loadModelFile(modelPath)
            val options = Interpreter.Options().apply {
                // Enable GPU acceleration if available
                val compatList = CompatibilityList()
                if (compatList.isDelegateSupportedOnThisDevice) {
                    val gpuDelegate = GpuDelegate(compatList.bestOptionsForThisDevice)
                    addDelegate(gpuDelegate)
                }
                // Set number of threads
                setNumThreads(4)
            }
            
            interpreter = Interpreter(modelBuffer, options)
            
            // Initialize input and output buffers
            initializeBuffers()
            
            isModelLoaded = true
            true
        } catch (e: Exception) {
            e.printStackTrace()
            false
        }
    }
    
    /**
     * Load model file from assets
     */
    private fun loadModelFile(modelPath: String): MappedByteBuffer {
        val fileDescriptor = context.assets.openFd(modelPath)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = fileDescriptor.startOffset
        val declaredLength = fileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }
    
    /**
     * Initialize input and output buffers
     */
    private fun initializeBuffers() {
        // Input buffer: [1, 640, 640, 3]
        inputBuffer = ByteBuffer.allocateDirect(4 * inputSize * inputSize * 3)
        inputBuffer?.order(ByteOrder.nativeOrder())
        
        // Output buffer: [1, 25200, 85] (YOLOv8 output format)
        // 25200 = 80*80 + 40*40 + 20*20 (multi-scale detection)
        // 85 = 4 (bbox) + 1 (objectness) + 80 (classes) - simplified to 6 for single class
        outputBuffer = Array(1) { Array(25200) { FloatArray(6) } }
    }
    
    /**
     * Detect microplastics in image
     */
    fun detect(bitmap: Bitmap): List<Detection> {
        if (!isModelLoaded || interpreter == null) {
            return emptyList()
        }
        
        return try {
            // Preprocess image
            val processedBitmap = preprocessImage(bitmap)
            
            // Run inference
            val detections = runInference(processedBitmap)
            
            // Post-process results
            postProcessDetections(detections, bitmap.width, bitmap.height)
        } catch (e: Exception) {
            e.printStackTrace()
            emptyList()
        }
    }
    
    /**
     * Preprocess image for YOLO input
     */
    private fun preprocessImage(bitmap: Bitmap): Bitmap {
        // Resize to model input size
        val resizedBitmap = Bitmap.createScaledBitmap(bitmap, inputSize, inputSize, true)
        
        // Convert to RGB and normalize
        val pixels = IntArray(inputSize * inputSize)
        resizedBitmap.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
        
        inputBuffer?.rewind()
        for (pixel in pixels) {
            val r = ((pixel shr 16) and 0xFF) / 255.0f
            val g = ((pixel shr 8) and 0xFF) / 255.0f
            val b = (pixel and 0xFF) / 255.0f
            
            inputBuffer?.putFloat(r)
            inputBuffer?.putFloat(g)
            inputBuffer?.putFloat(b)
        }
        
        return resizedBitmap
    }
    
    /**
     * Run TensorFlow Lite inference
     */
    private fun runInference(bitmap: Bitmap): Array<Array<FloatArray>> {
        inputBuffer?.rewind()
        interpreter?.run(inputBuffer, outputBuffer)
        return outputBuffer ?: emptyArray()
    }
    
    /**
     * Post-process detection results
     */
    private fun postProcessDetections(
        rawDetections: Array<Array<FloatArray>>,
        imageWidth: Int,
        imageHeight: Int
    ): List<Detection> {
        val detections = mutableListOf<Detection>()
        
        if (rawDetections.isEmpty() || rawDetections[0].isEmpty()) {
            return detections
        }
        
        val detectionArray = rawDetections[0]
        
        for (detection in detectionArray) {
            if (detection.size < 6) continue
            
            val xCenter = detection[0]
            val yCenter = detection[1]
            val width = detection[2]
            val height = detection[3]
            val confidence = detection[4]
            val classScore = detection[5]
            
            val finalConfidence = confidence * classScore
            
            if (finalConfidence >= confidenceThreshold) {
                // Convert from normalized coordinates to pixel coordinates
                val left = (xCenter - width / 2) * imageWidth
                val top = (yCenter - height / 2) * imageHeight
                val right = (xCenter + width / 2) * imageWidth
                val bottom = (yCenter + height / 2) * imageHeight
                
                val boundingBox = RectF(
                    max(0f, left),
                    max(0f, top),
                    min(imageWidth.toFloat(), right),
                    min(imageHeight.toFloat(), bottom)
                )
                
                detections.add(
                    Detection(
                        boundingBox = boundingBox,
                        confidence = finalConfidence,
                        classId = 0,
                        className = "microplastic"
                    )
                )
            }
        }
        
        // Apply Non-Maximum Suppression
        return applyNMS(detections)
    }
    
    /**
     * Apply Non-Maximum Suppression to remove duplicate detections
     */
    private fun applyNMS(detections: List<Detection>): List<Detection> {
        val sortedDetections = detections.sortedByDescending { it.confidence }
        val selectedDetections = mutableListOf<Detection>()
        
        for (detection in sortedDetections) {
            var shouldAdd = true
            
            for (selected in selectedDetections) {
                val iou = calculateIoU(detection.boundingBox, selected.boundingBox)
                if (iou > iouThreshold) {
                    shouldAdd = false
                    break
                }
            }
            
            if (shouldAdd) {
                selectedDetections.add(detection)
                if (selectedDetections.size >= maxDetections) {
                    break
                }
            }
        }
        
        return selectedDetections
    }
    
    /**
     * Calculate Intersection over Union (IoU) between two bounding boxes
     */
    private fun calculateIoU(box1: RectF, box2: RectF): Float {
        val intersection = RectF.intersects(box1, box2)
        if (!intersection) return 0f
        
        val intersectionArea = max(0f, min(box1.right, box2.right) - max(box1.left, box2.left)) *
                max(0f, min(box1.bottom, box2.bottom) - max(box1.top, box2.top))
        
        val box1Area = (box1.right - box1.left) * (box1.bottom - box1.top)
        val box2Area = (box2.right - box2.left) * (box2.bottom - box2.top)
        val unionArea = box1Area + box2Area - intersectionArea
        
        return if (unionArea > 0) intersectionArea / unionArea else 0f
    }
    
    /**
     * Check if model is loaded
     */
    fun isModelLoaded(): Boolean = isModelLoaded
    
    /**
     * Get current model type
     */
    fun getModelType(): ModelType = modelType
    
    /**
     * Release resources
     */
    fun release() {
        interpreter?.close()
        interpreter = null
        isModelLoaded = false
    }
}
