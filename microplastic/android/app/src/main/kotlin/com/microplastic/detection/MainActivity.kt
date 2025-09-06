package com.microplastic.detection

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.os.Bundle
import android.util.Log
import android.view.View
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {
    
    private lateinit var cameraPreview: PreviewView
    private lateinit var detectionOverlay: View
    private lateinit var detectionStatus: TextView
    private lateinit var detectionToggle: Switch
    private lateinit var detectionInfo: LinearLayout
    private lateinit var detectionCount: TextView
    private lateinit var detectionConfidence: TextView
    private lateinit var switchCameraBtn: Button
    private lateinit var capturePhotoBtn: Button
    private lateinit var fp16Radio: RadioButton
    private lateinit var int8Radio: RadioButton
    private lateinit var loadingIndicator: ProgressBar
    
    private var cameraProvider: ProcessCameraProvider? = null
    private var camera: Camera? = null
    private var imageAnalyzer: ImageAnalysis? = null
    private var cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    
    private lateinit var detector: Detector
    private var isDetectionEnabled = true
    private var currentLensFacing = CameraSelector.LENS_FACING_BACK
    private var currentDetections = emptyList<Detector.Detection>()
    
    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted: Boolean ->
        if (isGranted) {
            startCamera()
        } else {
            showPermissionDeniedDialog()
        }
    }
    
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        
        initializeViews()
        setupClickListeners()
        initializeDetector()
        
        if (allPermissionsGranted()) {
            startCamera()
        } else {
            requestCameraPermission()
        }
    }
    
    private fun initializeViews() {
        cameraPreview = findViewById(R.id.camera_preview)
        detectionOverlay = findViewById(R.id.detection_overlay)
        detectionStatus = findViewById(R.id.detection_status)
        detectionToggle = findViewById(R.id.detection_toggle)
        detectionInfo = findViewById(R.id.detection_info)
        detectionCount = findViewById(R.id.detection_count)
        detectionConfidence = findViewById(R.id.detection_confidence)
        switchCameraBtn = findViewById(R.id.switch_camera_btn)
        capturePhotoBtn = findViewById(R.id.capture_photo_btn)
        fp16Radio = findViewById(R.id.fp16_radio)
        int8Radio = findViewById(R.id.int8_radio)
        loadingIndicator = findViewById(R.id.loading_indicator)
        
        // Set up radio button group
        val modelGroup = RadioGroup(this)
        modelGroup.addView(fp16Radio)
        modelGroup.addView(int8Radio)
        fp16Radio.isChecked = true
    }
    
    private fun setupClickListeners() {
        detectionToggle.setOnCheckedChangeListener { _, isChecked ->
            isDetectionEnabled = isChecked
            detectionStatus.text = if (isChecked) getString(R.string.detecting) else getString(R.string.no_detections)
            detectionInfo.visibility = if (isChecked) View.VISIBLE else View.GONE
        }
        
        switchCameraBtn.setOnClickListener {
            switchCamera()
        }
        
        capturePhotoBtn.setOnClickListener {
            capturePhoto()
        }
        
        fp16Radio.setOnCheckedChangeListener { _, isChecked ->
            if (isChecked) {
                loadModel(Detector.ModelType.FP16)
            }
        }
        
        int8Radio.setOnCheckedChangeListener { _, isChecked ->
            if (isChecked) {
                loadModel(Detector.ModelType.INT8)
            }
        }
    }
    
    private fun initializeDetector() {
        detector = Detector(this)
        loadModel(Detector.ModelType.FP16)
    }
    
    private fun loadModel(modelType: Detector.ModelType) {
        loadingIndicator.visibility = View.VISIBLE
        detectionStatus.text = getString(R.string.model_loading)
        
        lifecycleScope.launch {
            val success = withContext(Dispatchers.IO) {
                detector.loadModel(modelType)
            }
            
            withContext(Dispatchers.Main) {
                loadingIndicator.visibility = View.GONE
                if (success) {
                    detectionStatus.text = getString(R.string.model_loaded)
                    Log.d(TAG, "Model loaded successfully: $modelType")
                } else {
                    detectionStatus.text = getString(R.string.model_error)
                    Log.e(TAG, "Failed to load model: $modelType")
                }
            }
        }
    }
    
    private fun allPermissionsGranted() = ContextCompat.checkSelfPermission(
        this, Manifest.permission.CAMERA
    ) == PackageManager.PERMISSION_GRANTED
    
    private fun requestCameraPermission() {
        requestPermissionLauncher.launch(Manifest.permission.CAMERA)
    }
    
    private fun showPermissionDeniedDialog() {
        Toast.makeText(this, getString(R.string.camera_permission_required), Toast.LENGTH_LONG).show()
    }
    
    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        
        cameraProviderFuture.addListener({
            cameraProvider = cameraProviderFuture.get()
            bindCameraUseCases()
        }, ContextCompat.getMainExecutor(this))
    }
    
    private fun bindCameraUseCases() {
        val cameraProvider = cameraProvider ?: return
        
        val preview = Preview.Builder()
            .build()
            .also {
                it.setSurfaceProvider(cameraPreview.surfaceProvider)
            }
        
        val cameraSelector = CameraSelector.Builder()
            .requireLensFacing(currentLensFacing)
            .build()
        
        imageAnalyzer = ImageAnalysis.Builder()
            .setTargetResolution(android.util.Size(640, 640))
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build()
            .also {
                it.setAnalyzer(cameraExecutor, ImageAnalyzer())
            }
        
        try {
            cameraProvider.unbindAll()
            camera = cameraProvider.bindToLifecycle(
                this, cameraSelector, preview, imageAnalyzer
            )
        } catch (exc: Exception) {
            Log.e(TAG, "Use case binding failed", exc)
        }
    }
    
    private fun switchCamera() {
        currentLensFacing = if (currentLensFacing == CameraSelector.LENS_FACING_BACK) {
            CameraSelector.LENS_FACING_FRONT
        } else {
            CameraSelector.LENS_FACING_BACK
        }
        bindCameraUseCases()
    }
    
    private fun capturePhoto() {
        // Implement photo capture functionality
        Toast.makeText(this, "Photo captured!", Toast.LENGTH_SHORT).show()
    }
    
    private inner class ImageAnalyzer : ImageAnalysis.Analyzer {
        override fun analyze(imageProxy: ImageProxy) {
            if (!isDetectionEnabled || !detector.isModelLoaded()) {
                imageProxy.close()
                return
            }
            
            val bitmap = imageProxyToBitmap(imageProxy)
            if (bitmap != null) {
                lifecycleScope.launch {
                    val detections = withContext(Dispatchers.IO) {
                        detector.detect(bitmap)
                    }
                    
                    withContext(Dispatchers.Main) {
                        updateDetectionUI(detections)
                        // Note: DetectionOverlayView functionality would be implemented here
                        // For now, we'll just update the UI with detection counts
                    }
                }
            }
            
            imageProxy.close()
        }
        
        private fun imageProxyToBitmap(imageProxy: ImageProxy): Bitmap? {
            val buffer = imageProxy.planes[0].buffer
            val pixelStride = imageProxy.planes[0].pixelStride
            val rowStride = imageProxy.planes[0].rowStride
            val rowPadding = rowStride - pixelStride * imageProxy.width
            
            val bitmap = Bitmap.createBitmap(
                imageProxy.width + rowPadding / pixelStride,
                imageProxy.height,
                Bitmap.Config.ARGB_8888
            )
            bitmap.copyPixelsFromBuffer(buffer)
            
            return if (rowPadding == 0) {
                bitmap
            } else {
                Bitmap.createBitmap(bitmap, 0, 0, imageProxy.width, imageProxy.height)
            }
        }
    }
    
    private fun updateDetectionUI(detections: List<Detector.Detection>) {
        currentDetections = detections
        
        if (detections.isEmpty()) {
            detectionCount.text = getString(R.string.no_detections)
            detectionConfidence.text = ""
        } else {
            detectionCount.text = getString(R.string.detections_found, detections.size)
            
            val avgConfidence = detections.map { it.confidence }.average()
            detectionConfidence.text = getString(R.string.confidence, avgConfidence * 100)
        }
    }
    
    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        detector.release()
    }
    
    companion object {
        private const val TAG = "MainActivity"
    }
}

/**
 * Custom view for drawing detection overlays
 */
class DetectionOverlayView(context: android.content.Context) : View(context) {
    private val paint = Paint().apply {
        color = Color.GREEN
        style = Paint.Style.STROKE
        strokeWidth = 4f
        textSize = 32f
    }
    
    private val textPaint = Paint().apply {
        color = Color.WHITE
        textSize = 32f
        isAntiAlias = true
    }
    
    private val backgroundPaint = Paint().apply {
        color = Color.parseColor("#80000000")
        style = Paint.Style.FILL
    }
    
    private var detections = emptyList<Detector.Detection>()
    
    fun setDetections(detections: List<Detector.Detection>) {
        this.detections = detections
        invalidate()
    }
    
    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        
        for (detection in detections) {
            // Draw bounding box
            canvas.drawRect(detection.boundingBox, paint)
            
            // Draw label background
            val label = "${detection.className} ${(detection.confidence * 100).toInt()}%"
            val textBounds = android.graphics.Rect()
            textPaint.getTextBounds(label, 0, label.length, textBounds)
            
            val labelRect = RectF(
                detection.boundingBox.left,
                detection.boundingBox.top - textBounds.height() - 8,
                detection.boundingBox.left + textBounds.width() + 16,
                detection.boundingBox.top
            )
            
            canvas.drawRect(labelRect, backgroundPaint)
            canvas.drawText(
                label,
                detection.boundingBox.left + 8,
                detection.boundingBox.top - 4,
                textPaint
            )
        }
    }
}
