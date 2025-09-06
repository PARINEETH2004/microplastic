package com.microplastic.detection;

import android.Manifest;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.os.Bundle;
import android.util.Log;
import android.view.View;
import android.widget.*;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.*;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.content.ContextCompat;
import androidx.lifecycle.LifecycleOwner;

import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Main Activity for Microplastic Detection App
 * Java equivalent of MainActivity.kt
 */
public class MainActivity extends AppCompatActivity {
    
    private PreviewView cameraPreview;
    private View detectionOverlay;
    private TextView detectionStatus;
    private Switch detectionToggle;
    private LinearLayout detectionInfo;
    private TextView detectionCount;
    private TextView detectionConfidence;
    private Button switchCameraBtn;
    private Button capturePhotoBtn;
    private RadioButton fp16Radio;
    private RadioButton int8Radio;
    private ProgressBar loadingIndicator;
    
    private ProcessCameraProvider cameraProvider;
    private Camera camera;
    private ImageAnalysis imageAnalyzer;
    private ExecutorService cameraExecutor = Executors.newSingleThreadExecutor();
    
    private Detector detector;
    private boolean isDetectionEnabled = true;
    private int currentLensFacing = CameraSelector.LENS_FACING_BACK;
    private List<Detector.Detection> currentDetections;
    
    private final ActivityResultLauncher<String> requestPermissionLauncher =
        registerForActivityResult(new ActivityResultContracts.RequestPermission(), isGranted -> {
            if (isGranted) {
                startCamera();
            } else {
                showPermissionDeniedDialog();
            }
        });
    
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);
        
        initializeViews();
        setupClickListeners();
        initializeDetector();
        
        if (allPermissionsGranted()) {
            startCamera();
        } else {
            requestCameraPermission();
        }
    }
    
    private void initializeViews() {
        cameraPreview = findViewById(R.id.camera_preview);
        detectionOverlay = findViewById(R.id.detection_overlay);
        detectionStatus = findViewById(R.id.detection_status);
        detectionToggle = findViewById(R.id.detection_toggle);
        detectionInfo = findViewById(R.id.detection_info);
        detectionCount = findViewById(R.id.detection_count);
        detectionConfidence = findViewById(R.id.detection_confidence);
        switchCameraBtn = findViewById(R.id.switch_camera_btn);
        capturePhotoBtn = findViewById(R.id.capture_photo_btn);
        fp16Radio = findViewById(R.id.fp16_radio);
        int8Radio = findViewById(R.id.int8_radio);
        loadingIndicator = findViewById(R.id.loading_indicator);
        
        // Set up radio button group
        RadioGroup modelGroup = new RadioGroup(this);
        modelGroup.addView(fp16Radio);
        modelGroup.addView(int8Radio);
        fp16Radio.setChecked(true);
    }
    
    private void setupClickListeners() {
        detectionToggle.setOnCheckedChangeListener((buttonView, isChecked) -> {
            isDetectionEnabled = isChecked;
            detectionStatus.setText(isChecked ? 
                getString(R.string.detecting) : getString(R.string.no_detections));
            detectionInfo.setVisibility(isChecked ? View.VISIBLE : View.GONE);
        });
        
        switchCameraBtn.setOnClickListener(v -> switchCamera());
        capturePhotoBtn.setOnClickListener(v -> capturePhoto());
        
        fp16Radio.setOnCheckedChangeListener((buttonView, isChecked) -> {
            if (isChecked) {
                loadModel(Detector.ModelType.FP16);
            }
        });
        
        int8Radio.setOnCheckedChangeListener((buttonView, isChecked) -> {
            if (isChecked) {
                loadModel(Detector.ModelType.INT8);
            }
        });
    }
    
    private void initializeDetector() {
        detector = new Detector(this);
        loadModel(Detector.ModelType.FP16);
    }
    
    private void loadModel(Detector.ModelType modelType) {
        loadingIndicator.setVisibility(View.VISIBLE);
        detectionStatus.setText(getString(R.string.model_loading));
        
        new Thread(() -> {
            boolean success = detector.loadModel(modelType);
            
            runOnUiThread(() -> {
                loadingIndicator.setVisibility(View.GONE);
                if (success) {
                    detectionStatus.setText(getString(R.string.model_loaded));
                    Log.d(TAG, "Model loaded successfully: " + modelType);
                } else {
                    detectionStatus.setText(getString(R.string.model_error));
                    Log.e(TAG, "Failed to load model: " + modelType);
                }
            });
        }).start();
    }
    
    private boolean allPermissionsGranted() {
        return ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) 
            == PackageManager.PERMISSION_GRANTED;
    }
    
    private void requestCameraPermission() {
        requestPermissionLauncher.launch(Manifest.permission.CAMERA);
    }
    
    private void showPermissionDeniedDialog() {
        Toast.makeText(this, getString(R.string.camera_permission_required), Toast.LENGTH_LONG).show();
    }
    
    private void startCamera() {
        ProcessCameraProvider.getInstance(this).addListener(() -> {
            try {
                cameraProvider = ProcessCameraProvider.getInstance(this).get();
                bindCameraUseCases();
            } catch (Exception e) {
                Log.e(TAG, "Camera provider initialization failed", e);
            }
        }, ContextCompat.getMainExecutor(this));
    }
    
    private void bindCameraUseCases() {
        if (cameraProvider == null) return;
        
        Preview preview = new Preview.Builder().build();
        preview.setSurfaceProvider(cameraPreview.getSurfaceProvider());
        
        CameraSelector cameraSelector = new CameraSelector.Builder()
            .requireLensFacing(currentLensFacing)
            .build();
        
        imageAnalyzer = new ImageAnalysis.Builder()
            .setTargetResolution(new android.util.Size(640, 640))
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build();
        imageAnalyzer.setAnalyzer(cameraExecutor, new ImageAnalyzer());
        
        try {
            cameraProvider.unbindAll();
            camera = cameraProvider.bindToLifecycle(
                (LifecycleOwner) this, cameraSelector, preview, imageAnalyzer
            );
        } catch (Exception exc) {
            Log.e(TAG, "Use case binding failed", exc);
        }
    }
    
    private void switchCamera() {
        currentLensFacing = (currentLensFacing == CameraSelector.LENS_FACING_BACK) ?
            CameraSelector.LENS_FACING_FRONT : CameraSelector.LENS_FACING_BACK;
        bindCameraUseCases();
    }
    
    private void capturePhoto() {
        Toast.makeText(this, "Photo captured!", Toast.LENGTH_SHORT).show();
    }
    
    private class ImageAnalyzer implements ImageAnalysis.Analyzer {
        @Override
        public void analyze(ImageProxy imageProxy) {
            if (!isDetectionEnabled || !detector.isModelLoaded()) {
                imageProxy.close();
                return;
            }
            
            Bitmap bitmap = imageProxyToBitmap(imageProxy);
            if (bitmap != null) {
                new Thread(() -> {
                    List<Detector.Detection> detections = detector.detect(bitmap);
                    
                    runOnUiThread(() -> {
                        updateDetectionUI(detections);
                        // Note: DetectionOverlayView functionality would be implemented here
                        // For now, we'll just update the UI with detection counts
                    });
                }).start();
            }
            
            imageProxy.close();
        }
        
        private Bitmap imageProxyToBitmap(ImageProxy imageProxy) {
            // Implementation for converting ImageProxy to Bitmap
            // This is a simplified version - in practice, you'd need proper YUV to RGB conversion
            return null; // Placeholder
        }
    }
    
    private void updateDetectionUI(List<Detector.Detection> detections) {
        currentDetections = detections;
        
        if (detections.isEmpty()) {
            detectionCount.setText(getString(R.string.no_detections));
            detectionConfidence.setText("");
        } else {
            detectionCount.setText(getString(R.string.detections_found, detections.size()));
            
            double avgConfidence = 0.0;
            if (!detections.isEmpty()) {
                double sum = 0.0;
                for (Detector.Detection d : detections) {
                    sum += d.confidence;
                }
                avgConfidence = sum / detections.size();
            }
            detectionConfidence.setText(getString(R.string.confidence, avgConfidence * 100));
        }
    }
    
    @Override
    protected void onDestroy() {
        super.onDestroy();
        cameraExecutor.shutdown();
        detector.release();
    }
    
    private static final String TAG = "MainActivity";
}

/**
 * Custom view for drawing detection overlays
 * Java equivalent of DetectionOverlayView in Kotlin
 */
class DetectionOverlayView extends View {
    private Paint paint = new Paint();
    private Paint textPaint = new Paint();
    private Paint backgroundPaint = new Paint();
    
    private List<Detector.Detection> detections;
    
    public DetectionOverlayView(android.content.Context context) {
        super(context);
        
        paint.setColor(Color.GREEN);
        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(4f);
        paint.setTextSize(32f);
        
        textPaint.setColor(Color.WHITE);
        textPaint.setTextSize(32f);
        textPaint.setAntiAlias(true);
        
        backgroundPaint.setColor(Color.parseColor("#80000000"));
        backgroundPaint.setStyle(Paint.Style.FILL);
        
        detections = new java.util.ArrayList<>();
    }
    
    public void setDetections(List<Detector.Detection> detections) {
        this.detections = detections;
        invalidate();
    }
    
    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        
        for (Detector.Detection detection : detections) {
            // Draw bounding box
            canvas.drawRect(detection.boundingBox, paint);
            
            // Draw label background
            String label = detection.className + " " + (int)(detection.confidence * 100) + "%";
            android.graphics.Rect textBounds = new android.graphics.Rect();
            textPaint.getTextBounds(label, 0, label.length(), textBounds);
            
            RectF labelRect = new RectF(
                detection.boundingBox.left,
                detection.boundingBox.top - textBounds.height() - 8,
                detection.boundingBox.left + textBounds.width() + 16,
                detection.boundingBox.top
            );
            
            canvas.drawRect(labelRect, backgroundPaint);
            canvas.drawText(
                label,
                detection.boundingBox.left + 8,
                detection.boundingBox.top - 4,
                textPaint
            );
        }
    }
}
