package org.iitropar.yoloonnx

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.os.SystemClock
import android.util.Size
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.ComponentActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.InputStream
import java.io.OutputStream
import java.security.MessageDigest
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.zip.ZipInputStream

class MainActivity : ComponentActivity() {
    private val cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val modelExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private lateinit var statusView: TextView
    private lateinit var cameraButton: Button
    private lateinit var overlayView: DetectionOverlayView

    private var cameraProvider: ProcessCameraProvider? = null
    private var imageAnalysis: ImageAnalysis? = null
    private var detector: OnnxYoloDetector? = null
    private var classNames: List<String> = emptyList()
    private var cameraRunning = false
    private var loadingModel = false
    private val detectorLock = Any()

    private val modelPicker =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) loadModelBundle(uri)
        }

    private val cameraPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera()
            else setStatus("Camera permission is needed for live detection.")
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildInterface()
    }

    private fun buildInterface() {
        val density = resources.displayMetrics.density
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding((16 * density).toInt(), (12 * density).toInt(), (16 * density).toInt(), 0)
            setBackgroundColor(android.graphics.Color.rgb(18, 22, 30))
        }

        val title = TextView(this).apply {
            text = "YOLO11n on ONNX Runtime"
            textSize = 22f
            setTextColor(android.graphics.Color.WHITE)
        }
        root.addView(title)

        val controls = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val importButton = Button(this).apply {
            text = "Load model bundle"
            setOnClickListener {
                modelPicker.launch(arrayOf("application/zip", "application/octet-stream", "*/*"))
            }
        }
        controls.addView(importButton, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))

        cameraButton = Button(this).apply {
            text = "Start camera"
            isEnabled = false
            setOnClickListener {
                if (cameraRunning) stopCamera() else requestCameraAndStart()
            }
        }
        controls.addView(cameraButton, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        root.addView(controls)

        statusView = TextView(this).apply {
            text = "Select yolo11n_android_bundle.zip from the Colab export notebook."
            textSize = 14f
            setTextColor(android.graphics.Color.WHITE)
            setPadding(0, (6 * density).toInt(), 0, (8 * density).toInt())
        }
        root.addView(statusView)

        overlayView = DetectionOverlayView(this)
        root.addView(
            overlayView,
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f),
        )

        val legal = TextView(this).apply {
            text = "Ultralytics YOLO11n • AGPL-3.0 • View license and source"
            textSize = 12f
            setTextColor(android.graphics.Color.LTGRAY)
            gravity = Gravity.CENTER
            setPadding(0, (10 * density).toInt(), 0, (10 * density).toInt())
            setOnClickListener { showLicenseNotice() }
        }
        root.addView(legal)

        setContentView(root)
    }

    private fun showLicenseNotice() {
        android.app.AlertDialog.Builder(this)
            .setTitle("Open-source notices")
            .setMessage(
                "This demonstration is provided without warranty under GNU AGPL-3.0. " +
                    "The complete corresponding source code and license are available at:\n\n" +
                    "$SOURCE_URL\n\n" +
                    "The pretrained Ultralytics YOLO11n model has separate upstream terms. " +
                    "ONNX Runtime is MIT-licensed; AndroidX CameraX is Apache-2.0."
            )
            .setPositiveButton("OK", null)
            .show()
    }

    private fun loadModelBundle(uri: android.net.Uri) {
        if (loadingModel) return
        loadingModel = true
        cameraButton.isEnabled = false
        stopCamera()
        setStatus("Importing and checking the model bundle…")

        modelExecutor.execute {
            try {
                val imported = contentResolver.openInputStream(uri)?.use { input ->
                    readModelBundle(input)
                } ?: error("The selected model bundle could not be opened.")

                val newDetector = OnnxYoloDetector(
                    imported.modelFile.absolutePath,
                    imported.classNames,
                    imported.confidenceThreshold,
                    imported.iouThreshold,
                    imported.maxDetections,
                )
                synchronized(detectorLock) {
                    val oldDetector = detector
                    detector = newDetector
                    classNames = imported.classNames
                    oldDetector?.close()
                }

                runOnUiThread {
                    loadingModel = false
                    cameraButton.isEnabled = true
                    setStatus("Model ready: YOLO11n • 320 × 320 • 80 COCO classes • offline CPU inference")
                }
            } catch (error: Exception) {
                runOnUiThread {
                    loadingModel = false
                    cameraButton.isEnabled = detector != null
                    setStatus("Model load failed: ${error.message ?: error.javaClass.simpleName}")
                }
            }
        }
    }

    private fun readModelBundle(input: java.io.InputStream): ImportedModel {
        val modelFile = File(cacheDir, "yolo11n-${SystemClock.elapsedRealtimeNanos()}.onnx")
        val temporaryModel = File(cacheDir, "${modelFile.name}.pending")
        var labels: ModelLabels? = null
        var foundModel = false
        var totalBytes = 0L

        try {
            ZipInputStream(input.buffered()).use { archive ->
                while (true) {
                    val entry = archive.nextEntry ?: break
                    if (entry.isDirectory) {
                        archive.closeEntry()
                        continue
                    }

                    when (entry.name) {
                        MODEL_FILE_NAME -> {
                            if (foundModel) error("The bundle contains a duplicate model entry.")
                            temporaryModel.outputStream().use { output ->
                                val copied = copyWithLimit(archive, output, MAX_MODEL_BYTES)
                                totalBytes += copied
                            }
                            foundModel = true
                        }

                        LABELS_FILE_NAME -> {
                            if (labels != null) error("The bundle contains duplicate labels.")
                            val content = ByteArrayOutputStream()
                            totalBytes += copyWithLimit(archive, content, MAX_LABEL_BYTES)
                            labels = parseLabels(content.toString(Charsets.UTF_8.name()))
                        }

                        else -> error("Unexpected file in model bundle: ${entry.name}")
                    }
                    if (totalBytes > MAX_BUNDLE_BYTES) error("The model bundle is too large.")
                    archive.closeEntry()
                }
            }
        } catch (error: Exception) {
            temporaryModel.delete()
            throw error
        }

        if (!foundModel || !temporaryModel.isFile || temporaryModel.length() < MIN_MODEL_BYTES) {
            temporaryModel.delete()
            error("The ZIP must contain a valid $MODEL_FILE_NAME model.")
        }
        val verifiedLabels = labels
        if (verifiedLabels == null) {
            temporaryModel.delete()
            error("The ZIP must contain $LABELS_FILE_NAME with the 80 COCO class names.")
        }
        val digest = MessageDigest.getInstance("SHA-256")
        temporaryModel.inputStream().buffered().use { modelStream ->
            val buffer = ByteArray(COPY_BUFFER_SIZE)
            while (true) {
                val count = modelStream.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        val actualHash = digest.digest().joinToString("") {
            "%02x".format(it.toInt() and 0xFF)
        }
        if (actualHash != verifiedLabels.modelSha256) {
            temporaryModel.delete()
            error("The ONNX model fingerprint does not match its class-label contract.")
        }
        if (!temporaryModel.renameTo(modelFile)) {
            temporaryModel.delete()
            error("Could not save the selected ONNX model in the app's private storage.")
        }
        return ImportedModel(
            modelFile = modelFile,
            classNames = verifiedLabels.classNames,
            confidenceThreshold = verifiedLabels.confidenceThreshold,
            iouThreshold = verifiedLabels.iouThreshold,
            maxDetections = verifiedLabels.maxDetections,
        )
    }

    private fun parseLabels(json: String): ModelLabels {
        require(json.length <= MAX_LABEL_BYTES) { "The class-label file is too large." }
        val root = JSONObject(json)
        require(root.optString("architecture") == EXPECTED_ARCHITECTURE) {
            "This app expects a YOLO11n COCO model bundle."
        }
        require(root.optInt("imgsz") == OnnxYoloDetector.INPUT_SIZE) {
            "This app expects a model exported at ${OnnxYoloDetector.INPUT_SIZE} × " +
                "${OnnxYoloDetector.INPUT_SIZE}."
        }
        require(root.optString("output_layout") == EXPECTED_OUTPUT_LAYOUT) {
            "This app expects raw YOLO detection output with embedded NMS disabled."
        }
        val namesObject = root.optJSONObject("names")
            ?: error("The class-label file does not contain a names object.")
        val classNames = (0 until YoloPostprocessor.COCO_CLASS_COUNT).map { index ->
            require(namesObject.has(index.toString())) {
                "The class-label file is missing COCO class $index."
            }
            namesObject.getString(index.toString())
        }
        val modelSha256 = root.optString("onnx_sha256")
        require(modelSha256.matches(Regex("[0-9a-f]{64}"))) {
            "The class-label file does not contain a valid ONNX SHA-256 fingerprint."
        }
        val confidenceThreshold = root.optDouble("confidence_threshold", Double.NaN).toFloat()
        val iouThreshold = root.optDouble("iou_threshold", Double.NaN).toFloat()
        val maxDetections = root.optInt("max_detections", -1)
        require(confidenceThreshold in 0f..1f && iouThreshold in 0f..1f) {
            "The model contract contains invalid confidence or IoU thresholds."
        }
        require(maxDetections in 1..MAX_DETECTIONS) {
            "The model contract requests an unsupported maximum detection count."
        }
        return ModelLabels(
            classNames = classNames,
            modelSha256 = modelSha256,
            confidenceThreshold = confidenceThreshold,
            iouThreshold = iouThreshold,
            maxDetections = maxDetections,
        )
    }

    private fun copyWithLimit(
        input: InputStream,
        output: OutputStream,
        maximumBytes: Long,
    ): Long {
        val buffer = ByteArray(COPY_BUFFER_SIZE)
        var total = 0L
        while (true) {
            val count = input.read(buffer)
            if (count < 0) break
            total += count
            require(total <= maximumBytes) { "A file in the bundle exceeds its size limit." }
            output.write(buffer, 0, count)
        }
        return total
    }

    private fun requestCameraAndStart() {
        if (detector == null || loadingModel) {
            setStatus("Load a valid model bundle before starting the camera.")
            return
        }
        when {
            ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED -> startCamera()
            else -> cameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        if (cameraRunning || detector == null) return
        setStatus("Starting camera…")
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            try {
                val provider = providerFuture.get()
                val analysis = ImageAnalysis.Builder()
                    .setTargetResolution(Size(640, 480))
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build()
                analysis.setAnalyzer(cameraExecutor) { image ->
                    analyzeFrame(image)
                }

                provider.unbindAll()
                provider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    analysis,
                )
                cameraProvider = provider
                imageAnalysis = analysis
                cameraRunning = true
                cameraButton.text = "Stop camera"
                setStatus("Camera active. Inference runs locally on this device.")
            } catch (error: Exception) {
                cameraRunning = false
                cameraButton.text = "Start camera"
                setStatus("Could not start camera: ${error.message ?: error.javaClass.simpleName}")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun stopCamera() {
        imageAnalysis?.clearAnalyzer()
        cameraProvider?.unbindAll()
        imageAnalysis = null
        cameraRunning = false
        if (::cameraButton.isInitialized) {
            cameraButton.text = "Start camera"
            cameraButton.isEnabled = detector != null && !loadingModel
        }
    }

    private fun analyzeFrame(image: ImageProxy) {
        try {
            val bitmap = image.toUprightBitmap()
            val startedAt = SystemClock.elapsedRealtimeNanos()
            val result = synchronized(detectorLock) {
                detector?.let { it.detect(bitmap) to classNames }
            }
            if (result == null) {
                bitmap.recycle()
                return
            }
            val (detections, names) = result
            val elapsedMs = (SystemClock.elapsedRealtimeNanos() - startedAt) / 1_000_000f

            runOnUiThread {
                if (!isFinishing && !isDestroyed) {
                    overlayView.update(bitmap, detections, names)
                    statusView.text = String.format(
                        java.util.Locale.US,
                        "Objects: %d • Frame processing: %.1f ms • Device: CPU",
                        detections.size,
                        elapsedMs,
                    )
                } else {
                    bitmap.recycle()
                }
            }
        } catch (error: Exception) {
            runOnUiThread {
                if (!isFinishing && !isDestroyed) {
                    setStatus("Frame inference failed: ${error.message ?: error.javaClass.simpleName}")
                }
            }
        } finally {
            image.close()
        }
    }

    private fun ImageProxy.toUprightBitmap(): Bitmap {
        require(planes.isNotEmpty()) { "Camera did not provide an RGBA image plane." }
        val plane = planes[0]
        val buffer = plane.buffer.duplicate()
        val pixels = IntArray(width * height)
        for (y in 0 until height) {
            for (x in 0 until width) {
                val index = y * plane.rowStride + x * plane.pixelStride
                val red = buffer.get(index).toInt() and 0xFF
                val green = buffer.get(index + 1).toInt() and 0xFF
                val blue = buffer.get(index + 2).toInt() and 0xFF
                val alpha = buffer.get(index + 3).toInt() and 0xFF
                pixels[y * width + x] =
                    (alpha shl 24) or (red shl 16) or (green shl 8) or blue
            }
        }

        val cameraBitmap = Bitmap.createBitmap(
            pixels,
            0,
            width,
            width,
            height,
            Bitmap.Config.ARGB_8888,
        )
        val rotation = imageInfo.rotationDegrees
        if (rotation == 0) return cameraBitmap

        val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
        val upright = Bitmap.createBitmap(
            cameraBitmap,
            0,
            0,
            cameraBitmap.width,
            cameraBitmap.height,
            matrix,
            true,
        )
        if (upright !== cameraBitmap) cameraBitmap.recycle()
        return upright
    }

    private fun setStatus(message: String) {
        if (::statusView.isInitialized) statusView.text = message
    }

    override fun onDestroy() {
        stopCamera()
        cameraExecutor.execute {
            synchronized(detectorLock) {
                detector?.close()
                detector = null
            }
        }
        cameraExecutor.shutdown()
        modelExecutor.shutdown()
        super.onDestroy()
    }

    private data class ImportedModel(
        val modelFile: File,
        val classNames: List<String>,
        val confidenceThreshold: Float,
        val iouThreshold: Float,
        val maxDetections: Int,
    )

    private data class ModelLabels(
        val classNames: List<String>,
        val modelSha256: String,
        val confidenceThreshold: Float,
        val iouThreshold: Float,
        val maxDetections: Int,
    )

    companion object {
        private const val SOURCE_URL =
            "https://github.com/tesla-is/Deploy-AI-SAIDE-IIT-Ropar/tree/main/android-app"
        private const val MODEL_FILE_NAME = "yolo11n.onnx"
        private const val LABELS_FILE_NAME = "yolo11n_labels.json"
        private const val EXPECTED_ARCHITECTURE = "YOLO11n"
        private const val EXPECTED_OUTPUT_LAYOUT = "BNC-or-BCN-raw-no-NMS"
        private const val MIN_MODEL_BYTES = 100_000L
        private const val MAX_MODEL_BYTES = 100L * 1024L * 1024L
        private const val MAX_LABEL_BYTES = 1024L * 1024L
        private const val MAX_BUNDLE_BYTES = MAX_MODEL_BYTES + MAX_LABEL_BYTES
        private const val MAX_DETECTIONS = 100
        private const val COPY_BUFFER_SIZE = 16 * 1024
    }
}
