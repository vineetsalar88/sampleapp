package org.iitropar.yoloonnx

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import java.io.Closeable
import java.nio.FloatBuffer
import kotlin.math.min
import kotlin.math.roundToInt

internal class OnnxYoloDetector(
    modelPath: String,
    private val classNames: List<String>,
    private val confidenceThreshold: Float,
    private val iouThreshold: Float,
    private val maxDetections: Int,
) : Closeable {
    private val environment = OrtEnvironment.getEnvironment()
    private val sessionOptions = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(2)
        setInterOpNumThreads(1)
    }
    private val session = environment.createSession(modelPath, sessionOptions)
    private val inputName: String
    private val outputName: String
    private val outputLayout: OutputLayout
    private val candidateCount: Int

    init {
        require(classNames.size == YoloPostprocessor.COCO_CLASS_COUNT) {
            "The model bundle must contain exactly 80 COCO class names."
        }
        require(session.inputNames.size == 1 && session.outputNames.size == 1) {
            "Expected one model input and one model output."
        }
        inputName = session.inputNames.first()
        outputName = session.outputNames.first()

        val inputInfo = session.inputInfo[inputName]?.info as? TensorInfo
            ?: error("The ONNX model input must be a tensor.")
        val inputShape = inputInfo.shape
        require(
            inputShape.contentEquals(longArrayOf(1, 3, INPUT_SIZE.toLong(), INPUT_SIZE.toLong()))
        ) {
            "Expected an FP32 model input shaped [1, 3, $INPUT_SIZE, $INPUT_SIZE]; " +
                "received ${inputShape.contentToString()}."
        }

        val outputInfo = session.outputInfo[outputName]?.info as? TensorInfo
            ?: error("The ONNX model output must be a tensor.")
        val outputShape = outputInfo.shape
        require(outputShape.size == 3 && outputShape[0] == 1L) {
            "Expected a batch-1 raw YOLO detection tensor; received ${outputShape.contentToString()}."
        }
        outputLayout = when {
            outputShape[1] == FEATURE_COUNT.toLong() && outputShape[2] > 0L ->
                OutputLayout.FEATURES_FIRST
            outputShape[2] == FEATURE_COUNT.toLong() && outputShape[1] > 0L ->
                OutputLayout.CANDIDATES_FIRST
            else -> error(
                "Expected an output with 84 features (4 box values and 80 COCO scores); " +
                    "received ${outputShape.contentToString()}."
            )
        }
        candidateCount = outputShape[if (outputLayout == OutputLayout.FEATURES_FIRST) 2 else 1]
            .toInt()
    }

    fun detect(bitmap: Bitmap): List<Detection> {
        val geometry = LetterboxGeometry.create(bitmap.width, bitmap.height)
        val input = createInputTensor(bitmap, geometry)
        try {
            val inputValues = mapOf(inputName to input)
            session.run(inputValues).use { result ->
                val output = result.get(0) as? OnnxTensor
                    ?: error("The ONNX model output is not a tensor.")
                val featureRows = output.asFeatureRows()
                return YoloPostprocessor.decode(
                    featureRows = featureRows,
                    inputSize = INPUT_SIZE,
                    paddingLeft = geometry.paddingLeft,
                    paddingTop = geometry.paddingTop,
                    scale = geometry.scale,
                    originalWidth = bitmap.width,
                    originalHeight = bitmap.height,
                    confidenceThreshold = confidenceThreshold,
                    iouThreshold = iouThreshold,
                    maxDetections = maxDetections,
                )
            }
        } finally {
            input.close()
        }
    }

    private fun createInputTensor(bitmap: Bitmap, geometry: LetterboxGeometry): OnnxTensor {
        val resized = Bitmap.createScaledBitmap(
            bitmap,
            geometry.resizedWidth,
            geometry.resizedHeight,
            true,
        )
        val letterboxed = Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
        try {
            val canvas = Canvas(letterboxed)
            canvas.drawColor(Color.rgb(PADDING_VALUE, PADDING_VALUE, PADDING_VALUE))
            canvas.drawBitmap(
                resized,
                geometry.paddingLeft.toFloat(),
                geometry.paddingTop.toFloat(),
                Paint(Paint.FILTER_BITMAP_FLAG),
            )
        } finally {
            if (resized !== bitmap) resized.recycle()
        }

        try {
            val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
            letterboxed.getPixels(
                pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE,
            )
            val planeSize = INPUT_SIZE * INPUT_SIZE
            val input = FloatArray(3 * planeSize)
            for (index in pixels.indices) {
                val pixel = pixels[index]
                input[index] = Color.red(pixel) / 255f
                input[planeSize + index] = Color.green(pixel) / 255f
                input[2 * planeSize + index] = Color.blue(pixel) / 255f
            }
            return OnnxTensor.createTensor(
                environment,
                FloatBuffer.wrap(input),
                longArrayOf(1, 3, INPUT_SIZE.toLong(), INPUT_SIZE.toLong()),
            )
        } finally {
            letterboxed.recycle()
        }
    }

    private fun OnnxTensor.asFeatureRows(): Array<FloatArray> {
        val batch = value as? Array<*>
            ?: error("Expected a rank-3 batch tensor in the ONNX output.")
        require(batch.size == 1) { "Expected exactly one output batch." }
        val matrix = batch[0] as? Array<*>
            ?: error("Expected a rank-3 output matrix.")
        val firstRow = matrix.firstOrNull() as? FloatArray
            ?: error("Expected float32 YOLO detection output.")

        val rows = when (outputLayout) {
            OutputLayout.FEATURES_FIRST -> {
                require(matrix.size == FEATURE_COUNT && firstRow.size == candidateCount) {
                    "ONNX output changed shape after the model was loaded."
                }
                Array(FEATURE_COUNT) { row ->
                    matrix[row] as? FloatArray
                        ?: error("Expected float32 features in the ONNX output.")
                }
            }

            OutputLayout.CANDIDATES_FIRST -> {
                require(matrix.size == candidateCount && firstRow.size == FEATURE_COUNT) {
                    "ONNX output changed shape after the model was loaded."
                }
                Array(FEATURE_COUNT) { feature ->
                    FloatArray(candidateCount) { candidate ->
                        val row = matrix[candidate] as? FloatArray
                            ?: error("Expected float32 candidates in the ONNX output.")
                        row[feature]
                    }
                }
            }
        }
        return rows
    }

    override fun close() {
        session.close()
        sessionOptions.close()
    }

    private data class LetterboxGeometry(
        val scale: Float,
        val resizedWidth: Int,
        val resizedHeight: Int,
        val paddingLeft: Int,
        val paddingTop: Int,
    ) {
        companion object {
            fun create(width: Int, height: Int): LetterboxGeometry {
                require(width > 0 && height > 0)
                val scale = min(INPUT_SIZE / width.toFloat(), INPUT_SIZE / height.toFloat())
                val resizedWidth = (width * scale).roundToInt().coerceIn(1, INPUT_SIZE)
                val resizedHeight = (height * scale).roundToInt().coerceIn(1, INPUT_SIZE)
                return LetterboxGeometry(
                    scale = scale,
                    resizedWidth = resizedWidth,
                    resizedHeight = resizedHeight,
                    paddingLeft = (INPUT_SIZE - resizedWidth) / 2,
                    paddingTop = (INPUT_SIZE - resizedHeight) / 2,
                )
            }
        }
    }

    private enum class OutputLayout {
        FEATURES_FIRST,
        CANDIDATES_FIRST,
    }

    companion object {
        const val INPUT_SIZE = 320
        private const val FEATURE_COUNT = 84
        private const val PADDING_VALUE = 114
    }
}
