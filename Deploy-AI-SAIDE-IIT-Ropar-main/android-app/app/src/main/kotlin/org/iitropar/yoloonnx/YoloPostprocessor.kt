package org.iitropar.yoloonnx

import kotlin.math.max
import kotlin.math.min

internal object YoloPostprocessor {
    fun decode(
        featureRows: Array<FloatArray>,
        inputSize: Int,
        paddingLeft: Int,
        paddingTop: Int,
        scale: Float,
        originalWidth: Int,
        originalHeight: Int,
        confidenceThreshold: Float = 0.35f,
        iouThreshold: Float = 0.45f,
        maxDetections: Int = 20,
    ): List<Detection> {
        require(inputSize > 0 && scale > 0f)
        require(originalWidth > 0 && originalHeight > 0)
        require(confidenceThreshold in 0f..1f && iouThreshold in 0f..1f)
        require(maxDetections > 0)
        require(featureRows.size == COORDINATE_COUNT + COCO_CLASS_COUNT) {
            "Expected 84 output features (4 box values and 80 COCO class scores), " +
                "but received ${featureRows.size}."
        }
        val candidateCount = featureRows[0].size
        require(candidateCount > 0 && featureRows.all { it.size == candidateCount }) {
            "ONNX detection output must have a nonempty rectangular candidate matrix."
        }

        val candidates = ArrayList<Detection>()
        for (candidateIndex in 0 until candidateCount) {
            var bestClass = -1
            var bestScore = Float.NEGATIVE_INFINITY
            for (classIndex in 0 until COCO_CLASS_COUNT) {
                val score = featureRows[COORDINATE_COUNT + classIndex][candidateIndex]
                if (score > bestScore) {
                    bestScore = score
                    bestClass = classIndex
                }
            }
            if (!bestScore.isFinite() || bestScore < confidenceThreshold) continue

            val centerX = featureRows[0][candidateIndex]
            val centerY = featureRows[1][candidateIndex]
            val width = featureRows[2][candidateIndex]
            val height = featureRows[3][candidateIndex]
            if (!centerX.isFinite() || !centerY.isFinite() ||
                !width.isFinite() || !height.isFinite() || width <= 0f || height <= 0f
            ) {
                continue
            }

            val left = ((centerX - width / 2f - paddingLeft) / scale)
                .coerceIn(0f, originalWidth.toFloat())
            val top = ((centerY - height / 2f - paddingTop) / scale)
                .coerceIn(0f, originalHeight.toFloat())
            val right = ((centerX + width / 2f - paddingLeft) / scale)
                .coerceIn(0f, originalWidth.toFloat())
            val bottom = ((centerY + height / 2f - paddingTop) / scale)
                .coerceIn(0f, originalHeight.toFloat())
            if (right <= left || bottom <= top) continue

            candidates += Detection(
                left = left,
                top = top,
                right = right,
                bottom = bottom,
                classIndex = bestClass,
                confidence = bestScore,
            )
        }

        val selected = ArrayList<Detection>()
        for (candidate in candidates.sortedByDescending { it.confidence }) {
            if (selected.none {
                    it.classIndex == candidate.classIndex &&
                        intersectionOverUnion(it, candidate) > iouThreshold
                }
            ) {
                selected += candidate
                if (selected.size == maxDetections) break
            }
        }
        return selected
    }

    private fun intersectionOverUnion(first: Detection, second: Detection): Float {
        val intersectionWidth =
            max(0f, min(first.right, second.right) - max(first.left, second.left))
        val intersectionHeight =
            max(0f, min(first.bottom, second.bottom) - max(first.top, second.top))
        val intersection = intersectionWidth * intersectionHeight
        val firstArea = (first.right - first.left) * (first.bottom - first.top)
        val secondArea = (second.right - second.left) * (second.bottom - second.top)
        val union = firstArea + secondArea - intersection
        return if (union > 0f) intersection / union else 0f
    }

    const val COCO_CLASS_COUNT = 80
    private const val COORDINATE_COUNT = 4
}
