package org.iitropar.yoloonnx

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class YoloPostprocessorTest {
    @Test
    fun decodesLetterboxedBoxesBackToOriginalImage() {
        val output = emptyFeatureRows(1)
        output[0][0] = 160f
        output[1][0] = 120f
        output[2][0] = 80f
        output[3][0] = 40f
        output[4][0] = 0.9f

        val detections = YoloPostprocessor.decode(
            featureRows = output,
            inputSize = 320,
            paddingLeft = 0,
            paddingTop = 40,
            scale = 2f,
            originalWidth = 160,
            originalHeight = 120,
        )

        assertEquals(1, detections.size)
        assertEquals(0, detections[0].classIndex)
        assertEquals(0.9f, detections[0].confidence, 0.0001f)
        assertEquals(60f, detections[0].left, 0.0001f)
        assertEquals(30f, detections[0].top, 0.0001f)
        assertEquals(100f, detections[0].right, 0.0001f)
        assertEquals(50f, detections[0].bottom, 0.0001f)
    }

    @Test
    fun suppressesOverlappingBoxesOnlyWithinTheSameClass() {
        val output = emptyFeatureRows(3)
        setBox(output, 0, centerX = 100f, centerY = 100f, width = 60f, height = 60f)
        setBox(output, 1, centerX = 102f, centerY = 102f, width = 60f, height = 60f)
        setBox(output, 2, centerX = 100f, centerY = 100f, width = 60f, height = 60f)
        output[4][0] = 0.9f
        output[4][1] = 0.8f
        output[5][2] = 0.85f

        val detections = decode(output)

        assertEquals(2, detections.size)
        assertEquals(setOf(0, 1), detections.map { it.classIndex }.toSet())
        assertTrue(detections.any { it.classIndex == 0 && it.confidence == 0.9f })
    }

    @Test
    fun ignoresCandidatesBelowTheConfidenceThreshold() {
        val output = emptyFeatureRows(1)
        setBox(output, 0, centerX = 100f, centerY = 100f, width = 40f, height = 40f)
        output[4][0] = 0.2f

        assertTrue(decode(output).isEmpty())
    }

    @Test
    fun appliesTheMaximumDetectionLimit() {
        val output = emptyFeatureRows(3)
        setBox(output, 0, centerX = 40f, centerY = 40f, width = 20f, height = 20f)
        setBox(output, 1, centerX = 100f, centerY = 100f, width = 20f, height = 20f)
        setBox(output, 2, centerX = 180f, centerY = 180f, width = 20f, height = 20f)
        output[4][0] = 0.9f
        output[4][1] = 0.8f
        output[4][2] = 0.7f

        val detections = YoloPostprocessor.decode(
            featureRows = output,
            inputSize = 320,
            paddingLeft = 0,
            paddingTop = 0,
            scale = 1f,
            originalWidth = 320,
            originalHeight = 320,
            maxDetections = 2,
        )

        assertEquals(2, detections.size)
        assertEquals(listOf(0.9f, 0.8f), detections.map { it.confidence })
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsAnUnexpectedOutputFeatureCount() {
        YoloPostprocessor.decode(
            featureRows = Array(85) { FloatArray(1) },
            inputSize = 320,
            paddingLeft = 0,
            paddingTop = 0,
            scale = 1f,
            originalWidth = 320,
            originalHeight = 320,
        )
    }

    private fun decode(output: Array<FloatArray>) = YoloPostprocessor.decode(
        featureRows = output,
        inputSize = 320,
        paddingLeft = 0,
        paddingTop = 0,
        scale = 1f,
        originalWidth = 320,
        originalHeight = 320,
    )

    private fun emptyFeatureRows(candidateCount: Int) =
        Array(84) { FloatArray(candidateCount) }

    private fun setBox(
        output: Array<FloatArray>,
        candidateIndex: Int,
        centerX: Float,
        centerY: Float,
        width: Float,
        height: Float,
    ) {
        output[0][candidateIndex] = centerX
        output[1][candidateIndex] = centerY
        output[2][candidateIndex] = width
        output[3][candidateIndex] = height
    }
}
