package org.iitropar.yoloonnx

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import java.util.Locale

internal class DetectionOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {
    private val imagePaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(40, 220, 100)
        style = Paint.Style.STROKE
        strokeWidth = 3f * resources.displayMetrics.density
    }
    private val labelBackgroundPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(40, 220, 100)
        style = Paint.Style.FILL
    }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.BLACK
        textSize = 15f * resources.displayMetrics.scaledDensity
    }

    private var frame: Bitmap? = null
    private var detections: List<Detection> = emptyList()
    private var names: List<String> = emptyList()

    fun update(
        bitmap: Bitmap,
        newDetections: List<Detection>,
        classNames: List<String>,
    ) {
        val previous = frame
        frame = bitmap
        detections = newDetections
        names = classNames
        if (previous != null && previous !== bitmap && !previous.isRecycled) previous.recycle()
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        canvas.drawColor(Color.BLACK)
        val bitmap = frame ?: return
        if (width <= 0 || height <= 0) return

        val scale = minOf(
            width.toFloat() / bitmap.width,
            height.toFloat() / bitmap.height,
        )
        val drawnWidth = bitmap.width * scale
        val drawnHeight = bitmap.height * scale
        val offsetX = (width - drawnWidth) / 2f
        val offsetY = (height - drawnHeight) / 2f
        val destination = RectF(offsetX, offsetY, offsetX + drawnWidth, offsetY + drawnHeight)
        canvas.drawBitmap(bitmap, null, destination, imagePaint)

        for (detection in detections) {
            val left = offsetX + detection.left * scale
            val top = offsetY + detection.top * scale
            val right = offsetX + detection.right * scale
            val bottom = offsetY + detection.bottom * scale
            canvas.drawRect(left, top, right, bottom, boxPaint)

            val className = names.getOrNull(detection.classIndex) ?: "class ${detection.classIndex}"
            val label = String.format(
                Locale.US,
                "%s %.2f",
                className,
                detection.confidence,
            )
            val padding = 6f * resources.displayMetrics.density
            val labelHeight = labelPaint.textSize + padding * 2f
            val labelTop = (top - labelHeight).coerceAtLeast(offsetY)
            val labelWidth = labelPaint.measureText(label) + padding * 2f
            canvas.drawRect(
                left,
                labelTop,
                minOf(left + labelWidth, offsetX + drawnWidth),
                labelTop + labelHeight,
                labelBackgroundPaint,
            )
            canvas.drawText(label, left + padding, labelTop + labelHeight - padding, labelPaint)
        }
    }
}
