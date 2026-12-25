package com.jdlabs.faceliveness

import android.os.SystemClock
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import kotlinx.coroutines.flow.MutableStateFlow
import pad.Bgr
import pad.Decider
import pad.Decision
import pad.Face
import pad.Verdict

data class UiState(
    val decision: Decision = Decision(Verdict.NO_FACE, 0f, 1f, 0),
    val face: Face? = null, val frameW: Int = 1, val frameH: Int = 1,
    val latencyMs: Float = 0f, val fps: Float = 0f, val logit: Float = 0f, val luma: Int = 255, val frame: Long = 0,
)

/** Runs on the camera thread: convert, detect, score, decide. */
class Analyzer(private val engine: Engine, private val state: MutableStateFlow<UiState>) : ImageAnalysis.Analyzer {
    private val decider = engine.decider()
    private var fps = 0f
    private var latency = 0f
    private var previous = 0L
    private var count = 0L

    override fun analyze(image: ImageProxy) {
        val start = SystemClock.elapsedRealtimeNanos()
        val bgr = image.use { it.toUprightBgr() }
        val r = process(bgr, SystemClock.elapsedRealtime())
        val end = SystemClock.elapsedRealtimeNanos()
        latency = smooth(latency, (end - start) / 1e6f)
        if (previous != 0L) fps = smooth(fps, 1e9f / (end - previous))
        previous = end
        state.value = r.copy(latencyMs = latency, fps = fps, frame = ++count)
    }

    fun process(img: Bgr, nowMs: Long): UiState {
        val face = engine.detect(img)
        val early = decider.track(face, minOf(img.w, img.h), nowMs)
        val base = UiState(face = face, frameW = img.w, frameH = img.h, luma = img.luma())
        if (early != null) return base.copy(decision = Decision(early, 0f, 1f, 0))
        if (face == null) return base.copy(decision = decider.current())
        val logit = engine.logit(img, face)
        return base.copy(decision = decider.add(logit), logit = logit)
    }

    private fun smooth(old: Float, new: Float) = if (old == 0f) new else old * 0.9f + new * 0.1f
}

private fun Bgr.luma(): Int { var s = 0L; var n = 0; var i = 1; while (i < px.size) { s += px[i].toInt() and 0xff; n++; i += 3 * 97 }; return (s / n).toInt() }

/** RGBA camera buffer to upright BGR in one pass. */
fun ImageProxy.toUprightBgr(): Bgr {
    val plane = planes[0]
    val src = ByteArray(plane.buffer.remaining()).also { plane.buffer.get(it) }
    return rgbaToUprightBgr(src, width, height, plane.rowStride, imageInfo.rotationDegrees)
}

fun rgbaToUprightBgr(src: ByteArray, w: Int, h: Int, stride: Int, rotation: Int): Bgr {
    val out = if (rotation % 180 == 0) Bgr(w, h) else Bgr(h, w)
    // Source offset of output pixel (0,0) and the steps for moving right / down in the output.
    val (origin, right, down) = when (rotation) {
        90 -> Triple((h - 1) * stride, -stride, 4)
        180 -> Triple((h - 1) * stride + (w - 1) * 4, -4, -stride)
        270 -> Triple((w - 1) * 4, stride, -4)
        else -> Triple(0, 4, stride)
    }
    var o = 0
    for (y in 0 until out.h) {
        var p = origin + y * down
        for (x in 0 until out.w) {
            out.px[o] = src[p + 2]; out.px[o + 1] = src[p + 1]; out.px[o + 2] = src[p]
            o += 3; p += right
        }
    }
    return out
}
