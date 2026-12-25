package pad

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.nio.channels.FileChannel
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class Face(val x: Float, val y: Float, val w: Float, val h: Float, val score: Float) {
    val cx get() = x + w / 2
    val cy get() = y + h / 2
    val area get() = w * h
}

/** Maps a model file, so that 80 MB of weights never sit on the Java heap (some phones allow an app only 192 MB). */
fun File.mapped(): ByteBuffer = inputStream().channel.use { it.map(FileChannel.MapMode.READ_ONLY, 0, it.size()) }

/** One ONNX model with a single float input. The buffer must be direct or mapped. */
class Net(model: ByteBuffer, threads: Int) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session = env.createSession(model, OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(threads)
        setInterOpNumThreads(1)
    })
    private val input = session.inputNames.first()

    fun run(data: FloatArray, size: Int): List<FloatArray> =
        OnnxTensor.createTensor(env, FloatBuffer.wrap(data), longArrayOf(1, 3, size.toLong(), size.toLong())).use { t ->
            session.run(mapOf(input to t)).use { r ->
                r.map { (_, v) -> (v as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also(b::get) } }
            }
        }

    override fun close() = session.close()
}

/** YuNet at 320 x 320. */
class FaceDetector(model: ByteBuffer, threads: Int = 2, private val threshold: Float = 0.7f) : AutoCloseable {
    private val net = Net(model, threads)

    fun detect(img: Bgr): List<Face> {
        val (sq, scale) = img.letterbox(SIZE)
        val out = net.run(sq.toChw(), SIZE)
        val found = ArrayList<Face>()
        for ((i, stride) in intArrayOf(8, 16, 32).withIndex()) {
            val cls = out[i]; val obj = out[i + 3]; val box = out[i + 6]
            val cols = SIZE / stride
            for (j in cls.indices) {
                val s = sqrt(cls[j].coerceIn(0f, 1f) * obj[j].coerceIn(0f, 1f))
                if (s < threshold) continue
                val cx = (j % cols + box[j * 4]) * stride; val cy = (j / cols + box[j * 4 + 1]) * stride
                val w = exp(box[j * 4 + 2]) * stride; val h = exp(box[j * 4 + 3]) * stride
                found += Face((cx - w / 2) / scale, (cy - h / 2) / scale, w / scale, h / scale, s)
            }
        }
        val keep = ArrayList<Face>()
        for (f in found.sortedByDescending { it.score }) if (keep.none { iou(it, f) > 0.3f }) keep += f
        return keep
    }

    private fun iou(a: Face, b: Face): Float {
        val inter = max(0f, min(a.x + a.w, b.x + b.w) - max(a.x, b.x)) * max(0f, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
        return inter / (a.area + b.area - inter)
    }

    override fun close() = net.close()

    companion object { const val SIZE = 320 }
}

/** CLIP head on the face plus a share of the two MiniFASNets that also see its surroundings. Higher = more likely a spoof. */
class SpoofScorer(v2: ByteBuffer, v1se: ByteBuffer, clip: ByteBuffer, private val clipCrop: Float, private val miniWeight: Float, threads: Int = 2) : AutoCloseable {
    private val v2 = Net(v2, threads)
    private val v1se = Net(v1se, threads)
    private val clip = Net(clip, threads)

    fun parts(img: Bgr, f: Face): Map<String, Float> {
        val a = v2.run(minivisionCrop(img, f, 2.7f).toChw(), 80)[0]
        val b = v1se.run(minivisionCrop(img, f, 4f).toChw(), 80)[0]
        val sq = squareCrop(img, f, clipCrop)
        val small = if (sq.w > CLIP) sq.resizeArea(CLIP, CLIP) else sq.resizeLinear(0, 0, sq.w, sq.h, CLIP, CLIP)
        return mapOf("minifas_v2" to 1 - a[1], "minifas_v1se" to 1 - b[1], "clip" to clip.run(small.toChw(rgb = true, std = BYTE), CLIP)[0][0])
    }

    fun score(img: Bgr, f: Face): Float = parts(img, f).let { p ->
        p.getValue("clip") + miniWeight * (logit(p.getValue("minifas_v2")) + logit(p.getValue("minifas_v1se"))) / 2
    }

    override fun close() { v2.close(); v1se.close(); clip.close() }

    companion object {
        const val CLIP = 224
        private val BYTE = floatArrayOf(255f, 255f, 255f)

        fun logit(p: Float): Float = p.coerceIn(1e-4f, 1 - 1e-4f).let { ln(it / (1 - it)) }

        fun minivisionCrop(img: Bgr, f: Face, scale: Float, size: Int = 80): Bgr {
            val s = minOf((img.h - 1) / f.h, (img.w - 1) / f.w, scale)
            val nw = f.w * s; val nh = f.h * s
            var x1 = f.cx - nw / 2; var x2 = f.cx + nw / 2
            var y1 = f.cy - nh / 2; var y2 = f.cy + nh / 2
            if (x1 < 0) { x2 -= x1; x1 = 0f }
            if (y1 < 0) { y2 -= y1; y1 = 0f }
            if (x2 > img.w - 1) { x1 -= x2 - img.w + 1; x2 = (img.w - 1).toFloat() }
            if (y2 > img.h - 1) { y1 -= y2 - img.h + 1; y2 = (img.h - 1).toFloat() }
            val l = max(0, x1.toInt()); val t = max(0, y1.toInt())
            return img.resizeLinear(l, t, min(img.w - 1, x2.toInt()) + 1 - l, min(img.h - 1, y2.toInt()) + 1 - t, size, size)
        }

        fun squareCrop(img: Bgr, f: Face, scale: Float): Bgr {
            val side = (max(f.w, f.h) * scale).toInt()
            return img.cropReflect((f.cx - side / 2f).toInt(), (f.cy - side / 2f).toInt(), side)
        }
    }
}
