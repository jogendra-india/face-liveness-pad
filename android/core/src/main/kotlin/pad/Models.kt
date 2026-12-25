package pad

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class Face(val x: Float, val y: Float, val w: Float, val h: Float, val score: Float) {
    val cx get() = x + w / 2
    val cy get() = y + h / 2
    val area get() = w * h
}

/** One ONNX model with a single float input. */
class Net(bytes: ByteArray, threads: Int) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session = env.createSession(bytes, OrtSession.SessionOptions().apply {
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
class FaceDetector(model: ByteArray, threads: Int = 2, private val threshold: Float = 0.7f) : AutoCloseable {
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

/** The compact liveness CNNs. Every score: 0 = live, 1 = spoof. */
class LivenessModels(v2: ByteArray, v1se: ByteArray, facenox: ByteArray, threads: Int = 2) : AutoCloseable {
    private val v2 = Net(v2, threads)
    private val v1se = Net(v1se, threads)
    private val fx = Net(facenox, threads)

    fun score(img: Bgr, f: Face): Map<String, Float> {
        val a = v2.run(minivisionCrop(img, f, 2.7f).toChw(), 80)[0]
        val b = v1se.run(minivisionCrop(img, f, 4f).toChw(), 80)[0]
        val sq = squareCrop(img, f, 1.5f)
        val small = if (sq.w > 128) sq.resizeArea(128, 128) else sq.resizeLinear(0, 0, sq.w, sq.h, 128, 128)
        val c = fx.run(small.toChw(rgb = true, std = BYTE), 128)[0]
        return mapOf(
            "minifas_v2" to 1 - a[1], "minifas_v2_replay" to a[2],
            "minifas_v1se" to 1 - b[1], "minifas_v1se_replay" to b[2],
            "facenox" to (1 / (1 + exp((c[0] - c[1]).coerceIn(-30f, 30f)))),
        )
    }

    override fun close() { v2.close(); v1se.close(); fx.close() }

    companion object {
        private val BYTE = floatArrayOf(255f, 255f, 255f)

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

/** NanoDet: how sure are we that a phone, monitor, laptop or book surrounds the face? */
class CarrierDetector(model: ByteArray, threads: Int = 2) : AutoCloseable {
    private val net = Net(model, threads)

    fun score(img: Bgr, f: Face, floor: Float = 0.05f): Map<String, Float> {
        val (sq, scale) = img.letterbox(SIZE)
        val out = net.run(sq.toChw(mean = MEAN, std = STD), SIZE)
        val best = FloatArray(IDS.size)
        val fx1 = f.x * scale; val fy1 = f.y * scale; val fx2 = fx1 + f.w * scale; val fy2 = fy1 + f.h * scale
        val d = FloatArray(4)
        for ((i, stride) in intArrayOf(8, 16, 32).withIndex()) {
            val cls = out[i]; val reg = out[i + 3]
            val cols = ceil(SIZE.toFloat() / stride).toInt()
            for (j in 0 until cls.size / 80) for (k in IDS.indices) {
                val s = cls[j * 80 + IDS[k]]
                if (s <= max(floor, best[k])) continue
                for (side in 0..3) {
                    val o = j * 32 + side * 8
                    var m = Float.NEGATIVE_INFINITY; for (b in 0..7) m = max(m, reg[o + b])
                    var sum = 0f; var acc = 0f
                    for (b in 0..7) { val e = exp(reg[o + b] - m); sum += e; acc += e * b }
                    d[side] = acc / sum * stride
                }
                val cx = (j % cols) * stride + 0.5f * (stride - 1); val cy = (j / cols) * stride + 0.5f * (stride - 1)
                val iw = max(0f, min(fx2, cx + d[2]) - max(fx1, cx - d[0])); val ih = max(0f, min(fy2, cy + d[3]) - max(fy1, cy - d[1]))
                if (iw * ih / ((fx2 - fx1) * (fy2 - fy1)) >= 0.7f) best[k] = s
            }
        }
        return NAMES.indices.associate { "carrier_" + NAMES[it] to best[it] }
    }

    override fun close() = net.close()

    companion object {
        const val SIZE = 416
        private val IDS = intArrayOf(62, 63, 67, 73)
        private val NAMES = arrayOf("tv", "laptop", "phone", "book")
        private val MEAN = floatArrayOf(103.53f, 116.28f, 123.675f)
        private val STD = floatArrayOf(57.375f, 57.12f, 58.395f)
    }
}
