package pad

import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** An upright 8-bit BGR picture, the layout every model here was trained on. */
class Bgr(val w: Int, val h: Int, val px: ByteArray = ByteArray(w * h * 3)) {
    fun at(x: Int, y: Int, c: Int): Int = px[(y * w + x) * 3 + c].toInt() and 0xff

    /** Same sampling as OpenCV INTER_LINEAR (half-pixel centres, clamped border). */
    fun resizeLinear(x0: Int, y0: Int, cw: Int, ch: Int, ow: Int, oh: Int): Bgr {
        val out = Bgr(ow, oh)
        val sx = cw.toFloat() / ow
        val sy = ch.toFloat() / oh
        val xi = IntArray(ow); val xj = IntArray(ow); val xf = FloatArray(ow)
        for (i in 0 until ow) {
            val p = (i + 0.5f) * sx - 0.5f
            val f = floor(p).toInt()
            xi[i] = f.coerceIn(0, cw - 1); xj[i] = (f + 1).coerceIn(0, cw - 1); xf[i] = p - f
        }
        var o = 0
        for (j in 0 until oh) {
            val p = (j + 0.5f) * sy - 0.5f
            val f = floor(p).toInt()
            val fy = p - f
            val a = ((y0 + f.coerceIn(0, ch - 1)) * w + x0) * 3
            val b = ((y0 + (f + 1).coerceIn(0, ch - 1)) * w + x0) * 3
            for (i in 0 until ow) {
                val l = xi[i] * 3; val r = xj[i] * 3; val fx = xf[i]
                for (c in 0..2) {
                    val t = (px[a + l + c].toInt() and 0xff) * (1 - fx) + (px[a + r + c].toInt() and 0xff) * fx
                    val u = (px[b + l + c].toInt() and 0xff) * (1 - fx) + (px[b + r + c].toInt() and 0xff) * fx
                    out.px[o++] = (t * (1 - fy) + u * fy + 0.5f).toInt().toByte()
                }
            }
        }
        return out
    }

    /** Same result as OpenCV INTER_AREA when shrinking. Separable box filter with fractional edges. */
    fun resizeArea(ow: Int, oh: Int): Bgr {
        val (xs, xw) = areaTable(w, ow)
        val (ys, yw) = areaTable(h, oh)
        val row = FloatArray(ow * 3)
        val out = Bgr(ow, oh)
        for (j in 0 until oh) {
            row.fill(0f)
            for (k in yw[j].indices) {
                val y = (ys[j] + k) * w * 3; val wy = yw[j][k]
                for (i in 0 until ow) for (m in xw[i].indices) {
                    val p = y + (xs[i] + m) * 3; val ww = wy * xw[i][m]
                    row[i * 3] += (px[p].toInt() and 0xff) * ww
                    row[i * 3 + 1] += (px[p + 1].toInt() and 0xff) * ww
                    row[i * 3 + 2] += (px[p + 2].toInt() and 0xff) * ww
                }
            }
            for (i in row.indices) out.px[j * ow * 3 + i] = (row[i] + 0.5f).toInt().coerceIn(0, 255).toByte()
        }
        return out
    }

    private fun areaTable(src: Int, dst: Int): Pair<IntArray, Array<FloatArray>> {
        val scale = src.toDouble() / dst
        val start = IntArray(dst)
        val weights = Array(dst) { i ->
            val a = i * scale; val b = min(src.toDouble(), a + scale)
            val s = floor(a + 1e-9).toInt(); start[i] = s
            val e = min(src, kotlin.math.ceil(b - 1e-9).toInt())
            FloatArray(e - s) { k -> ((min(b, s + k + 1.0) - max(a, (s + k).toDouble())) / (b - a)).toFloat() }
        }
        return start to weights
    }

    /** Sub-picture; anything outside the frame is mirrored (OpenCV BORDER_REFLECT_101). */
    fun cropReflect(x: Int, y: Int, side: Int): Bgr {
        val out = Bgr(side, side)
        // Reflection is about the crop's own valid region, exactly as copyMakeBorder does it.
        val x1 = max(0, x); val x2 = min(w, x + side); val y1 = max(0, y); val y2 = min(h, y + side)
        val mx = IntArray(side) { x1 + reflect(x + it - x1, x2 - x1) }
        for (j in 0 until side) {
            val sy = y1 + reflect(y + j - y1, y2 - y1)
            for (i in 0 until side) System.arraycopy(px, (sy * w + mx[i]) * 3, out.px, (j * side + i) * 3, 3)
        }
        return out
    }

    private fun reflect(i: Int, n: Int): Int {
        if (n == 1) return 0
        val m = abs(i) % (2 * n - 2)
        return if (m < n) m else 2 * n - 2 - m
    }

    /** Planar float tensor, optionally RGB, (value - mean) / std per output channel. */
    fun toChw(rgb: Boolean = false, mean: FloatArray = ZERO, std: FloatArray = ONE): FloatArray {
        val n = w * h
        val out = FloatArray(n * 3)
        for (c in 0..2) {
            val s = if (rgb) 2 - c else c
            var p = s
            for (i in 0 until n) { out[c * n + i] = ((px[p].toInt() and 0xff) - mean[c]) / std[c]; p += 3 }
        }
        return out
    }

    /** Fit into a square anchored top-left on black. Returns the square and the scale. */
    fun letterbox(size: Int): Pair<Bgr, Float> {
        val s = size.toFloat() / max(w, h)
        val nw = max(1, (w * s).roundToInt()); val nh = max(1, (h * s).roundToInt())
        val small = resizeLinear(0, 0, w, h, nw, nh)
        val out = Bgr(size, size)
        for (j in 0 until nh) System.arraycopy(small.px, j * nw * 3, out.px, j * size * 3, nw * 3)
        return out to s
    }

    companion object {
        private val ZERO = floatArrayOf(0f, 0f, 0f)
        private val ONE = floatArrayOf(1f, 1f, 1f)
    }
}
