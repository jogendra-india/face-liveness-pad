package pad

import org.junit.Test
import java.io.File

/** Prints where the time goes for a 960 x 1280 camera frame. It never fails: timings belong in the report, not in a gate. */
class SpeedTest {
    @Test fun stages() {
        val models = File(System.getProperty("repo"), "models")
        val img = Bgr(960, 1280).also { b -> for (i in b.px.indices) b.px[i] = (i * 31 % 251).toByte() }
        val f = Face(260f, 380f, 440f, 580f, .9f)
        val det = FaceDetector(File(models, "yunet_320.onnx").readBytes(), 4)
        val clip = Net(File(models, "clip_pad_int8.onnx").readBytes(), 4)
        val v2 = Net(File(models, "minifas_v2.onnx").readBytes(), 4)
        fun time(name: String, block: () -> Unit) {
            repeat(40) { block() }
            val t = LongArray(30) { val s = System.nanoTime(); block(); System.nanoTime() - s }.sorted()
            println("%-26s %.2f ms".format(name, t[15] / 1e6))
        }
        time("letterbox 320") { img.letterbox(320) }
        time("detect (all)") { det.detect(img) }
        time("minivision crop x2") { SpoofScorer.minivisionCrop(img, f, 2.7f).toChw(); SpoofScorer.minivisionCrop(img, f, 4f).toChw() }
        time("minifasnet x2") { val x = FloatArray(3 * 80 * 80); v2.run(x, 80); v2.run(x, 80) }
        val sq = SpoofScorer.squareCrop(img, f, 1.3f)
        time("square crop") { SpoofScorer.squareCrop(img, f, 1.3f) }
        time("area resize to 224") { sq.resizeArea(224, 224) }
        val small = sq.resizeArea(224, 224)
        time("to tensor") { small.toChw(rgb = true, std = floatArrayOf(255f, 255f, 255f)) }
        val x = small.toChw(rgb = true, std = floatArrayOf(255f, 255f, 255f))
        time("clip int8") { clip.run(x, 224) }
    }
}
