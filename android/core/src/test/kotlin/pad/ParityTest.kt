package pad

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import javax.imageio.ImageIO

/** The app must give the same numbers as the Python reference that was benchmarked. */
class ParityTest {
    private val repo = File(System.getProperty("repo"))
    private fun model(n: String) = File(repo, "models/$n").readBytes()
    private fun load(f: File): Bgr {
        val im = ImageIO.read(f)
        return Bgr(im.width, im.height).also { b ->
            var p = 0
            for (y in 0 until im.height) for (x in 0 until im.width) {
                val v = im.getRGB(x, y); b.px[p++] = v.toByte(); b.px[p++] = (v shr 8).toByte(); b.px[p++] = (v shr 16).toByte()
            }
        }
    }

    @Test fun kotlinMatchesPython() {
        val gold = JSONObject(File(repo, "tests/golden/golden.json").readText())
        val det = FaceDetector(model("yunet_320.onnx"))
        val live = LivenessModels(model("minifas_v2.onnx"), model("minifas_v1se.onnx"), model("facenox_v2se.onnx"))
        val car = CarrierDetector(model("nanodet.onnx"))
        var worst = 0f
        for (name in gold.keys()) {
            val g = gold.getJSONObject(name)
            val img = load(File(repo, "tests/golden/$name.png"))
            val f = det.detect(img).maxByOrNull { it.area } ?: error("no face in $name")
            val box = g.getJSONArray("face")
            listOf(f.x, f.y, f.w, f.h).forEachIndexed { i, v -> assertEquals("$name box $i", box.getDouble(i).toFloat(), v, 1f) }
            for ((k, v) in live.score(img, f) + car.score(img, f)) {
                val e = g.getDouble(k).toFloat()
                println("%-7s %-20s python %.4f kotlin %.4f".format(name, k, e, v))
                // Carrier scores under 0.05 are reported as 0, so compare them only above that floor.
                val lo = if (k.startsWith("carrier")) 0.06f else 0f
                worst = maxOf(worst, kotlin.math.abs(maxOf(e, lo) - maxOf(v, lo)))
            }
        }
        println("largest difference: $worst")
        assertTrue("difference $worst", worst < 0.03f)
    }
}
