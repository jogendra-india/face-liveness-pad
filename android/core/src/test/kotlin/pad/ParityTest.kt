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
    private fun model(n: String) = File(repo, "models/$n").mapped()
    private fun load(f: File): Bgr {
        val im = ImageIO.read(f)
        return Bgr(im.width, im.height).also { b ->
            var p = 0
            for (y in 0 until im.height) for (x in 0 until im.width) {
                val v = im.getRGB(x, y); b.px[p++] = v.toByte(); b.px[p++] = (v shr 8).toByte(); b.px[p++] = (v shr 16).toByte()
            }
        }
    }

    /** Same numbers in, same logit out, whatever the CPU. 8-bit weights once failed this by 3 on processors without VNNI. */
    @Test fun sameInputSameLogit() {
        val cfg = JSONObject(File(repo, "models/config.json").readText())
        val x = FloatArray(3 * 224 * 224) { (it * 31 % 251) / 250f }
        val want = JSONObject(File(repo, "tests/golden/fixed_input.json").readText()).getDouble("logit").toFloat()
        Net(model(cfg.getString("clip_model")), 2).use { org.junit.Assert.assertEquals(want, it.run(x, 224)[0][0], 0.02f) }
    }

    @Test fun kotlinMatchesPython() {
        val gold = JSONObject(File(repo, "tests/golden/golden.json").readText())
        val det = FaceDetector(model("yunet_320.onnx"))
        val cfg = JSONObject(File(repo, "models/config.json").readText())
        val scorer = SpoofScorer(model("minifas_v2.onnx"), model("minifas_v1se.onnx"), model(cfg.getString("clip_model")),
            cfg.getDouble("clip_crop").toFloat(), cfg.getDouble("minifas_weight").toFloat())
        var worst = 0f
        for (name in gold.keys()) {
            val g = gold.getJSONObject(name)
            val img = load(File(repo, "tests/golden/$name.png"))
            val f = det.detect(img).maxByOrNull { it.area } ?: error("no face in $name")
            val box = g.getJSONArray("face")
            listOf(f.x, f.y, f.w, f.h).forEachIndexed { i, v -> assertEquals("$name box $i", box.getDouble(i).toFloat(), v, 1f) }
            for ((k, v) in scorer.parts(img, f) + ("logit" to scorer.score(img, f))) {
                val e = g.getDouble(k).toFloat()
                println("%-7s %-12s python %.4f kotlin %.4f".format(name, k, e, v))
                // Probabilities within 0.03, logits within 0.5: rounding by one grey level while resizing moves the logit by up to 0.4.
                worst = maxOf(worst, kotlin.math.abs(e - v) * if (k == "clip" || k == "logit") 0.06f else 1f)
            }
        }
        println("largest difference: $worst")
        assertTrue("difference $worst", worst < 0.03f)
    }
}
