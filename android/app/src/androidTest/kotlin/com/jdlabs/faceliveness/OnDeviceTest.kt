package com.jdlabs.faceliveness

import android.Manifest
import android.graphics.BitmapFactory
import android.os.SystemClock
import android.util.Log
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.rule.GrantPermissionRule
import kotlinx.coroutines.flow.MutableStateFlow
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import pad.Bgr
import pad.Verdict

@RunWith(AndroidJUnit4::class)
class OnDeviceTest {
    @get:Rule(order = 0) val permission: GrantPermissionRule = GrantPermissionRule.grant(Manifest.permission.CAMERA)
    @get:Rule(order = 1) val ui = createAndroidComposeRule<MainActivity>()

    private val app = InstrumentationRegistry.getInstrumentation().targetContext
    private val golden = InstrumentationRegistry.getInstrumentation().context.assets

    private fun picture(name: String): Bgr {
        val bmp = golden.open(name).use { BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply { inPremultiplied = false }) }!!
        val px = IntArray(bmp.width * bmp.height).also { bmp.getPixels(it, 0, bmp.width, 0, 0, bmp.width, bmp.height) }
        return Bgr(bmp.width, bmp.height).also { b -> px.forEachIndexed { i, v -> b.px[i * 3] = v.toByte(); b.px[i * 3 + 1] = (v shr 8).toByte(); b.px[i * 3 + 2] = (v shr 16).toByte() } }
    }

    /** Drawn faces are attacks. They must never come out as REAL, and the scores must match the Python reference. */
    @Test fun engineMatchesReferenceAndRejectsDrawnFaces() {
        val gold = JSONObject(golden.open("golden.json").bufferedReader().readText())
        Engine(app.assets).use { engine ->
            for (name in gold.keys()) {
                val img = picture("$name.png")
                val analyzer = Analyzer(engine, MutableStateFlow(UiState()))
                val states = (0 until 12).map { analyzer.process(img, it * 40L) }
                assertTrue("$name was accepted as real", states.none { it.decision.verdict == Verdict.REAL })
                gold.getJSONObject(name).optDouble("logit").takeIf { !it.isNaN() }?.let { assertEquals(name, it.toFloat(), engine.logit(img, engine.detect(img)!!), 0.15f) }
            }
            val img = picture("centre.png"); val face = engine.detect(img)!!
            repeat(5) { engine.logit(img, face) }
            val t = LongArray(30) { val s = SystemClock.elapsedRealtimeNanos(); engine.detect(img); engine.logit(img, face); SystemClock.elapsedRealtimeNanos() - s }.sorted()
            Log.i("PAD_BENCH", "median ${t[15] / 1e6} ms, p90 ${t[27] / 1e6} ms on ${android.os.Build.MODEL} ${android.os.Build.SUPPORTED_ABIS[0]}")
        }
    }

    /** The weights must stay off the Java heap, which is only 192 MB on some phones. */
    @Test fun modelsStayOffTheJavaHeap() {
        fun used(): Long { System.gc(); System.runFinalization(); System.gc(); return Runtime.getRuntime().let { it.totalMemory() - it.freeMemory() } }
        val before = used()
        Engine(app.assets).use { val grown = (used() - before) / 1_000_000; assertTrue("Java heap grew by $grown MB", grown < 20) }
    }

    /** All four sensor orientations give the same upright picture. */
    @Test fun rotationIsUndone() {
        val w = 6; val h = 4
        fun value(x: Int, y: Int) = (y * w + x + 1).toByte()
        for (rot in listOf(0, 90, 180, 270)) {
            val sw = if (rot % 180 == 0) w else h; val sh = if (rot % 180 == 0) h else w
            val stride = sw * 4 + 8; val src = ByteArray(stride * sh)
            for (y in 0 until h) for (x in 0 until w) {
                // Where upright pixel (x, y) sits in the sensor buffer that has to be turned `rot` degrees clockwise.
                val (sx, sy) = when (rot) { 90 -> y to (sh - 1 - x); 180 -> (sw - 1 - x) to (sh - 1 - y); 270 -> (sw - 1 - y) to x; else -> x to y }
                src[sy * stride + sx * 4] = value(x, y)
            }
            val out = rgbaToUprightBgr(src, sw, sh, stride, rot)
            assertEquals(w, out.w)
            for (y in 0 until h) for (x in 0 until w) assertEquals("rot $rot at $x,$y", value(x, y).toInt(), out.at(x, y, 2))
        }
    }

    @Test fun cameraScreenRunsAndFieldTestOpens() {
        ui.onNodeWithTag("verdict").assertIsDisplayed()
        ui.onNodeWithText(app.getString(R.string.field_test)).performClick()
        ui.onNodeWithText(app.getString(R.string.record)).assertIsDisplayed()
        ui.onNodeWithText(app.getString(R.string.s_print)).performClick()
        ui.onNodeWithText(app.getString(R.string.close)).performClick()
        ui.onNodeWithText(app.getString(R.string.switch_camera)).performClick()
        SystemClock.sleep(4000) // the camera restarts and frames flow without a crash
        ui.onNodeWithTag("verdict").assertIsDisplayed()
    }
}
