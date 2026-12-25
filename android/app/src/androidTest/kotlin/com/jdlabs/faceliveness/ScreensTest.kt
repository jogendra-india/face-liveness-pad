package com.jdlabs.faceliveness

import android.Manifest
import android.content.Context
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.view.View
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.requiredSize
import androidx.compose.material3.Text
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.semantics.SemanticsNode
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.rule.GrantPermissionRule
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import pad.Attempt
import pad.Decision
import pad.Face
import pad.Verdict
import java.io.File
import java.util.Locale

/** Every state of every screen, in English and Hindi, on a normal phone and on a small phone with large font. Faces are drawings. */
@RunWith(AndroidJUnit4::class)
class ScreensTest {
    @get:Rule(order = 0) val permission: GrantPermissionRule = GrantPermissionRule.grant(Manifest.permission.CAMERA)
    @get:Rule(order = 1) val ui = createAndroidComposeRule<MainActivity>()
    private val app = InstrumentationRegistry.getInstrumentation().targetContext

    private enum class Scene { PERSON, PHONE, PRINT }

    private class Drawing(context: Context, private val scene: Scene, private val dim: Boolean = false) : View(context) {
        private val p = Paint(Paint.ANTI_ALIAS_FLAG)
        private fun Canvas.oval(cx: Float, cy: Float, rx: Float, ry: Float, c: Long) { p.color = c.toInt(); drawOval(RectF(cx - rx, cy - ry, cx + rx, cy + ry), p) }
        private fun Canvas.box(l: Float, t: Float, r: Float, b: Float, round: Float, c: Long) { p.color = c.toInt(); drawRoundRect(RectF(l, t, r, b), round, round, p) }
        private fun Canvas.person(cx: Float, cy: Float, s: Float) {
            box(cx - 1.75f * s, cy + 1.75f * s, cx + 1.75f * s, cy + 5f * s, s, 0xFF0F766E)
            box(cx - .4f * s, cy + .9f * s, cx + .4f * s, cy + 2.1f * s, .3f * s, 0xFFB97A50)
            oval(cx, cy - .25f * s, 1.12f * s, 1.3f * s, 0xFF2A1A12)
            oval(cx, cy + .1f * s, .95f * s, 1.2f * s, 0xFFCB8D62)
            box(cx - .8f * s, cy - 1.15f * s, cx + .8f * s, cy - .65f * s, .3f * s, 0xFF2A1A12)
            for (d in listOf(-1, 1)) {
                oval(cx + d * .4f * s, cy - .05f * s, .17f * s, .11f * s, 0xFFFFFFFF); oval(cx + d * .4f * s, cy - .05f * s, .085f * s, .1f * s, 0xFF1C1210)
                box(cx + d * .4f * s - .2f * s, cy - .33f * s, cx + d * .4f * s + .2f * s, cy - .26f * s, .03f * s, 0xFF2A1A12)
            }
            box(cx - .07f * s, cy + .05f * s, cx + .07f * s, cy + .42f * s, .07f * s, 0xFFB4744A)
            box(cx - .3f * s, cy + .68f * s, cx + .3f * s, cy + .8f * s, .06f * s, 0xFF9B3F3F)
        }
        override fun onDraw(c: Canvas) {
            val w = width.toFloat(); val h = height.toFloat()
            c.box(0f, 0f, w, h, 0f, 0xFFD9CDBD); c.box(w * .62f, h * .08f, w * .95f, h * .4f, 12f, 0xFFB9D3DC); c.box(0f, h * .8f, w, h, 0f, 0xFFB59F86)
            when (scene) {
                Scene.PERSON -> c.person(w / 2, h * .46f, w * .24f)
                Scene.PHONE -> {
                    c.box(w * .2f, h * .14f, w * .8f, h * .92f, w * .06f, 0xFF111418); c.save(); c.clipRect(w * .23f, h * .18f, w * .77f, h * .88f)
                    c.box(0f, 0f, w, h, 0f, 0xFFA9C4D6); c.person(w / 2, h * .47f, w * .19f); c.restore()
                    for (i in 0..3) c.box(w * .74f, h * (.5f + .08f * i), w * .87f, h * (.56f + .08f * i), w * .03f, 0xFFCB8D62)
                }
                Scene.PRINT -> {
                    c.save(); c.rotate(-4f, w / 2, h / 2); c.box(w * .14f, h * .12f, w * .86f, h * .86f, 4f, 0xFFFDFDFB); c.clipRect(w * .19f, h * .16f, w * .81f, h * .78f)
                    c.box(0f, 0f, w, h, 0f, 0xFFCFC6B4); c.person(w / 2, h * .46f, w * .2f); c.restore()
                }
            }
            if (dim) c.box(0f, 0f, w, h, 0f, 0xA0000000)
        }
    }

    /** Speed as measured on the emulator, so that a screenshot never promises more than was measured. Frame size equals the view size, so that the box can be given in fractions of the picture. */
    private fun state(v: Verdict, confidence: Float, cy: Float, half: Float, luma: Int = 130, w: Int = 1080, h: Int = 1500) =
        UiState(Decision(v, confidence, if (v == Verdict.REAL) 1 - confidence else confidence, 8), Face(w * (.5f - half), h * cy - w * half * 1.25f, 2 * w * half, 2.5f * w * half, .9f), w, h, 118f, 8f, -3f, luma, 100)

    private fun localized(lang: String): Context = app.createConfigurationContext(Configuration(app.resources.configuration).apply { setLocale(Locale(lang)) })

    private fun show(lang: String, small: Boolean, s: UiState, scene: Scene, dim: Boolean = false, permission: Boolean = false) {
        val ctx = localized(lang)
        ui.activity.runOnUiThread {
            ui.activity.setContent {
                val d = LocalDensity.current
                CompositionLocalProvider(LocalConfiguration provides ctx.resources.configuration, LocalContext provides ctx, LocalDensity provides Density(d.density, if (small) 1.6f else 1f)) {
                    LivenessTheme {
                        Box(if (small) Modifier.requiredSize(320.dp, 568.dp) else Modifier.fillMaxSize()) {
                            if (permission) PermissionScreen {} else androidx.compose.runtime.key(scene, dim) { LiveScreen(s, Drawing(ui.activity, scene, dim), false, null) {} }
                        }
                    }
                }
            }
        }
        ui.waitForIdle()
    }

    /** No text may be cut: not by its own box, and not by the edge of the screen unless it is in the scrolling panel. */
    private fun noCutText(where: String) {
        fun scrolls(n: SemanticsNode): Boolean = generateSequence(n) { it.parent }.any { it.config.contains(SemanticsProperties.VerticalScrollAxisRange) }
        val nodes = ui.onAllNodes(SemanticsMatcher.keyIsDefined(SemanticsProperties.Text), useUnmergedTree = true).fetchSemanticsNodes()
        assertTrue("$where: no text", nodes.isNotEmpty())
        for (n in nodes) {
            val text = n.config[SemanticsProperties.Text].joinToString()
            val out = mutableListOf<TextLayoutResult>()
            ui.runOnUiThread { n.config.getOrNull(SemanticsActions.GetTextLayoutResult)?.action?.invoke(out) }
            for (t in out) {
                assertTrue("$where: '$text' does not fit its box", !cut(t))
                // A single word that is broken over two lines is as hard to read as a cut one.
                for (l in 0 until t.lineCount - 1) { val end = t.getLineEnd(l); assertTrue("$where: '$text' breaks inside a word", text.getOrNull(end - 1)?.isWhitespace() != false || text[end - 1] in "/-,") }
            }
            if (!scrolls(n)) { assertEquals("$where: '$text' is cut", n.size.width.toFloat(), n.boundsInRoot.width, 1.5f); assertEquals("$where: '$text' is cut", n.size.height.toFloat(), n.boundsInRoot.height, 1.5f) }
        }
    }

    /** hasVisualOverflow compares with the paragraph's maximum width, which flags text that fits. The drawn lines are what counts. */
    private fun cut(t: TextLayoutResult) = t.multiParagraph.didExceedMaxLines || t.multiParagraph.height > t.size.height + 1 ||
        (0 until t.lineCount).any { t.getLineRight(it) - t.getLineLeft(it) > t.size.width + 1 }

    @Test fun theCutTextCheckCatchesCutText() {
        ui.activity.runOnUiThread { ui.activity.setContent { Text("Much too long for this box", Modifier.requiredSize(40.dp, 16.dp), maxLines = 1) } }
        ui.waitForIdle()
        assertTrue(runCatching { noCutText("self test") }.exceptionOrNull() is AssertionError)
    }

    private fun shot(lang: String, name: String) {
        InstrumentationRegistry.getInstrumentation().waitForIdleSync(); Thread.sleep(400)
        val b = InstrumentationRegistry.getInstrumentation().uiAutomation.takeScreenshot()
        val f = File(app.getExternalFilesDir(null), "screens/$lang/$name.png").apply { parentFile!!.mkdirs() }
        f.outputStream().use { b.compress(Bitmap.CompressFormat.PNG, 100, it) }
    }

    @Test fun allScreensInBothLanguagesAndSizes() {
        val csv = File(app.filesDir, "results/field-test.csv"); val before = if (csv.exists()) csv.readBytes() else null
        try {
            for (lang in listOf("en", "hi")) for (small in listOf(false, true)) {
                val at = "$lang ${if (small) "small phone, large font" else "normal"}"; val r = localized(lang).resources
                fun check(name: String, s: UiState, scene: Scene, dim: Boolean = false) {
                    show(lang, small, s, scene, dim)
                    ui.onNodeWithTag("verdict").assertIsDisplayed(); ui.onNodeWithText(r.getString(s.decision.verdict.label())).assertIsDisplayed()
                    noCutText("$at $name"); if (!small) shot(lang, name)
                }
                csv.delete()
                check("01_real", state(Verdict.REAL, .97f, .47f, .24f), Scene.PERSON)
                check("02_phone", state(Verdict.NON_REAL, .99f, .48f, .19f), Scene.PHONE)
                check("03_print", state(Verdict.NON_REAL, .98f, .47f, .2f), Scene.PRINT)
                check("04_low_light", state(Verdict.CHECKING, 0f, .47f, .24f, luma = 30), Scene.PERSON, true)
                check("too_far", state(Verdict.TOO_FAR, 0f, .47f, .1f), Scene.PERSON)
                check("no_face", UiState(), Scene.PERSON)

                // Sample attempts, made up for this test. One attack in 40 gets through.
                csv.parentFile!!.mkdirs()
                csv.writeText((listOf(Attempt.HEADER) + (0 until 30).map { Attempt(it.toLong(), Attempt.LIVE, if (it < 2) Verdict.NON_REAL else Verdict.REAL, -3f, 400, 80, 120).csv() } +
                    (0 until 40).map { Attempt(it.toLong(), if (it < 20) "phone_video" else "print", if (it == 7) Verdict.REAL else Verdict.NON_REAL, 3f, 400, 80, 120).csv() }).joinToString("\n", postfix = "\n"))
                show(lang, small, state(Verdict.REAL, .96f, .47f, .24f), Scene.PERSON)
                ui.onNodeWithText(r.getString(R.string.field_test)).performClick(); ui.waitForIdle()
                noCutText("$at field test")
                if (!small) shot(lang, "05_field_test")
                for (id in listOf(R.string.s_print, R.string.record, R.string.bpcer, R.string.acer, R.string.share)) ui.onNodeWithText(r.getString(id)).performScrollTo().assertIsDisplayed()
                ui.onNodeWithTag("verdict").assertIsDisplayed()
                show(lang, small, UiState(), Scene.PERSON, permission = true); noCutText("$at permission")
                ui.onNodeWithText(r.getString(R.string.allow)).assertIsDisplayed()
            }
        } finally { if (before == null) csv.delete() else csv.writeBytes(before) }
    }
}
