package com.jdlabs.faceliveness

import android.content.Context
import android.content.Intent
import android.view.View
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.FileProvider
import pad.Attempt
import pad.Summary
import pad.Verdict
import java.io.File

private val Ink = Color(0xFF0B1014)
private val Green = Color(0xFF15803D)
private val Red = Color(0xFFB91C1C)
private val Neutral = Color(0xFF334155)

@Composable
fun LivenessTheme(content: @Composable () -> Unit) = MaterialTheme(
    colorScheme = darkColorScheme(primary = Color(0xFF2DD4BF), onPrimary = Ink, background = Ink, surface = Color(0xFF151C22), secondaryContainer = Color(0xFF134E4A)),
    content = { Surface(color = Ink, contentColor = Color.White, content = content) },
)

fun Verdict.color() = when (this) { Verdict.REAL -> Green; Verdict.NON_REAL -> Red; else -> Neutral }
fun Verdict.label() = when (this) {
    Verdict.REAL -> R.string.real; Verdict.NON_REAL -> R.string.non_real; Verdict.CHECKING -> R.string.checking
    Verdict.TOO_FAR -> R.string.too_far; Verdict.NO_FACE -> R.string.no_face
}

@Composable
fun PermissionScreen(onAsk: () -> Unit) = Column(Modifier.fillMaxSize().safeDrawingPadding().padding(32.dp), Arrangement.Center, Alignment.CenterHorizontally) {
    Text(stringResource(R.string.camera_needed), textAlign = TextAlign.Center, fontSize = 18.sp)
    Spacer(Modifier.height(24.dp))
    Button(onAsk) { Text(stringResource(R.string.allow)) }
}

@Composable
fun LiveScreen(ui: UiState, camera: View?, mirrored: Boolean, error: String?, onSwitch: () -> Unit) {
    var testing by rememberSaveable { mutableStateOf(false) }
    BoxWithConstraints(Modifier.fillMaxSize().safeDrawingPadding()) { val panel = minOf(340.dp, maxHeight * .42f); Column(Modifier.fillMaxSize()) {
        Box(Modifier.weight(1f).fillMaxWidth()) {
            if (camera != null) AndroidView({ camera }, Modifier.fillMaxSize())
            FaceBox(ui, mirrored)
            Row(Modifier.fillMaxWidth().padding(8.dp), Arrangement.SpaceBetween) {
                FilledTonalButton({ testing = !testing }) { Text(stringResource(if (testing) R.string.close else R.string.field_test)) }
                FilledTonalButton(onSwitch) { Text(stringResource(R.string.switch_camera)) }
            }
            if (ui.luma < DARK) Text(stringResource(R.string.low_light), Modifier.align(Alignment.BottomCenter).padding(12.dp).background(Color(0xCC0B1014), RoundedCornerShape(12.dp)).padding(horizontal = 14.dp, vertical = 8.dp))
            error?.let { Text(stringResource(R.string.camera_error, it), Modifier.align(Alignment.Center).background(Red).padding(16.dp)) }
        }
        if (testing) FieldTest(ui, panel)
        VerdictBar(ui)
    } }
}

@Composable
private fun FaceBox(ui: UiState, mirrored: Boolean) = Canvas(Modifier.fillMaxSize()) {
    val f = ui.face ?: return@Canvas
    val s = maxOf(size.width / ui.frameW, size.height / ui.frameH) // the preview fills and crops the same way
    val dx = (size.width - ui.frameW * s) / 2; val dy = (size.height - ui.frameH * s) / 2
    val x = if (mirrored) ui.frameW - f.x - f.w else f.x
    drawRoundRect(ui.decision.verdict.color().let { if (it == Neutral) Color.White else it }, Offset(dx + x * s, dy + f.y * s), Size(f.w * s, f.h * s), CornerRadius(28f), Stroke(8f))
}

@Composable
private fun VerdictBar(ui: UiState) = Column(
    Modifier.fillMaxWidth().background(ui.decision.verdict.color()).padding(horizontal = 16.dp, vertical = 14.dp), horizontalAlignment = Alignment.CenterHorizontally,
) {
    Text(stringResource(ui.decision.verdict.label()), Modifier.testTag("verdict").semantics { liveRegion = LiveRegionMode.Polite },
        color = Color.White, fontSize = 30.sp, lineHeight = 36.sp, fontWeight = FontWeight.Bold, textAlign = TextAlign.Center)
    Spacer(Modifier.height(8.dp))
    val decided = ui.decision.verdict == Verdict.REAL || ui.decision.verdict == Verdict.NON_REAL
    Row(Modifier.fillMaxWidth(), Arrangement.SpaceEvenly) {
        Metric(R.string.confidence, if (decided) "%.0f%%".format(ui.decision.confidence * 100) else "–")
        Metric(R.string.latency, "%.0f ms".format(ui.latencyMs))
        Metric(R.string.fps, "%.0f".format(ui.fps))
    }
}

@Composable
private fun Metric(label: Int, value: String) = Column(horizontalAlignment = Alignment.CenterHorizontally) {
    Text(value, color = Color.White, fontWeight = FontWeight.SemiBold, fontSize = 18.sp)
    Text(stringResource(label), color = Color.White, fontSize = 13.sp)
}

val SPECIES = listOf(Attempt.LIVE to R.string.s_live, "phone_photo" to R.string.s_phone_photo, "phone_video" to R.string.s_phone_video, "screen" to R.string.s_screen, "print" to R.string.s_print)
/** Mean brightness (0-255) under which real faces are rejected too often. */
const val DARK = 50
private const val ATTEMPT_MS = 4000L

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun FieldTest(ui: UiState, maxHeight: Dp) {
    val context = LocalContext.current
    val file = remember { File(context.filesDir, "results/field-test.csv").apply { parentFile?.mkdirs() } }
    var attempts by remember { mutableStateOf(if (file.exists()) file.readLines().mapNotNull(Attempt::parse) else emptyList()) }
    var species by rememberSaveable { mutableStateOf(Attempt.LIVE) }
    var started by remember { mutableLongStateOf(0L) }
    val seen = remember { mutableListOf<Pair<Long, UiState>>() }

    LaunchedEffect(ui.frame) {
        if (started == 0L) return@LaunchedEffect
        val now = System.currentTimeMillis()
        seen += now to ui
        if (now - started < ATTEMPT_MS) return@LaunchedEffect
        // Strict for attacks: a single REAL during the attempt means the attack got through. Live people get the final answer.
        val verdicts = seen.map { it.second.decision.verdict }.filter { it == Verdict.REAL || it == Verdict.NON_REAL }
        val verdict = when { verdicts.isEmpty() -> Verdict.CHECKING; species != Attempt.LIVE && Verdict.REAL in verdicts -> Verdict.REAL; else -> verdicts.last() }
        val first = seen.firstOrNull { it.second.decision.verdict in setOf(Verdict.REAL, Verdict.NON_REAL) }?.first
        val scored = seen.map { it.second.logit }.filter { it != 0f }
        val a = Attempt(now, species, verdict, if (scored.isEmpty()) 0f else scored.average().toFloat(), first?.minus(started) ?: -1, seen.size, seen.map { it.second.luma }.average().toInt())
        if (!file.exists()) file.writeText(Attempt.HEADER + "\n")
        file.appendText(a.csv() + "\n"); attempts = attempts + a; started = 0L
    }

    Column(Modifier.fillMaxWidth().heightIn(max = maxHeight).background(Color(0xFF151C22)).verticalScroll(rememberScrollState()).padding(12.dp)) {
        Text(stringResource(R.string.what_shown), fontWeight = FontWeight.SemiBold)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            SPECIES.forEach { (id, label) -> FilterChip(species == id, { species = id }, { Text(stringResource(label)) }, enabled = started == 0L) }
        }
        Button({ seen.clear(); started = System.currentTimeMillis() }, Modifier.fillMaxWidth(), enabled = started == 0L) { Text(stringResource(if (started == 0L) R.string.record else R.string.recording)) }
        attempts.lastOrNull()?.let { Text(stringResource(R.string.last_result, stringResource(it.verdict.label())), Modifier.padding(top = 4.dp)) }
        val s = Summary.of(attempts)
        Text(stringResource(R.string.attempts, s.live, attempts.size - s.live), Modifier.padding(top = 8.dp), fontWeight = FontWeight.SemiBold)
        Rate(R.string.apcer, s.apcer); Rate(R.string.bpcer, s.bpcer); Rate(R.string.acer, s.acer)
        if (attempts.isNotEmpty()) {
            Text(stringResource(R.string.few), fontSize = 13.sp, color = Color(0xFFCBD5E1))
            Row { TextButton({ share(context, file) }) { Text(stringResource(R.string.share)) }; TextButton({ file.delete(); attempts = emptyList() }) { Text(stringResource(R.string.clear)) } }
        }
    }
}

@Composable
private fun Rate(label: Int, value: Float?) = Row(Modifier.fillMaxWidth().padding(vertical = 2.dp), Arrangement.SpaceBetween) {
    Text(stringResource(label), Modifier.weight(1f)); Text(value?.let { "%.1f%%".format(it * 100) } ?: "–", Modifier.padding(start = 12.dp), fontWeight = FontWeight.SemiBold)
}

private fun share(context: Context, file: File) {
    val uri = FileProvider.getUriForFile(context, context.packageName + ".files", file)
    context.startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).setType("text/csv").putExtra(Intent.EXTRA_STREAM, uri).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), null))
}
