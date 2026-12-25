package pad

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

enum class Verdict { NO_FACE, TOO_FAR, CHECKING, REAL, NON_REAL }

data class Decision(val verdict: Verdict, val confidence: Float, val spoofProbability: Float, val frames: Int)

/**
 * Turns per-frame spoof logits into a verdict. It fails closed: REAL has to be earned over several frames of the same
 * face, NON-REAL is the answer whenever the evidence is not clearly live.
 */
class Decider(
    /** Mean logit below which the face is accepted as real. */
    private val threshold: Float,
    private val minFrames: Int = 3,
    private val window: Int = 8,
    private val maxGapMs: Long = 400,
    /** After a NON-REAL verdict the face has to be this much more convincing before it flips to REAL. */
    private val hysteresis: Float = 0.5f,
    /** Face width as a share of the shorter side of the frame. Smaller faces get "come closer" instead of a verdict. */
    private val minFaceFraction: Float = 0.3f,
) {
    private val logits = ArrayDeque<Float>()
    private var lastFace: Face? = null
    private var lastMs = 0L
    private var last = Verdict.NO_FACE

    /** Must be asked before scoring: a new or moved face starts from zero evidence. */
    fun track(face: Face?, shortSide: Int, nowMs: Long): Verdict? {
        val previous = lastFace
        if (previous != null && (nowMs - lastMs > maxGapMs || face != null && iou(previous, face) < 0.3f)) reset()
        if (face == null) return if (lastFace == null) Verdict.NO_FACE else null // a brief detector miss keeps the state
        lastFace = face; lastMs = nowMs
        if (face.w / shortSide < minFaceFraction) { logits.clear(); last = Verdict.TOO_FAR; return Verdict.TOO_FAR }
        return null
    }

    fun add(logit: Float): Decision {
        logits.addLast(if (logit.isFinite()) logit else MAX_LOGIT) // a broken score counts as an attack
        while (logits.size > window) logits.removeFirst()
        return current()
    }

    fun current(): Decision {
        if (logits.isEmpty()) return Decision(Verdict.CHECKING, 0f, 1f, 0)
        val mean = logits.average().toFloat()
        val limit = if (last == Verdict.NON_REAL) threshold - hysteresis else threshold
        val p = 1 / (1 + exp(-(mean - threshold).coerceIn(-MAX_LOGIT, MAX_LOGIT)))
        if (logits.size < minFrames) return Decision(Verdict.CHECKING, 0f, p, logits.size)
        last = if (mean < limit) Verdict.REAL else Verdict.NON_REAL
        return Decision(last, max(p, 1 - p), p, logits.size)
    }

    fun reset() { logits.clear(); lastFace = null; last = Verdict.NO_FACE }

    private fun iou(a: Face, b: Face): Float {
        val w = max(0f, min(a.x + a.w, b.x + b.w) - max(a.x, b.x)); val h = max(0f, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
        return w * h / (a.area + b.area - w * h)
    }

    private companion object { const val MAX_LOGIT = 30f }
}
