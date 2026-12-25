package pad

import org.junit.Assert.*
import org.junit.Test

class DeciderTest {
    private val face = Face(100f, 100f, 200f, 250f, .9f)
    private fun feed(d: Decider, logit: Float, n: Int, start: Long = 0): Decision {
        var r = Decision(Verdict.NO_FACE, 0f, 1f, 0)
        repeat(n) { assertNull(d.track(face, 640, start + it * 33L)); r = d.add(logit) }
        return r
    }

    @Test fun realNeedsSeveralFrames() {
        val d = Decider(0f)
        assertEquals(Verdict.CHECKING, feed(d, -5f, 2).verdict)
        assertEquals(Verdict.REAL, feed(d, -5f, 1, 66).verdict)
    }
    @Test fun attackIsRejected() = assertEquals(Verdict.NON_REAL, feed(Decider(0f), 2f, 3).verdict)
    @Test fun borderlineIsNotReal() = assertEquals(Verdict.NON_REAL, feed(Decider(0f), 0f, 5).verdict)
    @Test fun brokenScoreCountsAsAttack() = assertEquals(Verdict.NON_REAL, feed(Decider(0f), Float.NaN, 3).verdict)
    @Test fun swappingTheFaceClearsTheEvidence() {
        val d = Decider(0f); feed(d, -5f, 8)
        assertNull(d.track(face.copy(x = 420f), 640, 300))
        assertEquals("a photo slid in after a real face must start from zero", Verdict.CHECKING, d.add(5f).verdict)
    }
    @Test fun aGapClearsTheEvidence() {
        val d = Decider(0f); feed(d, -5f, 8)
        d.track(face, 640, 5000)
        assertEquals(Verdict.CHECKING, d.add(-5f).verdict)
    }
    @Test fun leavingReportsNoFace() {
        val d = Decider(0f); feed(d, -5f, 8)
        assertNull("one missed detection is tolerated", d.track(null, 640, 300))
        assertEquals(Verdict.NO_FACE, d.track(null, 640, 1000))
    }
    @Test fun farFacesGetNoVerdict() = assertEquals(Verdict.TOO_FAR, Decider(0f).track(face.copy(w = 60f), 640, 0))
    @Test fun hysteresisStopsFlicker() {
        val d = Decider(0f, window = 3); feed(d, 1f, 3)
        assertEquals(Verdict.NON_REAL, feed(d, -0.3f, 3, 100).verdict)
        assertEquals(Verdict.REAL, feed(d, -1f, 3, 200).verdict)
    }
    @Test fun summaryUsesWorstAttackType() {
        fun a(s: String, v: Verdict) = Attempt(1, s, v, 0f, 0, 9, 100)
        val s = Summary.of(listOf(a("live", Verdict.REAL), a("live", Verdict.NON_REAL), a("print", Verdict.NON_REAL), a("print", Verdict.NON_REAL),
            a("phone_photo", Verdict.REAL), a("phone_photo", Verdict.NON_REAL), a("phone_photo", Verdict.CHECKING), a("phone_photo", Verdict.NON_REAL)))
        assertEquals(.5f, s.bpcer!!, 0f); assertEquals(.25f, s.apcer!!, 0f); assertEquals(.375f, s.acer!!, 0f)
    }
    @Test fun attemptSurvivesCsv() { val a = Attempt(5, "print", Verdict.NON_REAL, 1.5f, 120, 40, 90); assertEquals(a, Attempt.parse(a.csv())); assertNull(Attempt.parse(Attempt.HEADER)) }
}
