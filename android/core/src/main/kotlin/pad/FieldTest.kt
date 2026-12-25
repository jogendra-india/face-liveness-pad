package pad

/** One recorded presentation in the in-app field test. No picture is ever stored. */
data class Attempt(val time: Long, val species: String, val verdict: Verdict, val logit: Float, val firstVerdictMs: Long, val frames: Int, val luma: Int) {
    val isAttack get() = species != LIVE
    fun csv() = "$time,$species,${if (isAttack) 1 else 0},$verdict,$logit,$firstVerdictMs,$frames,$luma"

    companion object {
        const val LIVE = "live"
        const val HEADER = "time,species,attack,verdict,mean_logit,first_verdict_ms,frames,luma"
        fun parse(line: String): Attempt? = line.split(",").takeIf { it.size == 8 && it[0] != "time" }?.let {
            runCatching { Attempt(it[0].toLong(), it[1], Verdict.valueOf(it[3]), it[4].toFloat(), it[5].toLong(), it[6].toInt(), it[7].toInt()) }.getOrNull()
        }
    }
}

/** ISO/IEC 30107-3 style summary. Anything but REAL is a rejection, including "no verdict". */
data class Summary(val live: Int, val rejected: Int, val attacks: Map<String, Pair<Int, Int>>) {
    val bpcer: Float? get() = if (live == 0) null else rejected.toFloat() / live
    /** APCER of the worst attack type. */
    val apcer: Float? get() = attacks.values.maxOfOrNull { (n, accepted) -> accepted.toFloat() / n }
    val acer: Float? get() = bpcer?.let { b -> apcer?.let { (it + b) / 2 } }

    companion object {
        fun of(all: List<Attempt>): Summary {
            val live = all.filter { !it.isAttack }
            return Summary(live.size, live.count { it.verdict != Verdict.REAL },
                all.filter { it.isAttack }.groupBy { it.species }.mapValues { (_, v) -> v.size to v.count { it.verdict == Verdict.REAL } })
        }
    }
}
