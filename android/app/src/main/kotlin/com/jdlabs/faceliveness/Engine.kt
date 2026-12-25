package com.jdlabs.faceliveness

import android.content.res.AssetManager
import org.json.JSONObject
import pad.Bgr
import pad.Decider
import pad.Face
import pad.FaceDetector
import pad.SpoofScorer
import java.nio.ByteBuffer
import java.nio.channels.FileChannel

/** Loads the models from the APK and turns one frame into a spoof logit. Use from one thread. */
class Engine(private val assets: AssetManager) : AutoCloseable {
    private val config = JSONObject(assets.open("config.json").bufferedReader().use { it.readText() })
    private val threads = Runtime.getRuntime().availableProcessors().coerceIn(1, 4)
    private val faces = FaceDetector(model("yunet_320.onnx"), threads)
    private val scorer = SpoofScorer(model("minifas_v2.onnx"), model("minifas_v1se.onnx"), model(config.getString("clip_model")),
        config.getDouble("clip_crop").toFloat(), config.getDouble("minifas_weight").toFloat(), threads)

    /** Models are stored uncompressed in the APK and mapped from there, not copied to the Java heap. */
    private fun model(name: String): ByteBuffer = assets.openFd(name).use { fd ->
        fd.createInputStream().channel.use { it.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.length) }
    }

    fun decider() = Decider(config.getDouble("threshold").toFloat(), config.getInt("min_frames"), config.getInt("window"),
        hysteresis = config.getDouble("hysteresis").toFloat(), minFaceFraction = config.getDouble("min_face_fraction").toFloat())

    fun detect(img: Bgr): Face? = faces.detect(img).maxByOrNull { it.area }
    fun logit(img: Bgr, face: Face): Float = scorer.score(img, face)

    override fun close() { faces.close(); scorer.close() }
}
