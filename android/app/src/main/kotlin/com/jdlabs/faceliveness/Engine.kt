package com.jdlabs.faceliveness

import android.content.res.AssetManager
import org.json.JSONObject
import pad.Bgr
import pad.Decider
import pad.Face
import pad.FaceDetector
import pad.SpoofScorer

/** Loads the models from the APK and turns one frame into a spoof logit. Use from one thread. */
class Engine(private val assets: AssetManager) : AutoCloseable {
    private val config = JSONObject(String(bytes("config.json")))
    private val threads = Runtime.getRuntime().availableProcessors().coerceIn(1, 4)
    private val faces = FaceDetector(bytes("yunet_320.onnx"), threads)
    private val scorer = SpoofScorer(bytes("minifas_v2.onnx"), bytes("minifas_v1se.onnx"), bytes(config.getString("clip_model")),
        config.getDouble("clip_crop").toFloat(), config.getDouble("minifas_weight").toFloat(), threads)

    private fun bytes(name: String) = assets.open(name).use { it.readBytes() }

    fun decider() = Decider(config.getDouble("threshold").toFloat(), config.getInt("min_frames"), config.getInt("window"),
        hysteresis = config.getDouble("hysteresis").toFloat(), minRelativeWidth = config.getDouble("min_relative_face_width").toFloat())

    fun detect(img: Bgr): Face? = faces.detect(img).maxByOrNull { it.area }
    fun logit(img: Bgr, face: Face): Float = scorer.score(img, face)

    override fun close() { faces.close(); scorer.close() }
}
