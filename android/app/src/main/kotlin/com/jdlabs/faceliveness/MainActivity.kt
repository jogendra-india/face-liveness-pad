package com.jdlabs.faceliveness

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Size
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.lifecycle.awaitInstance
import androidx.camera.view.PreviewView
import androidx.compose.runtime.*
import androidx.compose.ui.platform.LocalContext
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import kotlinx.coroutines.flow.MutableStateFlow
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContent { LivenessTheme { Root() } }
    }
}

@Composable
private fun Root() {
    val context = LocalContext.current
    var granted by remember { mutableStateOf(ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) }
    val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted = it }
    LaunchedEffect(Unit) { if (!granted) ask.launch(Manifest.permission.CAMERA) }
    if (granted) CameraScreen() else PermissionScreen { ask.launch(Manifest.permission.CAMERA) }
}

@Composable
private fun CameraScreen() {
    val context = LocalContext.current
    val owner = LocalLifecycleOwner.current
    val state = remember { MutableStateFlow(UiState()) }
    val view = remember { PreviewView(context).apply { implementationMode = PreviewView.ImplementationMode.COMPATIBLE } }
    var front by remember { mutableStateOf(true) }
    var error by remember { mutableStateOf<String?>(null) }

    val worker = remember { Executors.newSingleThreadExecutor() }
    val engine = remember { lazy { Engine(context.assets) } } // loaded on the worker, not on the UI thread
    DisposableEffect(Unit) { onDispose { worker.execute { if (engine.isInitialized()) engine.value.close() }; worker.shutdown() } }

    LaunchedEffect(front) {
        try {
            val provider = ProcessCameraProvider.awaitInstance(context)
            val wanted = if (front) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA
            val selector = if (provider.hasCamera(wanted)) wanted else provider.availableCameraInfos.first().cameraSelector
            val ratio = AspectRatioStrategy(AspectRatio.RATIO_4_3, AspectRatioStrategy.FALLBACK_RULE_AUTO)
            val preview = Preview.Builder().setResolutionSelector(ResolutionSelector.Builder().setAspectRatioStrategy(ratio).build()).build()
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .setResolutionSelector(ResolutionSelector.Builder().setAspectRatioStrategy(ratio)
                    .setResolutionStrategy(ResolutionStrategy(Size(1280, 960), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)).build())
                .build()
            state.value = UiState()
            val analyzer = lazy { Analyzer(engine.value, state) }
            analysis.setAnalyzer(worker) { analyzer.value.analyze(it) }
            provider.unbindAll()
            provider.bindToLifecycle(owner, selector, preview, analysis)
            preview.surfaceProvider = view.surfaceProvider
            error = null
        } catch (e: Exception) {
            error = e.message ?: e.javaClass.simpleName
        }
    }
    val ui by state.collectAsState()
    val dark = ui.luma < DARK
    LaunchedEffect(dark) { // in a dark room the screen itself lights the face
        (context as? ComponentActivity)?.window?.let { w ->
            w.attributes = w.attributes.apply { screenBrightness = if (dark) 1f else WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE }
        }
    }
    LiveScreen(ui, view, mirrored = front, error = error, onSwitch = { front = !front })
}
