plugins { alias(libs.plugins.kotlin.jvm) }

java { sourceCompatibility = JavaVersion.VERSION_11; targetCompatibility = JavaVersion.VERSION_11 }
kotlin { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_11) } }

dependencies {
    compileOnly(libs.onnxruntime.jvm)      // the app supplies the Android build of the same API
    testImplementation(libs.onnxruntime.jvm)
    testImplementation(libs.junit)
    testImplementation(libs.json)
}

tasks.test {
    val root = rootDir.parentFile
    systemProperty("repo", root.path)
    inputs.dir(root.resolve("models")); inputs.dir(root.resolve("tests/golden"))
    testLogging { events("passed", "failed"); showStandardStreams = true; exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL }
}
