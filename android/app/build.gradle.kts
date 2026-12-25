plugins { alias(libs.plugins.android.application); alias(libs.plugins.kotlin.android); alias(libs.plugins.kotlin.compose) }
android { namespace = "com.jdlabs.faceliveness"; compileSdk = 36; defaultConfig { minSdk = 26 } }
