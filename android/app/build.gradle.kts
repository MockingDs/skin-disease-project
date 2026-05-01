plugins {
    id("com.android.application")
}

android {
    namespace = "com.example.skindisease"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.example.skindisease"
        minSdk = 26          // FIX 1: PyTorch 2.x hard-requires minSdk 26, not 24
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"

        // FIX 2: armeabi-v7a was dropped in PyTorch 2.x — remove it.
        // Keeping it forces Gradle to resolve a native ABI that doesn't exist
        // in the PyTorch 2.x AAR, which causes the ArtifactResolveException.
        ndk {
            abiFilters += listOf("arm64-v8a", "x86_64")
        }

        // FIX 3: tell aapt NOT to compress .pt files inside the APK.
        // Compressed files cannot be memory-mapped; Module.load() will crash
        // at runtime with "failed to mmap" if this is missing.
        androidResources {
            noCompress += "pt"
        }

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    // FIX 4: PyTorch and SoLoader both bundle libfbjni.so and libc++_shared.so.
    // Without pickFirst, Gradle throws "more than one file found" which surfaces
    // as an ArtifactResolveException on the runtime classpath.
    packaging {
        jniLibs {
            pickFirsts += setOf(
                "lib/arm64-v8a/libc++_shared.so",
                "lib/x86_64/libc++_shared.so",
                "lib/arm64-v8a/libfbjni.so",
                "lib/x86_64/libfbjni.so"
            )
        }
    }
}

dependencies {
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.constraintlayout:constraintlayout:2.1.4")
    implementation("androidx.gridlayout:gridlayout:1.0.0")

    // PyTorch 2.1.0 — lite and full were merged in 2.x, use these two together.
    // torchvision must match pytorch_android exactly.
    implementation("org.pytorch:pytorch_android:2.1.0")
    implementation("org.pytorch:pytorch_android_torchvision:2.1.0")

    implementation("com.facebook.soloader:soloader:0.10.5")

    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.1.5")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.5.1")
}