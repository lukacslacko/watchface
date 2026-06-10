plugins {
    kotlin("jvm") version "2.0.21"
    application
}

repositories {
    mavenCentral()
}

dependencies {
    implementation("org.openpnp:opencv:4.9.0-0")
}

sourceSets {
    main {
        kotlin {
            srcDir("src/main/kotlin")
            // compile the exact same core that ships in the Android app
            srcDir("../android/app/src/main/java")
            include("**/WatchCore.kt", "**/Main.kt")
        }
    }
}

application {
    mainClass.set("porttest.MainKt")
}
