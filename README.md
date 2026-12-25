# Face Liveness PAD

Tells a **REAL FACE** from a **NON-REAL FACE** (printed photo, photo or video on a phone, laptop, monitor) with an ordinary
camera. Passive: no blinking or head turning. Everything runs on the device; the Android app has no internet permission.

| Recordings the model never saw | Newest test | First test |
|---|---|---|
| Photos and screens accepted as real | 5 of 70 (7.1 %, 95 % CI 3–16 %) | 1 of 58 (1.7 %, 95 % CI 0–9 %) |
| Real people rejected | 7 of 210 (3.3 %, 95 % CI 2–7 %) | 10 of 140 (7.1 %, 95 % CI 4–13 %) |

**Read before use.** Some photos and screens do get through, most often photos cut out along the face. It has not yet been tested on physical phones with live people, prints and screens. PC webcams, darkness and
harsh sun cause many false rejections. 3D masks are out of scope. Details: [test report](docs/TEST_REPORT.md).

## Install on Android (8 or later)

1. Open [Releases](../../releases/latest) on the phone and download the `.apk`.
2. Open it and allow installation from this source. Allow the camera.

GitHub Actions builds, tests and publishes the APK on every push to `main`. It is signed with the **public** debug key in this
repo, so anybody can build a file that installs over it. Sign with your own key before distributing it.

## Run on Linux, Windows or macOS

```bash
git clone https://github.com/jogendra-india/face-liveness-pad && cd face-liveness-pad
python3 -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pad.live                                  # webcam; q quits
python -m pad.live --source clip.mp4 --headless     # a video file
```

## Build the APK yourself

Needs JDK 17 and the Android SDK with platform 36.

```bash
cd android
./gradlew :core:test                                # unit tests
./gradlew :app:connectedDebugAndroidTest            # needs a phone or emulator
./gradlew :app:assembleRelease                      # app/build/outputs/apk/release/app-release.apk
```

## Test and benchmark

```bash
pip install pytest onnx && python -m pytest -q
python -m bench.evaluate                            # tables of the test report from bench/scores
```

| Workflow | Does |
|---|---|
| `build.yml` | tests, accuracy gate, emulator tests, APK, release |
| `benchmark.yml` | downloads the public data sets, scores them, keeps only numbers |
| `embed.yml`, `train.yml` | make features and retrain the head |

## Documentation

[Research and technology selection](docs/RESEARCH.md) · [Architecture](docs/ARCHITECTURE.md) ·
[Test report](docs/TEST_REPORT.md) · [Field test with real people](docs/FIELD_TEST.md)

## Licence

Code: Apache-2.0. Models: see [NOTICE](NOTICE). Part of the head's training data is **non-commercial** (CC BY-NC), so retrain it
on data you have the rights to before commercial use. A head trained only on openly licensed data is on the branch
`model-commercial`; it is weaker in the dark and with poor cameras ([comparison](docs/TEST_REPORT.md)). No data set is included here.
