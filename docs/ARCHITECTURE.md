# Architecture

```
camera frame (1280 x 960, RGBA)
   |  rotate to upright BGR                                   Analyzer.kt
   v
YuNet 320 x 320 ------------------ largest face               FaceDetector
   |
   +-- face x 1.3 --> 224 x 224 --> CLIP ViT-B/32, blocks 1-10 of 12, int8 --> linear head --> logit c
   +-- face x 2.7 --> 80 x 80  --> MiniFASNet V2   --> logit a
   +-- face x 4.0 --> 80 x 80  --> MiniFASNet V1SE --> logit b
   |
   v
spoof logit = c + 0.25 * (a + b) / 2                          SpoofScorer
   |
   v
mean over the last 3-8 frames of the same face, threshold 0   Decider
   |
   v
REAL FACE  /  NON-REAL FACE
```

## Why these parts

* **CLIP features, frozen.** Trained on 400 M varied pictures, so they transfer to cameras and screens nobody trained on.
  Only a linear layer (1,537 numbers) is trained here, which leaves little room to memorise one dataset.
* **Layer 10, not 12.** Print and screen artefacts are mid-level texture. In our study the tenth block transferred better
  than the last one, and dropping two blocks makes the model smaller and faster.
* **MiniFASNet as a second opinion.** It catches some replays CLIP misses and looks at the surroundings (hands, bezels).
* **Left out because they did not help on the unseen vendor:** a phone/TV/laptop detector, FFT moire features, the
  facenox model, community DINOv2/ViT/MobileViT checkpoints.

## Decision rules

The system fails closed.

* REAL needs at least 3 scored frames of the same face with a mean logit below the threshold.
* If the face jumps (IoU < 0.3), disappears for 400 ms or gets too small, the evidence is thrown away. Sliding a photo in
  after a real face therefore starts from zero.
* A face narrower than 30 % of the shorter side of the frame gets "Come closer" instead of a verdict.
* After NON-REAL the logit has to be 0.5 better before the answer flips to REAL.
* A score that is not a number counts as an attack.
* "Look at the camera", "Come closer" and "Checking" are guidance while there is nothing to classify, not extra classes.

## Same maths on both platforms

`pad/` (Python) is what the benchmark measures. `android/core` (Kotlin, no Android dependency) repeats it. `ParityTest`
runs both on the same pictures in every build. All settings live in `models/config.json`, which both read.

## 8-bit model, 7-bit weights

x86 processors without VNNI add two 8 x 8 bit products in 16 bits, which overflows with full 8-bit weights and moved the score
by about 3. The exporter therefore limits weights to 7 bits (`reduce_range`), and a test checks the model file for it.

## Privacy

The APK has no INTERNET permission; the build fails if a library adds it. No picture is stored. The field test saves
scores and verdicts only.
