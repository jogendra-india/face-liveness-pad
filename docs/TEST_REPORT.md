# Test and performance report

December 2026. Reproduce with `python -m bench.evaluate`; the scores it reads are in `bench/scores/`.

## 1. Short version

On recordings from a **vendor the system never trained on** (held-out half, all frames of a clip):

| | Result | 95 % confidence |
|---|---|---|
| Photos and screens accepted as real | **1 of 58 (1.7 %)** | 0–9 % |
| Worst attack type (cut-out prints) | 1 of 15 (6.7 %) | |
| Real people rejected | **10 of 140 (7.1 %)** | 4–13 % |
| ACER | 6.9 % | |

* **Not shown by this:** behaviour on a real phone in front of real people, prints and screens. Nobody has done that test
  yet. The app has a built-in [field test](FIELD_TEST.md) for it. Do it before relying on the app.
* **PC webcams do not work well:** 8 of 10 real people were rejected. Without that set the figure is 10 of 287 (3.5 %).
* **Poor light costs real people, not security:** in simulated darkness or harsh sun about 21 % were rejected.
* The samples are small. "0 of 10" is compatible with a true rate of up to 28 %.

This is a strong proof of concept. It is not a certified product (ISO/IEC 30107-3 testing needs an accredited lab) and
should not be the only lock on anything valuable.

## 2. How it was measured

* 22 public data sets, 1,434 different clips and photos, 5,878 frames. CI downloads them, scores them with the same model
  files, crops, fusion and threshold as the app, and deletes them. Exact duplicates are counted once.
* **Training vendor:** AxonData and secondlife-ai. The head was trained on these, so their numbers are optimistic.
* **Unseen vendor:** the Unidata family (Unidata, UniqueData, ud-biometrics). Never trained on. Split in two by file hash:
  the *design half* was used to choose the model and threshold, the *FINAL half* was not.
* An attack counts as accepted when the mean score is on the real side. A frame without a detected face can never be
  accepted, so it counts as a rejection for real people too.
* ACER uses the worst attack type, as in ISO/IEC 30107-3.

### What went wrong on the way

* **The first evaluation was withdrawn.** The 8-bit model overflowed on processors without VNNI instructions, and CI mixes
  both kinds. The same picture could score 3 points apart. The model now uses 7-bit weights, which cannot overflow. Its
  scores agree with full precision on every data set (mean difference 0.17 or less; before, up to 4.4). Two tests guard this.
* So FINAL was looked at twice: once with the broken model, once with the repaired one. Architecture, training data,
  fusion and threshold were not changed in between.
* The "come closer" rule was added after seeing FINAL. Its effect has its own table and is not in the headline.

## 3. Results

Threshold 0.0. Clips: 1434, frames: 5878.

#### Whole clip (up to 12 frames)

| Data | Attacks accepted | Worst attack type | Real people rejected (BPCER) | ACER | EER | AUC |
|---|---|---|---|---|---|---|
| **FINAL: unseen vendor, held-out half** | 1.7 % (1/58; 95 % CI 0–9) | 6.7 % | 7.1 % (10/140; 95 % CI 4–13) | 6.9 % | 5.1 % | 0.993 |
| Unseen vendor, design half | 0.0 % (0/52; 95 % CI 0–7) | 0.0 % | 5.1 % (8/157; 95 % CI 3–10) | 2.5 % | 3.8 % | 0.993 |
| Training vendor (optimistic) | 2.4 % (9/372; 95 % CI 1–5) | 4.5 % | 0.0 % (0/134; 95 % CI 0–3) | 2.2 % | 1.3 % | 0.999 |

#### First verdict (3 frames)

| Data | Attacks accepted | Worst attack type | Real people rejected (BPCER) | ACER | EER | AUC |
|---|---|---|---|---|---|---|
| **FINAL: unseen vendor, held-out half** | 3.0 % (7/232; 95 % CI 1–6) | 8.3 % | 12.4 % (43/347; 95 % CI 9–16) | 10.4 % | 6.9 % | 0.982 |
| Unseen vendor, design half | 1.0 % (2/208; 95 % CI 0–3) | 5.0 % | 12.0 % (51/424; 95 % CI 9–15) | 8.5 % | 5.6 % | 0.984 |
| Training vendor (optimistic) | 2.2 % (13/594; 95 % CI 1–4) | 4.5 % | 1.5 % (3/200; 95 % CI 1–4) | 3.0 % | 1.5 % | 0.998 |

#### By attack type, unseen vendor (both halves)

| Attack | Accepted (APCER) |
|---|---|
| paper_mask (outside the brief) | 0.0 % (0/30; 95 % CI 0–11) |
| print | 0.0 % (0/10; 95 % CI 0–28) |
| print_cut | 3.3 % (1/30; 95 % CI 1–17) |
| replay_mixed | 0.0 % (0/30; 95 % CI 0–11) |
| replay_monitor | 0.0 % (0/30; 95 % CI 0–11) |
| replay_phone | 0.0 % (0/10; 95 % CI 0–28) |
| silicone_mask (outside the brief) | 0.0 % (0/10; 95 % CI 0–28) |

#### Real people by group, unseen vendor (both halves)

| Set | Rejected (BPCER) |
|---|---|
| ud_real | 5.0 % (1/20; 95 % CI 1–24) |
| uq_asian | 5.0 % (1/20; 95 % CI 1–24) |
| uq_backcam | 5.0 % (1/20; 95 % CI 1–24) |
| uq_black | 5.0 % (1/20; 95 % CI 1–24) |
| uq_caucasian | 0.0 % (0/20; 95 % CI 0–16) |
| uq_hispanic | 4.8 % (1/21; 95 % CI 1–23) |
| uq_ondevice | 10.0 % (1/10; 95 % CI 2–40) |
| uq_real | 6.7 % (4/60; 95 % CI 3–16) |
| uq_selfie | 0.0 % (0/80; 95 % CI 0–5) |
| uq_waist | 0.0 % (0/16; 95 % CI 0–19) |
| uq_webcam | 80.0 % (8/10; 95 % CI 49–94) |
| all still photos | 1.4 % (2/139; 95 % CI 0–5) |
| all videos | 10.1 % (16/158; 95 % CI 6–16) |

#### Simulated conditions, first 3 frames, unseen vendor (both halves)

| Condition | Attacks accepted | Real people rejected |
|---|---|---|
| blur | 3.6 % (4/110; 95 % CI 1–9) | 7.7 % (23/297; 95 % CI 5–11) |
| bright_sun | 0.9 % (1/110; 95 % CI 0–5) | 20.9 % (62/297; 95 % CI 17–26) |
| clean | 0.9 % (1/110; 95 % CI 0–5) | 6.1 % (18/297; 95 % CI 4–9) |
| dark | 0.9 % (1/110; 95 % CI 0–5) | 20.9 % (62/297; 95 % CI 17–26) |
| poor_camera | 3.6 % (4/110; 95 % CI 1–9) | 7.4 % (22/297; 95 % CI 5–11) |
| uneven_light | 0.9 % (1/110; 95 % CI 0–5) | 9.1 % (27/297; 95 % CI 6–13) |

#### With the app's 'come closer' rule (added after FINAL was seen, so not an independent result)

| Data | Asked to come closer: real / attack | Attacks accepted, of the rest | Real people rejected, of the rest |
|---|---|---|---|
| **FINAL: unseen vendor, held-out half** | 18 / 16 | 2.4 % (1/42; 95 % CI 0–12) | 4.9 % (6/122; 95 % CI 2–10) |
| Unseen vendor, design half | 9 / 17 | 0.0 % (0/35; 95 % CI 0–10) | 4.1 % (6/148; 95 % CI 2–9) |
| Training vendor (optimistic) | 15 / 86 | 3.1 % (9/286; 95 % CI 2–6) | 0.0 % (0/119; 95 % CI 0–3) |

Gate on the unseen vendor: APCER 0.9 % (limit 5 %), BPCER 6.1 % (limit 10 %): PASS

*mask types are outside the brief and are listed for information. "uq_webcam" is the PC webcam set. Light and blur were
simulated on the recordings, not filmed.*

## 4. Speed

| Where | Time per frame | Note |
|---|---|---|
| Desktop PC (Intel, 4 threads), Python | 18.8 ms median, 21.3 ms p90 | whole pipeline, 960 x 1280 frame |
| Android emulator (x86_64, virtual CPU, debug build) | 110 ms median, 125 ms p90 | not a phone |
| Real phone | **not measured** | the app shows it live: Latency and FPS |

The first verdict needs 3 frames, so about 60 ms of computing on the desktop and 330 ms on the emulator.
Size: APK about 97 MB, of which the CLIP model is 81 MB.

## 5. Software tests (every push)

| Suite | Covers |
|---|---|
| Python, 12 tests | model scores against stored answers, same input gives the same score on any CPU, no 8-bit weights, crops at the border, decision rules, metrics, simulated conditions |
| Kotlin, 14 tests | Kotlin and Python give the same scores, decision rules, field-test counting |
| Android emulator, 6 tests | models load without filling the Java heap, drawn faces are never accepted, sensor rotation, camera start and switch, every screen in English and Hindi on a normal phone and on a small phone with large font |
| Accuracy gate | the release stops if the unseen vendor exceeds 5 % attacks accepted or 10 % real people rejected |

Drawn cartoon faces are used in the software tests. They check the plumbing, not the accuracy.

## 6. Known ways to fail

| Situation | What to expect |
|---|---|
| Photo cut out along the face | the hardest attack in this test; the one miss was of this type |
| Good screen or print with its edges out of view | NIST found this hard for every algorithm; barely covered by our data |
| PC webcam, strong sun, dark room | real people get rejected |
| 3D and silicone masks, make-up, deepfakes fed into the camera software | not designed for; the few mask samples say little |
| New kinds of screen (e-ink, projector) | never tested |
| Rooted phone with a fake camera | software cannot see this; use Play Integrity or controlled hardware |
| Differences between groups of people | 0 or 1 rejected of about 20 per group: no sign of a gap, but too few to rule one out |

## 7. Not tested

Physical phones, live people, physical prints or screens, TV sets as a separate class, heat and battery over time,
Android below 14, and an ISO/IEC 30107-3 laboratory test.
