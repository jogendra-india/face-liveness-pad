# Test and performance report

December 2026. Reproduce with `python -m bench.evaluate`; the scores it reads are in `bench/scores/`.

## 1. Short version

Two tests on recordings the shipped model never saw, all frames of a clip:

| | Newest test (nine sets added after release) | First test (held-out half) |
|---|---|---|
| Photos and screens accepted as real | **5 of 70 (7.1 %)**, 95 % CI 3–16 % | 1 of 58 (1.7 %), 95 % CI 0–9 % |
| Worst attack type | cut-out prints 3 of 15 (20 %), phone replays 1 of 5 | cut-out prints 1 of 15 (6.7 %) |
| Real people rejected | **7 of 210 (3.3 %)**, 95 % CI 2–7 % | 10 of 140 (7.1 %), 95 % CI 4–13 % |

**The newest test is worse on attacks than the figure published with v1.0.6 (1.7 %).** Both samples are small and their
ranges overlap. Expect a few percent of photos and screens to get through, and more of the cut-out prints. All unseen
recordings together: 6 of 180 attacks accepted (3.3 %), 25 of 507 real people rejected (4.9 %).

* **Not shown by this:** behaviour on a real phone in front of real people, prints and screens. Nobody has done that test
  yet. The app has a built-in [field test](FIELD_TEST.md) for it. Do it before relying on the app.
* **PC webcams do not work well:** 8 of 10 real people were rejected. All other unseen real people: 17 of 497 rejected (3.4 %).
* **Poor light costs real people, not security:** in simulated darkness or harsh sun about 20 % were rejected.
* The samples are small. "0 of 10" is compatible with a true rate of up to 28 %.

This is a strong proof of concept. It is not a certified product (ISO/IEC 30107-3 testing needs an accredited lab) and
should not be the only lock on anything valuable.

## 2. How it was measured

* 37 public data sets, 2,082 different clips and photos, 9,100 frames. CI downloads them, scores them with the same model
  files, crops, fusion and threshold as the app, and deletes them. Exact duplicates are counted once.
* **Training vendor:** AxonData and secondlife-ai. The head was trained on these, so their numbers are optimistic.
* **Unseen vendor:** the Unidata family (Unidata, UniqueData, ud-biometrics). Never trained on. Split in two by file hash:
  the *design half* was used to choose the model and threshold, the *FINAL half* was not.
* **FRESH:** nine more sets from the unseen vendor, added after v1.0.6 was released and used for nothing but testing. The
  shipped model is older than this test. They come from the same company as the other unseen sets, so this is new material, not
  a third source. They have now been looked at, so the next model needs new ones.
* "Training vendor" now includes six sets that were added later and that the shipped model was not trained on. That is why
  28 real people are rejected there; 21 of them are in one set of 72 portrait photos (axon_portraits).
* The same picture can score slightly differently in two CI runs (0.1 on average, up to 1.0). Counts near the threshold can move by one.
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

Threshold 0.0. Clips: 2082, frames: 9100.

#### Whole clip (up to 12 frames)

| Data | Attacks accepted | Worst attack type | Real people rejected (BPCER) | ACER | EER | AUC |
|---|---|---|---|---|---|---|
| **FRESH: sets used for nothing but this test** | 7.1 % (5/70; 95 % CI 3–16) | 20.0 % | 3.3 % (7/210; 95 % CI 2–7) | 11.7 % | 4.3 % | 0.990 |
| Unseen vendor, held-out half | 1.7 % (1/58; 95 % CI 0–9) | 6.7 % | 7.1 % (10/140; 95 % CI 4–13) | 6.9 % | 3.9 % | 0.993 |
| Unseen vendor, design half | 0.0 % (0/52; 95 % CI 0–7) | 0.0 % | 5.1 % (8/157; 95 % CI 3–10) | 2.5 % | 3.8 % | 0.993 |
| Training vendor (optimistic) | 2.0 % (8/402; 95 % CI 1–4) | 4.0 % | 7.6 % (28/368; 95 % CI 5–11) | 5.8 % | 3.4 % | 0.991 |

#### First verdict (3 frames)

| Data | Attacks accepted | Worst attack type | Real people rejected (BPCER) | ACER | EER | AUC |
|---|---|---|---|---|---|---|
| **FRESH: sets used for nothing but this test** | 7.9 % (22/280; 95 % CI 5–12) | 20.0 % | 8.2 % (23/282; 95 % CI 5–12) | 14.1 % | 7.6 % | 0.974 |
| Unseen vendor, held-out half | 3.0 % (7/232; 95 % CI 1–6) | 8.3 % | 12.7 % (44/347; 95 % CI 10–17) | 10.5 % | 6.9 % | 0.982 |
| Unseen vendor, design half | 1.0 % (2/208; 95 % CI 0–3) | 5.0 % | 11.8 % (50/424; 95 % CI 9–15) | 8.4 % | 5.6 % | 0.984 |
| Training vendor (optimistic) | 1.8 % (13/714; 95 % CI 1–3) | 4.0 % | 7.7 % (35/452; 95 % CI 6–11) | 5.9 % | 3.3 % | 0.992 |

#### By attack type, unseen vendor (both halves)

| Attack | Accepted (APCER) |
|---|---|
| paper_mask (outside the brief) | 8.0 % (4/50; 95 % CI 3–19) |
| print | 4.0 % (1/25; 95 % CI 1–20) |
| print_cut | 8.9 % (4/45; 95 % CI 4–21) |
| replay_mixed | 0.0 % (0/50; 95 % CI 0–7) |
| replay_monitor | 0.0 % (0/40; 95 % CI 0–9) |
| replay_phone | 6.7 % (1/15; 95 % CI 1–30) |
| replay_tablet | 0.0 % (0/5; 95 % CI 0–43) |
| silicone_mask (outside the brief) | 5.0 % (1/20; 95 % CI 1–24) |

#### Real people by group, unseen vendor (both halves)

| Set | Rejected (BPCER) |
|---|---|
| fresh_african | 50.0 % (1/2; 95 % CI 9–91) |
| fresh_asian | 50.0 % (1/2; 95 % CI 9–91) |
| fresh_latino | 0.0 % (0/1; 95 % CI 0–79) |
| fresh_men | 0.0 % (0/19; 95 % CI 0–17) |
| fresh_real2 | 10.5 % (4/38; 95 % CI 4–24) |
| fresh_selfie_id | 0.8 % (1/129; 95 % CI 0–4) |
| fresh_women | 0.0 % (0/19; 95 % CI 0–17) |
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
| all still photos | 1.2 % (4/325; 95 % CI 0–3) |
| all videos | 11.5 % (21/182; 95 % CI 8–17) |

#### Simulated conditions, first 3 frames, unseen vendor (both halves)

| Condition | Attacks accepted | Real people rejected |
|---|---|---|
| blur | 3.9 % (7/180; 95 % CI 2–8) | 5.9 % (30/507; 95 % CI 4–8) |
| bright_sun | 2.2 % (4/180; 95 % CI 1–6) | 20.9 % (106/507; 95 % CI 18–25) |
| clean | 3.9 % (7/180; 95 % CI 2–8) | 4.5 % (23/507; 95 % CI 3–7) |
| dark | 2.2 % (4/180; 95 % CI 1–6) | 19.1 % (97/507; 95 % CI 16–23) |
| poor_camera | 3.9 % (7/180; 95 % CI 2–8) | 5.3 % (27/507; 95 % CI 4–8) |
| uneven_light | 5.0 % (9/180; 95 % CI 3–9) | 7.9 % (40/507; 95 % CI 6–11) |

#### With the app's 'come closer' rule (added after FINAL was seen, so not an independent result)

| Data | Asked to come closer: real / attack | Attacks accepted, of the rest | Real people rejected, of the rest |
|---|---|---|---|
| **FRESH: sets used for nothing but this test** | 1 / 13 | 8.8 % (5/57; 95 % CI 4–19) | 3.3 % (7/209; 95 % CI 2–7) |
| Unseen vendor, held-out half | 18 / 16 | 2.4 % (1/42; 95 % CI 0–12) | 4.9 % (6/122; 95 % CI 2–10) |
| Unseen vendor, design half | 9 / 17 | 0.0 % (0/35; 95 % CI 0–10) | 4.1 % (6/148; 95 % CI 2–9) |
| Training vendor (optimistic) | 75 / 86 | 2.5 % (8/316; 95 % CI 1–5) | 5.5 % (16/293; 95 % CI 3–9) |

Gate on the unseen vendor: APCER 3.3 % (limit 5 %), BPCER 4.9 % (limit 10 %): PASS

*mask types are outside the brief and are listed for information. "uq_webcam" is the PC webcam set. Light and blur were
simulated on the recordings, not filmed.*

### Retraining with more data (December 2026): tried, not shipped

Six more openly available sets raised the training material from 953 to 1,287 clips. Two new heads were trained, one on
everything and one only on data that allows commercial use (1,137 clips). All three were scored on the same pictures.

| Head | Newest test: accepted / rejected | Held-out half: accepted / rejected | Six simulated conditions, mean: accepted / rejected |
|---|---|---|---|
| Shipped | 7.1 % (5/70) / 3.3 % (7/210) | 1.7 % (1/58) / 7.1 % (10/140) | 3.5 % / 10.6 % |
| Retrained on everything | 4.3 % (3/70) / 1.9 % (4/210) | 6.9 % (4/58) / 4.3 % (6/140) | 5.9 % / 7.6 % |
| Retrained on openly licensed data only | 2.9 % (2/70) / 2.4 % (5/210) | 5.2 % (3/58) / 5.7 % (8/140) | 5.9 % / 14.5 % |

The rule for choosing was written down before the newest test was looked at, and by that rule the "openly licensed" head won.
**We did not follow it.** The rule looked at clean pictures only. In simulated darkness that head rejects 33 % of real people
(shipped: 19 %), and with a poor camera it accepts 14 % of attacks (shipped: 4 %). Because this decision was made after seeing
the results, treat it as a judgement, not as proof that the shipped head is the best of the three. The head trained on everything
rejects fewer real people but accepts more attacks in the simulated conditions. PC webcams stayed poor with all three heads.

Full tables: [bench/head-comparison/result.md](../bench/head-comparison/result.md). The heads are on the branches model-all and
model-commercial.

## 4. Speed

| Where | Time per frame | Note |
|---|---|---|
| Desktop PC (Intel, 4 threads), Python | 18.8 ms median, 21.3 ms p90 | whole pipeline, 960 x 1280 frame |
| Android emulator (x86_64, virtual CPU, debug build) | 110 ms median, 125 ms p90 | not a phone |
| Real phone | **not measured** | the app shows it live: Latency and FPS |

The first verdict needs 3 frames, so about 60 ms of computing on the desktop and 330 ms on the emulator.
Size: APK 119 MB, of which the CLIP model is 81 MB.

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
| Photo cut out along the face | the hardest attack: 4 of 45 accepted |
| Good screen or print with its edges out of view | NIST found this hard for every algorithm; barely covered by our data |
| Paper masks (outside the brief) | 4 of 50 accepted, all 4 in the newest test |
| PC webcam, strong sun, dark room | real people get rejected |
| 3D and silicone masks, make-up, deepfakes fed into the camera software | not designed for; the few mask samples say little |
| New kinds of screen (e-ink, projector) | never tested |
| Rooted phone with a fake camera | software cannot see this; use Play Integrity or controlled hardware |
| Differences between groups of people | at most 2 rejected of about 22 per group: too few people to show or rule out a gap |

## 7. Not tested

Physical phones, live people, physical prints or screens, TV sets as a separate class, heat and battery over time,
Android below 14, and an ISO/IEC 30107-3 laboratory test.
