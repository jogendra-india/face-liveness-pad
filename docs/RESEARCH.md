# Research and technology selection

Written before the application code, December 2026. Measured results are in [TEST_REPORT.md](TEST_REPORT.md).

## 1. The problem in standard terms

Deciding "real person or photo/screen" is *presentation attack detection* (PAD), defined by ISO/IEC 30107-3:

| Metric | Meaning |
|---|---|
| **APCER** | share of attacks accepted as real, reported per attack type; the worst type counts |
| **BPCER** | share of real people rejected |
| **ACER** | mean of the two |

## 2. Which sensor?

CASIA-SURF is the largest study that recorded the same attacks (print and cut) with all three sensors
([Zhang et al., Table](https://arxiv.org/pdf/1908.10654)):

| Input | ACER |
|---|---|
| RGB only | 21.0 % |
| Depth only | 3.6 % |
| IR only | 3.3 % |
| RGB + IR | 1.0 % |

IR and depth are clearly better. They are not what people own, though: very few phones let an ordinary app read a
front IR or depth camera (depth output is an optional Camera2 capability). RGB-only can work: NIST measured several
passive, software-only algorithms at or below 1 % APCER at 1 % BPCER for print/replay
([NIST IR 8491](https://nvlpubs.nist.gov/nistpubs/ir/2023/NIST.IR.8491.pdf)), and Google reached Android's strongest
biometric class on the Pixel 8 [without dedicated face hardware](https://www.androidauthority.com/google-pixel-8-face-unlock-3370970).

**Decision:** RGB for this POC. **For a fixed high-security point (gate, door, kiosk), use an RGB + NIR module.**

## 3. What NIST found that shaped the design

* Errors rise for *every* algorithm when the edges of the photo or screen are out of view. This is the hardest case.
* Adding up the scores of several algorithms beat the best single one in all impersonation categories.
* Many algorithms do better on video than on a still from the same recording.
* No algorithm detected every attack type.

## 4. Models considered

| Option | Evidence | Verdict |
|---|---|---|
| DINOv2 ViT-B with registers | best mean cross-dataset AUC (96.25) of 15 backbones ([2604.19196](https://arxiv.org/html/2604.19196v1)) | ~87 M parameters, too slow for ordinary phones |
| DINOv3 + LoRA (DINOFAS) | 9.09 % mean HTER on leave-one-dataset-out ([2611.02756](https://arxiv.org/pdf/2611.02756)) | same; no usable weights found |
| MiniFASNet V2 / V1SE (Minivision) | 0.43 M parameters, Apache-2.0, vendor-trained weights | **candidate** |
| MiniFASNetV2-SE (facenox) | 98.2 % on CelebA-Spoof (its own training domain) | **candidate** |
| Community DINOv2-S / ViT-B / MobileViTv2 | one card reports 99.3 % accuracy and, on another set, 18 % APCER | benchmarked for reference |
| Commercial SDKs | iBeta Level 2/3 letters | closed, paid, cannot ship in a public repo |
| Challenge-response (blink, turn head) | defeated by replayed video | excluded by requirement |

Published accuracy does not transfer: Idiap's 2026 benchmark found a best mean cross-dataset ACER of 31.6 % for
linear probes on frozen encoders ([Lorenz et al.](https://publications.idiap.ch/attachments/papers/2026/Lorenz_IJCB_2026.pdf)).
So every candidate here is re-measured on data its authors did not publish results for.

## 5. Platform

| | Android | Linux |
|---|---|---|
| Installed base with a good front camera | very large | small |
| Cost of a unit | an existing phone | PC or SBC plus camera |
| IR/depth | rarely open to apps | easy to add over USB |

**Decision:** Android is the product. The same ONNX models run in a Python/Linux program, which is the reference
implementation, the test bench, and the starting point for an RGB + NIR gate unit.

**Runtime:** ONNX Runtime on both sides, so there is one set of model files and results can be compared number by number.

## 6. Data and licences

Datasets are downloaded by CI, scored and deleted. None is redistributed. Several are non-commercial (CC BY-NC-ND):
fine for measuring, not for training something you sell. SynthASpoof was rejected because its licence forbids product
development. OULU-NPU, CASIA-FASD, Replay-Attack and MSU-MFSD need a signed institutional agreement; unofficial
re-uploads were not used.

## 7. What the measurements decided

Equal error rate on data the candidate was not trained on:

| Candidate | EER | Decision |
|---|---|---|
| Community DINOv2-S, ViT-B, MobileViTv2 checkpoints | 27–54 % | rejected |
| Phone/TV/laptop detector (NanoDet) as evidence | 24–26 % | rejected, added nothing to the fusion |
| Moire, sharpness and saturation features | 38–60 % | rejected |
| facenox MiniFASNetV2-SE | 21–24 % | rejected; also trained on non-commercial data |
| MiniFASNet V2 / V1SE | 11–25 % | kept as second opinion |
| Frozen CLIP ViT-B/32 with a linear head | 5–10 % | kept |
| **CLIP + 0.25 x MiniFASNet** | **about 4–6 %** | **shipped** |

CLIP was compared at four depths, three crop sizes and two sets of weights. The tenth block with a 1.3x crop was among the best
and is smaller and faster than the full network.
