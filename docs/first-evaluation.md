# First evaluation

Raw output of `python -m bench.evaluate` the first time the FINAL half was looked at (scores of commit
74fb75dcb04ebbf6d6ccdd72ccc64124d539c022). Kept unchanged.

Threshold 0.0. Clips: 1434, frames: 5878.

### Whole clip (up to 12 frames)

| Data | Attacks accepted | Worst attack type | Real people rejected (BPCER) | ACER | EER | AUC |
|---|---|---|---|---|---|---|
| **FINAL: unseen vendor, untouched half** | 1.7 % (1/58; 95 % CI 0–9) | 6.7 % | 11.4 % (16/140; 95 % CI 7–18) | 9.0 % | 5.1 % | 0.989 |
| Unseen vendor, design half | 0.0 % (0/52; 95 % CI 0–7) | 0.0 % | 8.9 % (14/157; 95 % CI 5–14) | 4.5 % | 4.2 % | 0.990 |
| Training vendor (optimistic) | 2.7 % (10/372; 95 % CI 1–5) | 5.0 % | 11.2 % (15/134; 95 % CI 7–18) | 8.1 % | 3.7 % | 0.983 |

### First verdict (3 frames)

| Data | Attacks accepted | Worst attack type | Real people rejected (BPCER) | ACER | EER | AUC |
|---|---|---|---|---|---|---|
| **FINAL: unseen vendor, untouched half** | 1.7 % (4/232; 95 % CI 1–4) | 6.7 % | 16.4 % (57/347; 95 % CI 13–21) | 11.5 % | 7.4 % | 0.976 |
| Unseen vendor, design half | 2.4 % (5/208; 95 % CI 1–6) | 10.0 % | 14.9 % (63/424; 95 % CI 12–19) | 12.4 % | 7.7 % | 0.979 |
| Training vendor (optimistic) | 2.5 % (15/594; 95 % CI 2–4) | 5.0 % | 16.5 % (33/200; 95 % CI 12–22) | 10.7 % | 5.0 % | 0.983 |

### By attack type, unseen vendor (both halves)

| Attack | Accepted (APCER) |
|---|---|
| paper_mask (outside the brief) | 0.0 % (0/30; 95 % CI 0–11) |
| print | 0.0 % (0/10; 95 % CI 0–28) |
| print_cut | 3.3 % (1/30; 95 % CI 1–17) |
| replay_mixed | 0.0 % (0/30; 95 % CI 0–11) |
| replay_monitor | 0.0 % (0/30; 95 % CI 0–11) |
| replay_phone | 0.0 % (0/10; 95 % CI 0–28) |
| silicone_mask (outside the brief) | 0.0 % (0/10; 95 % CI 0–28) |

### Real people by group, unseen vendor (both halves)

| Set | Rejected (BPCER) |
|---|---|
| ud_real | 10.0 % (2/20; 95 % CI 3–30) |
| uq_asian | 5.0 % (1/20; 95 % CI 1–24) |
| uq_backcam | 5.0 % (1/20; 95 % CI 1–24) |
| uq_black | 0.0 % (0/20; 95 % CI 0–16) |
| uq_caucasian | 0.0 % (0/20; 95 % CI 0–16) |
| uq_hispanic | 4.8 % (1/21; 95 % CI 1–23) |
| uq_ondevice | 20.0 % (2/10; 95 % CI 6–51) |
| uq_real | 8.3 % (5/60; 95 % CI 4–18) |
| uq_selfie | 11.2 % (9/80; 95 % CI 6–20) |
| uq_waist | 0.0 % (0/16; 95 % CI 0–19) |
| uq_webcam | 90.0 % (9/10; 95 % CI 60–98) |
| all still photos | 5.0 % (7/139; 95 % CI 2–10) |
| all videos | 14.6 % (23/158; 95 % CI 10–21) |

### Simulated conditions, first 3 frames, unseen vendor (both halves)

| Condition | Attacks accepted | Real people rejected |
|---|---|---|
| blur | 3.6 % (4/110; 95 % CI 1–9) | 13.1 % (39/297; 95 % CI 10–17) |
| bright_sun | 0.9 % (1/110; 95 % CI 0–5) | 24.9 % (74/297; 95 % CI 20–30) |
| clean | 0.0 % (0/110; 95 % CI 0–3) | 9.8 % (29/297; 95 % CI 7–14) |
| dark | 2.7 % (3/110; 95 % CI 1–8) | 32.0 % (95/297; 95 % CI 27–37) |
| poor_camera | 3.6 % (4/110; 95 % CI 1–9) | 10.8 % (32/297; 95 % CI 8–15) |
| uneven_light | 0.0 % (0/110; 95 % CI 0–3) | 11.1 % (33/297; 95 % CI 8–15) |

Gate on the unseen vendor: APCER 0.9 % (limit 10 %), BPCER 10.1 % (limit 15 %): PASS
