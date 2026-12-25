
### **FRESH: sets used for nothing but this test**

| Head | Attacks accepted | Worst type | Real people rejected | EER | AUC |
|---|---|---|---|---|---|
| first | 7.1 % (5/70; 95 % CI 3–16) | print_cut 20 % | 3.3 % (7/210; 95 % CI 2–7) | 4.3 % | 0.990 |
| all | 4.3 % (3/70; 95 % CI 1–12) | replay_phone 20 % | 1.9 % (4/210; 95 % CI 1–5) | 4.3 % | 0.992 |
| commercial | 2.9 % (2/70; 95 % CI 1–10) | replay_phone 20 % | 2.4 % (5/210; 95 % CI 1–5) | 2.9 % | 0.995 |

Real people rejected by set: fresh_african 1/1/1 of 2; fresh_asian 1/1/1 of 2; fresh_latino 0/0/0 of 1; fresh_men 0/0/0 of 19; fresh_real2 4/2/3 of 38; fresh_selfie_id 1/0/0 of 129; fresh_women 0/0/0 of 19
Attacks accepted by type (also out of scope): paper_mask 4/5/6 of 20; print 1/1/0 of 15; print_cut 3/1/1 of 15; replay_mixed 0/0/0 of 20; replay_monitor 0/0/0 of 10; replay_phone 1/1/1 of 5; replay_tablet 0/0/0 of 5; silicone_mask 1/3/1 of 10

### Unseen vendor, held-out half

| Head | Attacks accepted | Worst type | Real people rejected | EER | AUC |
|---|---|---|---|---|---|
| first | 1.7 % (1/58; 95 % CI 0–9) | print_cut 7 % | 7.1 % (10/140; 95 % CI 4–13) | 3.9 % | 0.993 |
| all | 6.9 % (4/58; 95 % CI 3–16) | print_cut 20 % | 4.3 % (6/140; 95 % CI 2–9) | 5.1 % | 0.989 |
| commercial | 5.2 % (3/58; 95 % CI 2–14) | print_cut 20 % | 5.7 % (8/140; 95 % CI 3–11) | 5.1 % | 0.987 |

Real people rejected by set: ud_real 1/1/1 of 11; uq_asian 0/0/0 of 6; uq_backcam 0/0/0 of 12; uq_black 0/0/0 of 8; uq_caucasian 0/0/0 of 14; uq_hispanic 1/0/1 of 10; uq_ondevice 1/0/0 of 3; uq_real 3/2/2 of 26; uq_selfie 0/1/1 of 35; uq_waist 0/0/0 of 10; uq_webcam 4/2/3 of 5
Attacks accepted by type (also out of scope): paper_mask 0/0/0 of 20; print 0/0/0 of 6; print_cut 1/3/3 of 15; replay_mixed 0/0/0 of 20; replay_monitor 0/1/0 of 12; replay_phone 0/0/0 of 5; silicone_mask 0/2/2 of 5

### Unseen vendor, design half

| Head | Attacks accepted | Worst type | Real people rejected | EER | AUC |
|---|---|---|---|---|---|
| first | 0.0 % (0/52; 95 % CI 0–7) | print 0 % | 5.1 % (8/157; 95 % CI 3–10) | 3.8 % | 0.993 |
| all | 3.8 % (2/52; 95 % CI 1–13) | replay_mixed 10 % | 3.8 % (6/157; 95 % CI 2–8) | 3.8 % | 0.993 |
| commercial | 3.8 % (2/52; 95 % CI 1–13) | print_cut 7 % | 8.9 % (14/157; 95 % CI 5–14) | 4.2 % | 0.992 |

Real people rejected by set: ud_real 0/0/1 of 9; uq_asian 1/1/1 of 14; uq_backcam 1/1/1 of 8; uq_black 1/0/2 of 12; uq_caucasian 0/0/0 of 6; uq_hispanic 0/0/2 of 11; uq_ondevice 0/1/0 of 7; uq_real 1/1/4 of 34; uq_selfie 0/0/0 of 45; uq_waist 0/0/0 of 6; uq_webcam 4/2/3 of 5
Attacks accepted by type (also out of scope): paper_mask 0/0/0 of 10; print 0/0/0 of 4; print_cut 0/0/1 of 15; replay_mixed 0/1/0 of 10; replay_monitor 0/1/1 of 18; replay_phone 0/0/0 of 5; silicone_mask 0/2/2 of 5

By the rule above: commercial

### Simulated conditions, first 3 frames, everything unseen

| Condition | first: accepted / rejected | all: accepted / rejected | commercial: accepted / rejected |
|---|---|---|---|
| blur | 3.9 % / 5.9 % | 5.6 % / 3.9 % | 6.7 % / 6.7 % |
| bright_sun | 2.2 % / 20.9 % | 3.9 % / 17.4 % | 3.3 % / 24.1 % |
| clean | 3.9 % / 4.5 % | 5.0 % / 3.0 % | 4.4 % / 5.3 % |
| dark | 2.2 % / 19.1 % | 7.8 % / 11.2 % | 2.2 % / 33.1 % |
| poor_camera | 3.9 % / 5.3 % | 6.7 % / 3.4 % | 14.4 % / 3.4 % |
| uneven_light | 5.0 % / 7.9 % | 6.7 % / 6.5 % | 4.4 % / 14.4 % |
| **mean** | **3.5 % / 10.6 %** | **5.9 % / 7.6 %** | **5.9 % / 14.5 %** |
