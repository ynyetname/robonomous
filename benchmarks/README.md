# Benchmark record

All numbers come from TrackEval (`robonomous eval`), on the MOT17 train split, pedestrians
only. Hardware: RTX 3050 Laptop GPU (6 GB). Runs were made 2026-12-20 to 2026-12-23.

| Folder | What it is | MOT17-04 HOTA / MOTA / IDF1 |
|---|---|---|
| `legacy_v1/` | Original predictions committed in `8ea241c` (YOLOv8m@640 + old thresholds) | 47.4 / 38.7 / 55.7 |
| `v2_zeroshot/` | YOLO26x@1280 COCO weights, tuned BoT-SORT | 52.7 / 47.1 / 61.2 |
| `v2.1_zeroshot_smooth/` | Default config (`configs/default.yaml`, public weights only): v2 + Gaussian track smoothing, retuned post-processing | 53.3 / 47.6 / 61.6 |
| `v2_finetuned/` | `configs/finetuned.yaml`: YOLO26m fine-tuned on MOT17-02/05/10/11/13 | 47.4 / 48.6 / 57.7 |
| `v3_crowdhuman/` | **Best result** (`configs/crowdhuman.yaml`): YOLO26m fine-tuned on CrowdHuman + MOT17-02/05/10/11/13 | **57.3 / 63.9 / 71.8** |

Re-score any folder: `robonomous eval --pred-dir benchmarks/<folder> --seq MOT17-04-FRCNN`.
Each `config.yaml` is the exact resolved config of the run.

## Protocol

1. Detector sweep and tracker tuning on six sequences: MOT17-02/05/09/10/11/13 ("tuning set").
2. Detector fine-tuning on 02/05/10/11/13, validation on 09. The choice between zero-shot and
   fine-tuned was made on 09, the only sequence neither detector was trained on. The CrowdHuman
   detector (section 6) followed the same rule: each detector tuned on 09 with the same 80 trials
   (seed 0), the winner fixed, then one MOT17-04 run.
3. MOT17-04 was run only after every setting was fixed. No number below changed a setting.

## 1. Detector sweep (tuning set, BoT-SORT defaults, no post-processing)

| Detector | imgsz | HOTA | DetA | AssA | MOTA | IDF1 | Recall | Precision |
|---|---|---|---|---|---|---|---|---|
| YOLOv8m (original) | 640 | 40.1 | 34.7 | 46.6 | 37.8 | 47.3 | 43.4 | 89.1 |
| YOLOv8x | 1280 | 44.4 | 41.1 | 48.3 | 44.8 | 54.6 | 53.4 | 86.7 |
| YOLO11x | 1280 | 44.2 | 43.4 | 45.5 | 46.7 | 54.3 | 56.2 | 86.1 |
| **YOLO26x** | 1280 | **46.0** | 44.8 | 47.7 | 47.5 | 57.1 | 59.3 | 83.9 |

## 2. Tracker and post-processing tuning (tuning set, YOLO26x@1280)

60-trial random search (`outputs/tune/zs_yolo26x_1280.jsonl`, not committed). A 40-trial
search with YOLOv8x found the same best settings (45.6 HOTA).

| Variant | HOTA | MOTA | IDF1 |
|---|---|---|---|
| BoT-SORT defaults | 46.0 | 47.5 | 57.1 |
| Tuned (new 0.5, appearance 0.3, interpolation ≤ 60 frames) | **47.3** | 46.9 | 57.8 |
| Tuned, ReID off (`tracker.with_reid=false`) | 47.0 | 46.9 | 57.2 |
| Tuned, interpolation off | 46.1 | 46.8 | 57.1 |

## 3. Fine-tuned detector (validation sequence MOT17-09)

YOLO26m from COCO weights, 1280 px, batch 2, 10 epochs (~2 h). MOT17-09 detection metrics
across epochs: mAP50 0.85–0.88, mAP50-95 0.55–0.59, recall 0.74–0.78.

| Detector | Tracker settings | HOTA | MOTA | IDF1 |
|---|---|---|---|---|
| YOLO26x zero-shot | tuned on tuning set | 51.2 | 60.2 | 61.6 |
| YOLO26x zero-shot | tuned on 09 (80 trials) | 55.7 | 69.2 | 68.6 |
| YOLO26m fine-tuned | tuned on tuning set | 48.8 | 72.2 | 54.9 |
| YOLO26m fine-tuned | **tuned on 09 (80 trials)** | **58.8** | 72.5 | 73.2 |

On 09, the fine-tuned detector won, so it became `configs/finetuned.yaml`.

## 4. Held-out test: MOT17-04

| Configuration | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | FP | FN | Recall | Prec. | IDs (GT 83) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 committed predictions (`legacy_v1`) | 47.4 | 44.8 | 50.9 | 38.7 | 55.7 | 305 | 12386 | 16448 | 65.4 | 71.5 | 255 |
| v1 settings re-run in this pipeline | 46.8 | 44.7 | 49.7 | 38.7 | 53.7 | 322 | 12475 | 16347 | 65.6 | 71.4 | 248 |
| YOLO26x@1280 + BoT-SORT defaults | 50.4 | 42.0 | 60.4 | 43.9 | 58.2 | 18 | 2150 | 24504 | 48.5 | 91.5 | 67 |
| YOLO26x@1280 + tuned (`v2_zeroshot`) | 52.7 | 44.7 | 62.2 | 47.1 | 61.2 | 19 | 2231 | 22920 | 51.8 | 91.7 | 72 |
| + smoothing, retuned post-processing (`v2.1_zeroshot_smooth`) | 53.3 | 45.2 | 62.9 | 47.6 | 61.6 | **16** | 2114 | 22813 | 52.0 | 92.1 | 71 |
| YOLO26m fine-tuned + tuning-set settings | 47.5 | 44.7 | 51.0 | 49.2 | 57.5 | 72 | 3050 | 21014 | 55.8 | 89.7 | 122 |
| YOLO26m fine-tuned + 09 settings (`v2_finetuned`) | 47.4 | 44.0 | 51.6 | 48.6 | 57.7 | 63 | 2876 | 21484 | 54.8 | 90.1 | 94 |
| **YOLO26m CrowdHuman + MOT17, 09 settings (`v3_crowdhuman`)** | **57.3** | **52.5** | **63.3** | **63.9** | **71.8** | 24 | **1411** | **15743** | **66.9** | **95.8** | 69 |

**Findings**
- The fine-tuned detector did not transfer to MOT17-04. Recall rose only from 51.8 to 54.8,
  against 78.8 on 09, and association got worse. MOT17-04 is a high, static viewpoint over a
  dense crowd; the five training sequences are mostly street-level. Five sequences are too
  little scene variety, and selecting on a single validation sequence (09) was too weak a
  signal. Training on CrowdHuman is the standard fix; it worked (section 6).
- The zero-shot pipeline gains come from precision and identity: FP 12,386 → 2,231,
  ID switches 305 → 19, predicted IDs 255 → 72 (83 in GT). Recall is lower than v1
  (65.4 → 51.8), because v1 accepted detections down to 0.01 confidence.
- Live mode (`robonomous demo`, 1080p MOT17-09 clip): 5.5 FPS with YOLO26x@1280 and
  9.6 FPS with YOLOv8m@640 on the RTX 3050 Laptop GPU, so not real-time on this hardware.

## 5. Accuracy round 2 (2026-12-22, tuning set)

Miss analysis on the tuning set (`val_zs_yolo26x_tuned`, IoU ≥ 0.5): 57% of missed GT boxes
are people under 25% visible, 41% are 50–100 px tall. Detection, not association, limits HOTA.
Each variant below was tuned (60 trials) before comparing.

| Variant | HOTA | IDF1 | MOTA | Kept |
|---|---|---|---|---|
| YOLO26x@1280, v2 settings | 47.3 | 57.8 | 46.9 | |
| + smoothing σ=3, min track length 20, interpolation ≤ 120 frames | **48.1** | **58.7** | **48.6** | yes |
| YOLO26x@1920, v2 settings | 44.0 | 53.6 | 39.1 | no |
| + horizontal-flip TTA (WBF) | 47.9 | 57.7 | 47.5 | no |
| + YOLO11x ensemble (WBF) | 47.7 | 58.0 | 48.5 | no |

A full 60-trial retune with smoothing on kept the v2 tracker settings. MOT17-04, run once
afterwards: 53.3 HOTA (table in section 4).

## 6. CrowdHuman detector (2026-12-22 to 2026-12-23)

Data: CrowdHuman train (15,000 images, 339,565 full-body boxes, `scripts/make_crowdhuman_dataset.py`)
plus MOT17-02/05/10/11/13; validation on MOT17-09. YOLO26m from COCO weights, 1280 px, batch 2,
8 epochs, about 9 h of GPU time on the RTX 3050. The best epoch was picked on MOT17-09.

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| MOT17-09 mAP50-95 | 0.599 | 0.594 | 0.606 | 0.612 | 0.618 | 0.625 | **0.637** | 0.629 |

For comparison, the MOT17-only fine-tune reached 0.55–0.59.

Detector choice on MOT17-09. Both detectors went through the same 80-trial search (seed 0,
same search space with smoothing; logs `outputs/tune/sel09_*.jsonl`, not committed):

| Detector | HOTA, default settings | HOTA, tuned | DetA | AssA | MOTA | IDF1 | Recall | Precision |
|---|---|---|---|---|---|---|---|---|
| YOLO26x zero-shot | 52.3 | 56.6 | 59.5 | 54.0 | 69.8 | 70.0 | 74.1 | 94.9 |
| **YOLO26m CrowdHuman + MOT17** | **61.1** | **65.1** | **70.2** | **60.4** | **82.6** | **77.4** | **86.1** | **96.3** |

The CrowdHuman detector won on 09, so its tuned settings became `configs/crowdhuman.yaml`.
MOT17-04, run once afterwards: **57.3 HOTA / 63.9 MOTA / 71.8 IDF1** (section 4).

**Findings**
- This time the 09 result carried over to MOT17-04. Recall went from 52.0 to 66.9 and precision
  from 92.1 to 95.8, so detection accuracy (DetA) went from 45.2 to 52.5. Association (AssA)
  barely moved (62.9 to 63.3). Most of the gain is people the old detector never found.
- ID switches went up from 16 to 24, because the tracker now follows more people through the crowd.
- Caveat: 09 was used to pick the epoch, the tracker settings and the detector. The MOT17-only
  fine-tune also won on 09 and then lost on MOT17-04, so a win on 09 alone proves little.
  MOT17-04 is the number to trust, and it was run once.
- The trained weights are not public, so `configs/default.yaml` stays on public YOLO26x
  weights. Reproducing v3 means running the two dataset scripts and `train_detector.py`.

