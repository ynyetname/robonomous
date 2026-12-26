# Robonomous

Pedestrian tracking with YOLO and BoT-SORT, measured honestly on MOT17.

![Robonomous tracking people on MOT17-04](assets/tracking_mot17-04.webp)

<sub>MOT17-04 with v3's output: every number is one person's ID, and it should stay with that
person for as long as they're in view. Frames from
[MOTChallenge](https://motchallenge.net/data/MOT17/) (CC BY-NC-SA 3.0).</sub>

Robonomous finds the people in each frame of a video and gives every one of them an ID that
sticks, even when they walk behind each other or behind a lamp post. A YOLO detector does the
finding. BoT-SORT does the linking: it predicts where everyone should be with a Kalman filter,
corrects for the camera moving, and compares appearance with a CLIP ViT-B/16 re-identification
model, so a person who disappears for a moment gets the same ID when they come back. There's
also a live mode for a webcam or video file that prints the tracks as one JSON line per frame,
so a robot controller or any other program can use them.

## Results

All numbers below come from [TrackEval](https://github.com/JonathonLuiten/TrackEval), the code
behind the MOTChallenge leaderboard, on MOT17-04. I never tuned anything on that sequence; it's
kept aside as a test (more on that in [Evaluation protocol](#evaluation-protocol)).

![HOTA, MOTA and IDF1 on MOT17-04 for v1, v2.1 and v3](assets/results_mot17-04.png)

| Version | Detector | HOTA | MOTA | IDF1 | ID switches | False positives |
|---|---|---|---|---|---|---|
| v1 (where it started) | YOLOv8m at 640 px | 47.4 | 38.7 | 55.7 | 305 | 12,386 |
| v2 | YOLO26x at 1280 px, tuned BoT-SORT | 52.7 | 47.1 | 61.2 | 19 | 2,231 |
| v2.1 (default config, public weights) | v2 plus track smoothing | 53.3 | 47.6 | 61.6 | 16 | 2,114 |
| v2 with a fine-tuned detector | YOLO26m trained on 5 MOT17 sequences | 47.4 | 48.6 | 57.7 | 63 | 2,876 |
| **v3 (best)** | **YOLO26m trained on CrowdHuman + MOT17** | **57.3** | **63.9** | **71.8** | 24 | **1,411** |

Compared with v1, HOTA is up 9.9 points, MOTA 25.2 and IDF1 16.1. People swap IDs 92% less
often (305 times down to 24), and there are 89% fewer false detections. v3 also finds far more
people than v2.1: recall goes from 52.0% to 66.9% while precision rises from 92.1% to 95.8%.

v3 needs a detector you train yourself (about 9 hours on my laptop GPU, see
[Training a detector](#training-a-detector)), so the default config sticks to public weights and
gives the v2.1 numbers out of the box.

Here's what moved the score, measured on the six sequences I used for tuning:

| Step | HOTA |
|---|---|
| v1 detector (YOLOv8m at 640 px), BoT-SORT defaults | 40.1 |
| Bigger detector at higher resolution (YOLOv8x at 1280 px) | 44.4 |
| Best of three large detectors (YOLO26x at 1280 px) | 46.0 |
| Tuned tracker thresholds and gap filling (60-trial search) | 47.3 |
| Smoothing each track over time, retuned filters | **48.1** |

The last step, the CrowdHuman-trained detector, can't go in this table: it was trained on five
of these six sequences. On the one it never saw, MOT17-09, it scored 65.1 HOTA against 56.6 for
the zero-shot detector, both tuned the same way.

Some things I tried didn't help, so they're off by default (they're still config options):
running the detector at 1920 px (44.0), adding a horizontally flipped pass (47.9), and combining
YOLO26x with YOLO11x (47.7). Turning off the appearance model costs a little (47.0), so it stays on.

### Two things I got wrong along the way

**The original numbers were off.** v1's README reported HOTA 43.3, MOTA 37.0 and IDF1 47.2. When
I checked the evaluation code, it was scoring all 141 annotated tracks in MOT17-04 instead of the
83 pedestrians the benchmark actually scores, including boxes marked "ignore" and things that
aren't pedestrians, and its "HOTA" didn't measure identity at all. Re-scored with TrackEval, the
same v1 predictions get 47.4 / 38.7 / 55.7. They're kept in `benchmarks/legacy_v1/`, so anyone
can re-run that comparison with one command, and everything in this README uses TrackEval.

**Fine-tuning on MOT17 didn't transfer.** A YOLO26m trained on five MOT17 sequences beat the
off-the-shelf detector on the validation sequence (58.8 vs 55.7 HOTA on MOT17-09) and has the
best MOTA on MOT17-04, but its HOTA there was 47.4. MOT17-04 is filmed from high up over a dense
crowd, and five mostly street-level sequences weren't enough variety. I kept the result in the
table instead of quietly dropping it, and the default stayed the off-the-shelf detector, which
was chosen before MOT17-04 was ever run. Adding CrowdHuman's 15,000 crowd photos to the training
data fixed it: that's v3.

### Where it still falls short

The tracker rarely loses anyone it has found: 24 ID switches across 1,050 frames with v3. Most of
the error comes from people the detector never finds. Before CrowdHuman, those were mostly
people who were almost completely hidden or small and far away:

![Recall by visibility and by person height](assets/missed_people.png)

MOT17 labels the full body of a person even when only their head is showing. A detector trained
on COCO only boxes the part it can see, so those people are either missed or matched too loosely
to count. [CrowdHuman](https://www.crowdhuman.org/) labels people the same way, which is why
training on it lifted recall on MOT17-04 from 52.0% to 66.9%. A third of the labelled person boxes
in MOT17-04 are still missed, so detection is still where the remaining points are.

The full record of every run, with configs and per-sequence numbers, is in
[benchmarks/README.md](benchmarks/README.md).

## Demo

![Tracking people outside a shop on MOT17-09](assets/demo_mot17-09.webp)

<sub>v3 on MOT17-09. Watch person 4, in the black jacket: they walk behind two people, disappear
completely, and come out the other side still as number 4. The detector never trained on this
video, though I did use it to pick v3's settings. Frames from
[MOTChallenge](https://motchallenge.net/data/MOT17/) (CC BY-NC-SA 3.0).</sub>

## How it works

![How Robonomous works: frames go through detection, appearance and camera motion once, then BoT-SORT links the boxes, the tracks are cleaned up, and TrackEval scores them](assets/archit.png)

**Finding people.** Each frame goes through YOLO at 1280 px, and person boxes are kept down to a
confidence of 0.1. Keeping weak boxes is deliberate: BoT-SORT matches the confident boxes first,
then uses the weak ones to keep existing tracks alive through partial occlusion. A weak box can
extend a track but never start one. If you switch on the flipped pass or extra models, their
boxes are merged with weighted box fusion, which never merges two boxes from the same pass, so
two people standing close together stay separate.

**Appearance and camera motion.** Every box above `reid.min_conf` is cropped and turned into a
1280-number CLIP-ReID embedding, a fingerprint of how that person looks. Weaker boxes are
skipped because BoT-SORT only compares appearance for confident matches, which roughly halves
the cost in crowded scenes. ECC estimates how the camera moved between frames, which matters for
MOT17-05, 10, 11 and 13, where the camera is handheld or on a vehicle.

**Caching.** Detection, embeddings and camera motion are about 99% of the compute, and none of
them depend on tracker settings. So they're computed once per sequence and saved in
`~/.cache/robonomous/<sequence>/`, in files named after the settings that produced them;
changing the detector or its resolution creates a new cache instead of reusing a stale one.
BoT-SORT then runs on the cached arrays and gets exactly the same inputs a live run would, so
results are identical, but a full tracking run takes seconds instead of minutes. That's what
makes it practical to tune the tracker with hundreds of trials on a laptop. The tracker is
updated on every frame, including frames with no detections, so lost tracks age correctly.

**Clean-up.** Boxes that stick out of the image are clipped rather than thrown away, so people
entering or leaving the frame still count. Tracks shorter than `min_track_len` frames are dropped
as noise. If a person vanishes for up to `interpolate_max_gap` frames and comes back with the
same ID, the gap is filled with straight-line motion. Finally, each track is smoothed over time
with a Gaussian kernel (`smooth_sigma`). It fits a local straight line rather than taking a plain
average, so boxes don't lag behind at the start and end of a track. Smoothing alone was worth
about 0.7 HOTA.

**Scoring.** Results are written in the MOTChallenge format next to a copy of the exact config
used, and TrackEval scores them with the official rules: HOTA with its detection and association
parts, CLEAR MOT (MOTA, ID switches, false positives and negatives) and IDF1.

**Live mode** skips the cache and the clean-up. It reads frames from a camera or file, runs YOLO,
and hands the boxes to BoT-SORT, which computes the embeddings and camera motion itself. Tracks
come out as one JSON line per frame, optionally with an annotated video.

The code is split into small modules under `src/robonomous/`:

| Module | What it does |
|---|---|
| `config.py` | Loads `configs/default.yaml`, applies `--set section.key=value` overrides, and rejects keys that don't exist. |
| `detector.py` | Wraps Ultralytics YOLO; optionally adds flipped or extra-model passes merged with weighted box fusion. |
| `tracker.py` | Builds BoxMOT's BoT-SORT from the config, replays cached camera motion, and uploads each frame's ReID crops in one batch. |
| `pipeline.py` | Builds or loads the feature cache, runs tracking from it, and applies the clean-up for one sequence. |
| `postprocess.py` | Clipping, short-track removal, gap filling and Gaussian smoothing. |
| `evaluation.py` | Runs TrackEval, with a small shim for NumPy 2. |
| `tune.py` | Random search over tracker and clean-up settings, in parallel, on cached features. |
| `demo.py`, `visualize.py` | Live mode, drawing and annotated video. |
| `cli.py` | The `robonomous track / eval / tune / demo` commands. |

### Design decisions

- **A held-out test sequence.** Every choice was made on six other MOT17 sequences, and MOT17-04
  was run once at the end. Tuning on the sequence you report would make the score look better
  than it is. The training-data script refuses MOT17-04 outright, so it can't leak in by accident.
- **Measure before adding complexity.** Higher resolution, flipped-image augmentation and a
  two-model ensemble were all built and tuned, and all lost to the simpler setup, so none of them
  is on by default.
- **Only public weights in the default.** Anyone can reproduce v2.1 without training anything.
  The best result, v3, comes with everything needed to rebuild it: the dataset scripts, the
  training command and `configs/crowdhuman.yaml`.
- **BoxMOT pinned to 16.0.11.** It's the last version that ships CLIP-ReID and the BoT-SORT
  constructor this code uses; newer versions removed both.
- **One config file, loud failures.** A typo in a config key raises an error instead of being
  ignored. The original code passed a `max_time_lost` setting that did nothing, and nobody
  noticed. Every run saves the config it actually used.
- **Big files stay out of git.** Weights, caches and the dataset live outside the repository.
  Only small reference results go into `benchmarks/`, and the README images into `assets/`.

## Installation

You need Python 3.10 or newer. A CUDA GPU makes a big difference; I ran everything on an RTX 3050
laptop GPU with 6 GB.

```bash
git clone https://github.com/ynyetname/robonomous.git
cd robonomous

# Option 1: conda (installs CUDA 13.0 PyTorch wheels)
conda env create -f environment.yaml
conda activate robonomous

# Option 2: pip into an existing environment
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # or .../whl/cpu
pip install -e ".[dev]"
```

Model weights download on first use into `~/.cache/robonomous/weights` (YOLO from Ultralytics,
`clip_market1501.pt` from BoxMOT).

For the benchmark you'll also need [MOT17](https://motchallenge.net/data/MOT17/) (5.9 GB). Every
sequence comes in three copies that differ only in their public detections, and Robonomous uses
its own detector, so the `-FRCNN` copy is enough:

```bash
unzip MOT17.zip "MOT17/train/*-FRCNN/*" "MOT17/train/*-FRCNN/*/*" -d data/
# -> data/MOT17/train/MOT17-04-FRCNN/{img1,gt,seqinfo.ini}
```

If you put it somewhere other than `data/MOT17`, add `--set data.mot17_root=/path/to/MOT17` to
the commands below.

## Quick start

```bash
# Track the test sequence, write MOT results and score them
robonomous track --seq MOT17-04-FRCNN --name mot17_04 --eval     # -> outputs/mot17_04/
robonomous track --seq MOT17-04-FRCNN --name mot17_04 --video    # also renders an annotated mp4

# Score any folder of <sequence>.txt files, e.g. the reference results in this repo
robonomous eval --pred-dir benchmarks/v3_crowdhuman --seq MOT17-04-FRCNN

# Live: webcam 0 or a video file, one JSON line per frame
robonomous demo --source 0
robonomous demo --source walk.mp4 --output tracked.mp4 --no-show

# Tune the tracker and clean-up settings on sequences you don't report on
robonomous tune --seq MOT17-02-FRCNN MOT17-05-FRCNN MOT17-09-FRCNN MOT17-10-FRCNN \
                MOT17-11-FRCNN MOT17-13-FRCNN --trials 60 --workers 2
```

If the `robonomous` command isn't on your PATH, `python -m robonomous ...` does the same thing.
Tests run with `python -m pytest` and need neither the dataset nor a GPU.

## Configuration

Everything lives in [`configs/default.yaml`](configs/default.yaml).
[`configs/crowdhuman.yaml`](configs/crowdhuman.yaml) (v3) and
[`configs/finetuned.yaml`](configs/finetuned.yaml) are the same file set up for the trained
detectors. You can override any key from the command line, and a misspelled key is an error
rather than something that silently does nothing:

```bash
robonomous track --set detection.model=yolov8x.pt --set detection.imgsz=1280 --set tracker.track_buffer=60
```

| Section | What you can set |
|---|---|
| `data` | `mot17_root`, `split`, `sequences` |
| `runtime` | `device` (`"0"` or `"cpu"`), `half`, `cache_dir`, `weights_dir`, `output_dir` |
| `detection` | `model`, `imgsz`, `conf`, `iou`, plus `flip` and `extra_models` for test-time augmentation and ensembles |
| `reid` | `weights` (CLIP-ReID ViT-B/16), `min_conf` (only embed boxes above this) |
| `tracker` | BoT-SORT thresholds, `track_buffer`, `cmc_method`, `with_reid` |
| `postprocess` | `clip_to_frame`, `min_track_len`, `interpolate_max_gap`, `smooth_sigma` |

Results are written in the MOTChallenge format, `frame,id,x,y,w,h,conf,-1,-1,-1`, with 1-based
frames and boxes in pixels. The live mode prints lines like
`{"frame": 12, "timestamp": ..., "tracks": [{"id": 3, "bbox": [x, y, w, h], "conf": 0.91}]}`.

## Training a detector

```bash
python scripts/make_yolo_dataset.py --mot17-root data/MOT17 --out ~/.cache/robonomous/yolo_mot17 \
    --train MOT17-02-FRCNN MOT17-05-FRCNN MOT17-10-FRCNN MOT17-11-FRCNN MOT17-13-FRCNN --val MOT17-09-FRCNN
python scripts/train_detector.py --data ~/.cache/robonomous/yolo_mot17/mot17.yaml \
    --model yolo26m.pt --name yolo26m_mot17 --epochs 10 --batch 2      # about 2 h on an RTX 3050 6 GB
```

The best checkpoint ends up in `~/.cache/robonomous/weights/yolo26m_mot17.pt`, which is what
`configs/finetuned.yaml` loads. On a 6 GB card, stick to batch 2 at 1280 px; batch 4 spills into
shared memory and runs about 30 times slower. If a run gets interrupted, add `--resume`.

For v3, download CrowdHuman's train images and `annotation_train.odgt`, convert its full-body
boxes, and train on CrowdHuman plus the five MOT17 sequences:

```bash
python scripts/make_crowdhuman_dataset.py --crowdhuman ~/Downloads/CrowdHuman \
    --mot17-yolo ~/.cache/robonomous/yolo_mot17 --out ~/.cache/robonomous/yolo_crowdhuman
python scripts/train_detector.py --data ~/.cache/robonomous/yolo_crowdhuman/crowdhuman_mot17.yaml \
    --model yolo26m.pt --name yolo26m_crowdhuman --epochs 8 --batch 2 \
    --mem-fraction 0.85 --cpu-assign-boxes 250                       # about 9 h on an RTX 3050 6 GB
robonomous track --config configs/crowdhuman.yaml --seq MOT17-04-FRCNN --name v3 --eval
```

The last two flags matter on a 6 GB card. A CrowdHuman mosaic can hold about 1,000 people, and
matching that many boxes to predictions needs around a gigabyte of extra GPU memory for a
moment. `--cpu-assign-boxes` does that matching on the CPU for crowded batches (same result,
checked in the tests), and `--mem-fraction` stops PyTorch from spilling into shared memory,
which is what makes training suddenly several times slower. One more laptop lesson: if training
slows to a crawl after the laptop wakes from sleep, check `nvidia-smi`. Mine came back with the
GPU memory clock stuck at 810 MHz, and resetting the graphics driver (Win + Ctrl + Shift + B)
fixed it.

## Evaluation protocol

Scores come from TrackEval's `MotChallenge2DBox`. Only pedestrians the benchmark marks for
scoring count, and predictions that land on distractors (people who aren't moving, people on
bikes or motorbikes, reflections) are removed before scoring, the same as on the official
leaderboard.

MOT17-04 is the test sequence and nothing was chosen by looking at it. The detector comparison
and every tracker and clean-up setting for the default config were tuned on MOT17-02, 05, 09,
10, 11 and 13. The trained detectors used 02, 05, 10, 11 and 13 for training, so their tracker
settings, the training epoch to keep and the choice of detector were made on 09 alone. Both the
zero-shot and the CrowdHuman detector went through the same 80-trial search on 09 before
MOT17-04 was run once.

One caveat: MOT17-04 belongs to the training split, because the test split's labels are private.
These numbers show progress within this project, but they can't be compared directly with the
MOTChallenge test-server leaderboard.

## Project structure

```
robonomous/
├── assets/                     # README images
├── benchmarks/                 # reference results (MOT files, metrics, configs) and the experiment record
├── configs/
│   ├── default.yaml            # default: YOLO26x at 1280 px (public weights), tuned BoT-SORT
│   ├── crowdhuman.yaml         # v3: YOLO26m trained on CrowdHuman + MOT17
│   └── finetuned.yaml          # MOT17-fine-tuned YOLO26m
├── scripts/
│   ├── make_yolo_dataset.py    # MOT17 -> YOLO labels (refuses MOT17-04)
│   ├── make_crowdhuman_dataset.py  # CrowdHuman full-body boxes -> YOLO labels
│   └── train_detector.py       # train or fine-tune a YOLO checkpoint
├── src/robonomous/             # the package (modules described in "How it works")
├── tests/                      # pytest suite, no dataset or GPU needed
└── environment.yaml, pyproject.toml, requirements.txt, LICENSE
```

## What's next

- **Submit to the MOTChallenge test server** for a number that's comparable with published work.
- **A bigger CrowdHuman-trained detector.** v3 is YOLO26m, because that's what fits a 6 GB card;
  YOLO26x, which won the zero-shot comparison, should find more of the people still missed.
- **Make live mode real-time.** It currently runs at 5.5 FPS with YOLO26x at 1280 px, or 9.6 FPS
  with YOLOv8m at 640 px, on 1080p video with the RTX 3050. TensorRT export and computing
  appearance embeddings only for unmatched people should close most of that gap.
- **Compare other trackers** (ByteTrack, OC-SORT, Deep OC-SORT, StrongSORT) on the same cached
  detections, which makes it a fair fight.
- **A lighter appearance model** such as OSNet for CPU and edge devices.
- Multi-camera input and a Docker image.

## License

MIT, see [LICENSE](LICENSE). [BoxMOT](https://github.com/mikel-brostrom/boxmot) and
[Ultralytics](https://github.com/ultralytics/ultralytics) are AGPL-3.0 dependencies with their
own terms.

## Acknowledgments

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) for detection
- [BoxMOT](https://github.com/mikel-brostrom/boxmot) for the BoT-SORT and CLIP-ReID implementation
- [CLIP-ReID](https://github.com/Syliz517/CLIP-ReID) for the re-identification model
- [TrackEval](https://github.com/JonathonLuiten/TrackEval) for the official metrics
- [MOT17](https://motchallenge.net/data/MOT17/) and [CrowdHuman](https://www.crowdhuman.org/) for the data

## Contact

Ayyan Aftab · GitHub [@ynyetname](https://github.com/ynyetname)
