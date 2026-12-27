# PassWatch

In a restaurant, a finished dish sits at the pass until someone carries it out. PassWatch points a camera at that counter and times every dish: how long it has waited, which one to take first, and how the whole service went.

![Dashboard showing five waiting dishes, sorted by how long they have waited](docs/dashboard.png)

*The screenshot shows simulated dishes.*

## Status

| Part | State |
|---|---|
| Timing logic and API | Working, covered by tests |
| Dashboard | Working |
| Detection without training | Working through an open-vocabulary model, slow on a CPU |
| Detector trained on kitchen footage | Not yet, waiting for footage |
| Dish names (classifier) | Training code is ready, no trained model yet |
| Accuracy in a real kitchen | **Not measured yet** |

## How it works

```
video -> YOLO26 finds dishes -> ByteTrack numbers them -> board keeps the clocks -> API -> dashboard
                                                       -> MobileNetV2 names the dish
```

The interesting part is [`vision/passwatch/board.py`](vision/passwatch/board.py). A tracker loses a dish whenever a cook leans over it, then gives it a new number, and the clock would start again. The board uses what is true at a pass, that dishes mostly stand still:

- A dish that disappears is given a few seconds to come back. It must return to the place where it stood and have similar colours.
- If it does not return, the wait ends at the last moment it was seen, so those extra seconds are never added.
- Two dishes whose tracker numbers get swapped keep their own clocks.

### Simulated results

200 random services with 4,095 dishes, including hidden dishes, missed frames, changed tracker numbers and dishes replaced in the same spot. A dish counts as correct only if both its start and its end are within 2 seconds.

| Method | Correct | Dishes reported |
|---|---|---|
| Tracker numbers only | 2,375 of 4,095 (58%) | 5,855 |
| Board | 4,078 of 4,095 (99.6%) | 4,098 |

This tests the logic, not the detector. Real footage will be harder. Reproduce it with `passwatch evaluate --simulate 200`.

## Try it

Needs Python 3.10+ and Node 20.9+. In three terminals:

```bash
# 1. API
pip install -e ./api -e ./vision
export PASSWATCH_TOKEN=choose-something
uvicorn --factory passwatch_api.app:create_app --port 8000

# 2. Dashboard, at http://localhost:3000
cd dashboard && npm install && npm run dev

# 3. Simulated service, no camera needed
export PASSWATCH_TOKEN=choose-something
passwatch demo --api http://localhost:8000
```

With a real video:

```bash
pip install -e "./vision[video]"
passwatch run service.mp4 --device mps --output annotated.mp4 --events events.jsonl
```

`--device mps` is for Apple silicon. A dish turns yellow after 6 minutes and red after 10. Copy `vision/config.example.json` to change that or to mark the counter area, then pass it with `--config`. For a clip of a minute or two, `vision/config.test-clip.json` uses 20 and 40 seconds.

## Train on your own kitchen

```bash
cd vision
python scripts/extract_frames.py data/videos/*.mp4   # stills from video
python scripts/autolabel.py                          # draft boxes, then correct them by hand
python scripts/train_detector.py --device mps
python scripts/train_dishes.py                       # one folder of photos per dish
```

To check the timer, note the real times with a stopwatch in a CSV with the columns `placed_s,taken_s`:

```bash
passwatch evaluate --events events.jsonl --truth stopwatch.csv
```

## Known limits

- If a dish is replaced within four seconds by an identical one in the same spot, the two are counted as one.
- A dish hidden for more than four seconds is counted as taken. Both limits come from `grace_s`.
- The camera has to stay still.

## Privacy

PassWatch follows dishes, not people. It has no face recognition and does not measure staff. The API stores dish names and times, never images. Footage, photos and model weights are excluded from this repository.

## License

AGPL-3.0, as required by Ultralytics YOLO.
