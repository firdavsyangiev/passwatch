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
| Whole pipeline on rendered video | Working, measured below |
| Whole pipeline on one real video at home | Working after naming the menu, measured below |
| Detector trained on real kitchen footage | Not yet, waiting for footage |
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

- The clock covers the time a dish stands still. Carrying it in or out is not waiting.
- Half a dish next to someone's arm is still the same dish, not a new one.

## Results

Nothing here was measured in a working kitchen. There are four separate checks, from easiest to hardest.

### 1. Logic only, simulated detections

200 random services with 4,095 dishes, including hidden dishes, missed frames, changed tracker numbers and dishes replaced in the same spot. A dish counts as correct only if both its start and its end are within 2 seconds.

| Method | Correct | Dishes reported |
|---|---|---|
| Tracker numbers only | 2,375 of 4,095 (58%) | 5,855 |
| Board | 4,084 of 4,095 (99.7%) | 4,095 |

Reproduce it with `passwatch evaluate --simulate 200`.

### 2. Whole pipeline, rendered video

![Four dishes on a rendered counter, one of them marked red after 40 seconds](docs/rendered-clip.jpg)

*A 3D scene made in code, not a real kitchen. Limits are set to 20 and 40 seconds for these short clips.*

[`vision/synthetic`](vision/synthetic) films a 3D kitchen pass, so the exact time of every dish is known. The detector was trained on 176 rendered photos of other random scenes.

| Clip | Open-vocabulary model | Trained on rendered photos |
|---|---|---|
| Three clips used while fixing bugs | 8 of 11 | 11 of 11 |
| One clip kept aside until the end | 4 of 7 | **7 of 7**, worst error 0.13 s |

The first run on these clips counted 11 dishes where there were 6: an arm moving off a dish made it look like a new one. The simulation in check 1 had no such case. The fix is in `board.py`, with tests.

### 3. Real photos, detection only

![Real photos of a fajita pan, a burrito bowl and nachos with the detected dishes outlined](docs/real-photos.jpg)

*Boxes drawn by `passwatch photo`. A photo has no time in it, so there is no clock.*

- The open-vocabulary model found the main dish in all five real food photos. It also counted some sauce cups as dishes.
- The detector trained on rendered photos failed here. It missed the bowl and the nachos, and marked a beer label as a dish.

A perfect score on rendered images says little about real ones, so a real kitchen needs a detector trained on real footage.

### 4. Real video, at home

One 70 second phone video of a kitchen table: a bowl of food, two bananas on a plate, a round loaf of bread, and a mug of water that should not count. The true times were read from the frames before the first run. Untrained open-vocabulary model.

| Dish | Real wait | First run, default settings | After naming the menu: `--look-for bread banana` |
|---|---|---|---|
| Bowl of food | 44.4 s | 44.2 s | 44.2 s |
| Bananas | 26.4 s | 11.4 s, seen 14 s late | 26.1 s |
| Bread | 32.2 s | not found | 32.2 s |
| Mug of water | not a dish | not counted | not counted |

The clock held while a hand covered the bowl several times and while the bowl was pushed to a new place. The misses came from the words, not the picture: asked for "plate of food" the model gave the bananas 0.25, asked for "banana" 0.71, and blurring the video further changed little. The last column was tuned on this same video, so it is not proof for the next one.

## Try it

Needs Python 3.10+ and Node 20.9+.

```bash
./demo.sh
```

This installs what is missing, starts the API and the dashboard, plays a simulated service and opens http://localhost:3010. Ctrl+C stops everything.

<details>
<summary>The same by hand, in three terminals</summary>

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

</details>

With a real video:

```bash
pip install -e "./vision[video]"
passwatch run service.mp4 --device mps --output annotated.mp4 --events events.jsonl
```

For still photos, use `passwatch photo dish.jpg`. Name what is on the menu if it is not a plate, bowl, pan or box of food: `--look-for bread banana`. `--device mps` is for Apple silicon. A dish turns yellow after 6 minutes and red after 10. Copy `vision/config.example.json` to change that or to mark the counter area, then pass it with `--config`. For a clip of a minute or two, `vision/config.test-clip.json` uses 20 and 40 seconds.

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
- Sauce cups can be counted as dishes. Set `min_area` (or `--min-area 0.04` for photos) to skip small things.
- Naming a dish from its picture is not reliable yet: asked to choose from the menu, the model called nachos a burrito bowl.
- Strong coloured light, such as neon, changes how a dish looks and has not been tested on video.

## Privacy

PassWatch follows dishes, not people. It has no face recognition and does not measure staff. The API stores dish names and times, never images. Footage, training photos and model weights stay out of this repository.

## License

AGPL-3.0, as required by Ultralytics YOLO.
