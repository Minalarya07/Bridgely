# SignDETR breakdown

Source reviewed: [nicknochnack/SignDETR](https://github.com/nicknochnack/SignDETR) (author Nick Renotte, README license MIT, Python 3.13). This note is from a local clone of `main` on 20 Nov 2026.

The short version: this is a webcam **object detector for three static hand poses**. It draws a box and prints `hello`, `iloveyou`, or `thankyou`. It does not read the alphabet, it does not watch a sign over time, and it does not turn a sentence of sign into a sentence of text.

---

## 1. What he actually built

The pipeline is a teaching project for **DETR** (DEtection TRansformer), Facebook’s 2020 object-detection architecture, trained on photos he took of himself.

| Stage | What happens | Where |
| --- | --- | --- |
| Collect | Webcam saves a still every second, 30 shots per class, into a folder | `src/utils/collect_images.py` |
| Label | You draw one box around the hand in Label Studio and export YOLO text files | README + `data/*/labels/*.txt` |
| Train | A small DETR learns “which class” and “where is the box” | `src/train.py`, `src/model.py`, `src/loss.py` |
| Run | Each webcam frame is resized to 224×224, passed through the model, and boxes above a confidence cutoff are drawn | `src/realtime.py` |

Each training example is one photo and one box. There is no video, no sequence of frames, and no language model after the detector. The “text” on screen is the class name of the box.

He ships weights at `pretrained/4426_model.pt` (about 108 MB). The filename is an epoch number, so those weights are the result of a long training run. `src/train.py` loads that file and then trains another 100 epochs.

---

## 2. Vocabulary

Configured in `src/config.json`. Class index is the order in that list, which is also the first number in every label file.

| Index | Class name | What it is | Train images | Test images |
| --- | --- | --- | --- | --- |
| 0 | `hello` | One still pose of the ASL “hello” handshape | 32 | 7 |
| 1 | `iloveyou` | One still pose of the ASL “I love you” handshape (thumb, index, pinky) | 34 | 3 |
| 2 | `thankyou` | One still pose of the ASL “thank you” handshape | 34 | 5 |

Counts are the class id inside the label files, not the word in the filename. A few filenames do not match the label (train filenames say 30 hello / 35 iloveyou / 35 thankyou). Training reads the label file.

**Letters:** none. No A–Z, no J/Z motion letters, no fingerspelling.

**Other words:** none. No yes, no, please, name signs, or numbers.

**Sentences:** none. The model never outputs more than a class label for a box.

In real ASL, “hello” and “thank you” are movements. This project freezes one frame of the pose, so it is recognizing a hand shape in a photo of the author, not the sign as a motion.

There is also a fourth, hidden output class inside the network: **“no object”**. DETR always predicts a fixed number of slots (here, 25). Slots that are not a sign are trained as this extra class. It is not a sign you can show the camera. `realtime.py` drops it before drawing (`softmax` over all classes, then `[:,:,:-1]`).

---

## 3. The dataset he included

| Split | Images | Label files | Boxes per image |
| --- | --- | --- | --- |
| `data/train` | 100 | 100 | exactly 1 |
| `data/test` | 15 | 15 | exactly 1 |

- Photos are JPEGs from a webcam (`cv2.VideoCapture`).
- Labels are YOLO lines: `class_id center_x center_y width height`, all four box numbers between 0 and 1.
- Example (`thankyou`, class 2): `2 0.553 0.558 0.396 0.354`
- One person, one setting, one hand region per frame. That is enough to demo the code. It is not enough to trust the model on someone else’s hands, lighting, or camera.

---

## 4. How a frame becomes a word

```text
webcam BGR frame
  -> resize to 224x224
  -> ImageNet normalize (mean 0.485, 0.456, 0.406 / std 0.229, 0.224, 0.225)
  -> ResNet-50 (ImageNet weights, classifier removed)
  -> 1x1 conv: 2048 channels down to 256
  -> flatten the feature map into a sequence of tokens
  -> add 2D sine/cosine position encoding
  -> Transformer encoder (1 layer, 8 heads, dropout 0.1)
  -> Transformer decoder (1 layer) attending to 25 learned "object queries"
  -> two linear heads
       class logits: 4 numbers (3 signs + "no object")
       box: 4 numbers (cx, cy, w, h), passed through sigmoid so they stay in 0..1
  -> keep a query only if its best sign probability is > 0.8 (live) or > 0.95 (test script)
  -> scale the box back up and draw the class name
```

Official DETR uses 6 encoder layers and 6 decoder layers, and a 3-layer MLP for the box. This repo uses **1 encoder layer, 1 decoder layer, and a single linear layer for the box** (`src/model.py`). That is a teaching-sized model. It can separate three very different hand shapes. It will struggle once many signs look alike.

Default constructor values:

| Setting | Value |
| --- | --- |
| Backbone | ResNet-50, ImageNet-1K V1 |
| Hidden size | 256 |
| Attention heads | 8 |
| Encoder layers | 1 |
| Decoder layers | 1 |
| Object queries | 25 |
| Input size | 224×224 |
| Classes in the head | `num_classes + 1` |

`num_classes` is passed in by the script. In the shipped scripts it is the literal `3`, not the length of `config.json`.

---

## 5. Highly technical pieces (spend time here)

These are the parts that take days to understand, not an afternoon of following the README.

### 5.1 Set prediction and the Hungarian matcher

A normal classifier has one label per image. A detector may have zero, one, or many objects, and the model emits a **fixed** list of 25 predictions in no particular order. Prediction slot 3 is not “the third object.”

`HungarianMatcher` in `src/loss.py` builds a cost between every prediction and every ground-truth box:

- classification cost: minus the probability of the true class
- box L1 cost: distance between the two `(cx, cy, w, h)` vectors
- generalized IoU cost: how badly the two rectangles overlap, including a penalty when they do not overlap at all

SciPy’s `linear_sum_assignment` picks the pairing with the lowest total cost. That pairing is the only one that receives a “this slot should be hello at this box” loss. Every unmatched slot is trained as “no object.”

Weights used in training: class 1, L1 box 5, GIoU 2. The “no object” class is down-weighted with `eos_coef=0.1`, because 24 of 25 slots are usually empty and would otherwise dominate the loss.

The small script `src/utils/linearsumeg.py` is just a worked example of that assignment algorithm.

**Why this matters if you change the project:** if you switch to a single cropped-hand classifier, you can delete this whole machinery. If you keep detection, you have to keep it, and you have to keep boxes in the same center-format the loss expects.

### 5.2 Box geometry

Three formats show up:

| Format | Meaning | Used in |
| --- | --- | --- |
| YOLO `cx cy w h` normalized | center and size as fractions of the image | label files, model output after sigmoid |
| `xyxy` | top-left and bottom-right corners | IoU math in `src/utils/boxes.py` |
| pixel `xyxy` | corners in screen pixels | drawing in `realtime.py` and `test.py` |

`generalized_box_iou` is the non-obvious one. Plain IoU is 0 for two boxes that do not touch, so the loss cannot tell “almost overlapping” from “on opposite sides of the frame.” GIoU subtracts the empty area of the smallest box that contains both rectangles, so the model still gets a gradient.

**Bug to know before you trust the live boxes:** `realtime.py` rescales every box to a hardcoded `(1920, 1080)`. If your camera is not 1920×1080, the rectangle will not sit on the hand. `test.py` correctly uses `(224, 224)` because those images were resized.

### 5.3 Positional encoding and object queries

A transformer treats its input as a set. Without positions, it cannot tell the left side of the feature map from the right side. `build_2d_sincos_position_embedding` fills half of the 256 dimensions with a sine/cosine of the row, and half with the column. Those encodings are added to the ResNet tokens.

The decoder does not start from the image. It starts from 25 learned vectors (`query_pos`). Each vector learns to “look for” one object slot. With one hand in frame, one query should fire and the other 24 should say “no object.”

### 5.4 The backbone is doing most of the work

ResNet-50 is pretrained on ImageNet (everyday photos, not hands). Training here mostly adapts those features and teaches the tiny transformer head. That is why a hundred images can appear to “work” on the same person: the network already knows edges, skin-colored regions, and shapes. It has not learned sign language.

The training code never calls `.cuda()` or `.to(device)`. As written, it runs on CPU.

### 5.5 Augmentation that can hurt signs

`src/data.py` training transforms:

1. Resize to 500×500
2. Random crop to 224×224 with probability 0.33 (can cut the hand off; the code retries up to 50 times and only keeps a crop that still contains a box)
3. Resize to 224×224
4. Horizontal flip with probability 0.5
5. Strong color jitter (brightness, contrast, saturation, hue all 0.5)
6. ImageNet normalize

Horizontal flip mirrors left and right hands. Some signs are distinguished by which side of the body they happen on, and a mirrored “I love you” is a different hand. For a three-class demo of symmetric-looking poses it is survivable. For a real vocabulary, turn the flip off or make it an explicit “mirror my off-hand” choice.

If all 50 crop attempts throw, `safe_transform` returns the raw image and boxes **without** resize or normalize. The training loop would then crash or train on a bad sample. The `except` is bare, so it also hides the real error.

### 5.6 What training does not measure

`src/train.py`:

- Adam, learning rate `1e-5`
- batch size 4, `drop_last=True` (100 train images → 25 steps per epoch; the last 0 images are dropped)
- 100 epochs
- checkpoint every 10 epochs into `checkpoints/`
- `CosineAnnealingWarmRestarts` with the first cycle length set to `len(train_dataloader) * 30` (750), but `scheduler.step()` is called **once per epoch**, not once per batch. Over a 100-epoch run the learning rate barely moves.
- The logged “test loss” is the same training loss on 15 images. There is no mAP, no precision, no recall, no confusion matrix.

So you can watch the loss go down and still have no measurement of “did it recognize the sign.”

### 5.7 Things that are hardcoded to 3 classes

Changing `src/config.json` is not enough. These also say `num_classes=3`:

- `src/train.py`
- `src/test.py`
- `src/realtime.py`

The checkpoint’s final layer has shape “4 classes × 256”. A new vocabulary with a different count **cannot** load `4426_model.pt` into a differently sized head unless you load the backbone and transformer and re-initialize `linear_class`. Easiest path for a new class list: build a fresh `DETR(num_classes=len(classes))` and train. You can still start the ResNet from ImageNet, which the constructor already does, and skip his sign checkpoint.

`get_classes()` and `get_colors()` must stay the same length. Colors are RGB triples used by OpenCV drawing.

`pyproject.toml` installs PyTorch, torchvision, albumentations, and Label Studio. It does **not** list `opencv-python` or `scipy`, and both are imported (`cv2` in capture and realtime, `scipy.optimize.linear_sum_assignment` in the loss). You will need to add them. `einops` is listed and unused by the training path.

---

## 6. What you would change to make it yours

Stay inside this architecture only if you want **a few static, visually distinct poses** (on the order of 5–30 hand shapes), detected as boxes.

1. Pick the signs. Write them in `src/config.json` with one color each. Use stable ids; class 0 must stay class 0 after you start labeling.
2. Replace the literal `num_classes = 3` in `train.py`, `test.py`, and `realtime.py` with `len(get_classes())`.
3. Point `collect_images.py` at a new folder and a camera index that exists on your machine (`0` is often the laptop camera; a phone or Continuity Camera may be `1`).
4. Collect on the order of **100–300 images per sign**, from more than one person, both hands, several rooms and distances. His 30-per-class set is a demo.
5. Draw boxes in Label Studio and export YOLO `.txt` files whose stem matches the `.jpg` stem. Keep `images/` and `labels/` as sibling folders. Split some images into `data/test` that the training script never sees. Do not only “test” on frames from the same capture session.
6. Remove `HorizontalFlip`, or keep it only if you have decided mirrored hands are the same class.
7. Start training from the ImageNet ResNet inside `DETR(...)`. Do not load `pretrained/4426_model.pt` unless you are fine-tuning the **same three classes**.
8. Fix the live box scale to the real frame size: `frame.shape[1], frame.shape[0]` (width, height), not `(1920, 1080)`.
9. Add a real metric before you trust it: per-class accuracy on a held-out person, plus a count of false boxes on frames with no sign.
10. Put the model on GPU if you have one (`model.to(device)`, batches to the same device). One hundred epochs of ResNet-50 on CPU is slow.

After that, the live window still only prints one label per box. Turning those labels into a sentence (hold a sign, then another, then space them into words) is new code: a small state machine on top of the detector. That state machine is easy compared with recognizing motion.

---

## 7. How to learn to build this yourself

Build in layers. Each layer is a finished project. SignDETR is layer 3, and it skips layer 1 and 2.

### Layer 1 — one photo, one letter (a weekend to a week)

Goal: webcam → “this frame is the letter A.”

- Learn: images as tensors, train/validation split, a small CNN or a pretrained ResNet classifier, accuracy and a confusion matrix.
- Data: a static alphabet set (see sources below). Letters J and Z are motions, so static datasets usually omit them or fake them.
- Skip detection. Crop or ask the user to put the hand in the center.
- This teaches you more per hour than starting in `loss.py`.

### Layer 2 — hand landmarks, then a classifier (one to two weeks)

Goal: MediaPipe (or similar) gives you ~21 hand points per frame. A small neural net classifies the point pattern.

- Learn: why landmarks survive lighting changes better than raw pixels, and how a sequence of points can represent a short motion.
- Nick Renotte’s older “Real Time Sign Language Detection with Tensorflow” tutorial is this approach, with the same three words (`hello`, `thanks`, `iloveyou`) and an LSTM over frames. SignDETR is his later, detection-based version of that demo.
- You can recognize a short movement (J, Z, hello as a wave) because you keep ~30 frames, not one photo.

### Layer 3 — this repository (one to two weeks to run and retrain, longer to understand DETR)

Goal: “where is the hand, and which of my poses is it?”

- Do this when you specifically want object detection or want to understand transformers on images.
- Read in this order: `config.json` → `collect_images.py` → one label file → `data.py` → `boxes.py` → `model.py` forward pass → `loss.py` → `realtime.py`.
- The paper to read alongside: “End-to-End Object Detection with Transformers” (Carion et al., 2020). His README links the official DETR Colab.

### Layer 4 — isolated signs that move (several weeks to a few months)

Goal: a video clip in, one gloss out (“BOOK”, “MOTHER”).

- A gloss is the written name of a sign, not an English sentence.
- Models: a temporal conv net or transformer over landmark sequences, or a video model (I3D, VideoMAE, or a modern video transformer) over clips.
- Data: WLASL, MS-ASL, or ASL Citizen. You will not fit those into SignDETR’s one-box-per-photo format without throwing away the motion.

### Layer 5 — continuous sign to spoken-language text (a research project)

Goal: a minute of signing in, an English sentence out.

- This is sign language translation, not classification. Standard benchmarks (RWTH-PHOENIX-Weather 2014T, How2Sign, CSL-Daily) pair video with glosses and with written sentences.
- Typical stack: a visual encoder over clips, then a sequence model trained with CTC or as an encoder–decoder, sometimes gloss as an intermediate step, sometimes directly to text.
- Plan on a GPU, a published dataset, and months of reading before a result you would show a user. SignDETR’s loss, queries, and label format do not carry over.

Practical recommendation: use SignDETR as the guided tour of “custom detector.” Build the product you want as layer 1 or 2 first, and only come back to DETR if you need to find the hands in a cluttered frame.

---

## 8. Data you can actually use

SignDETR cannot ingest these as-is. They tell you what to download for the layer you choose. Check each license before you train something you will publish; several are research-only, and many “datasets” are annotation files that point at YouTube rather than a zip of videos.

### Static images (layer 1, closest to this repo’s photos)

| Source | What it contains | Fit for this repo |
| --- | --- | --- |
| [Sign Language MNIST](https://www.kaggle.com/datasets/datamunge/sign-language-mnist) (Kaggle) | 24 ASL letters as 28×28 grayscale. J and Z excluded because they move. About 27k train / 7k test. | Good for learning classification. Too small and too clean to drop into DETR. |
| ASL Alphabet on Kaggle (several dumps, often ~87k photos, A–Z plus SPACE / DELETE / NOTHING) | Color photos of hands on plain backgrounds. | Usable for a letter classifier. For DETR you would still draw a box on each image, which these sets usually do not include. |
| [ISL / other national alphabet sets on Kaggle and Roboflow](https://universe.roboflow.com/) | Indian, Arabic, and other fingerspelling photos. Quality varies wildly. | Roboflow sets sometimes already have YOLO boxes, which **do** match this repo’s label format. Confirm the language (ASL vs ISL vs ArSL) before mixing them. |

### Landmarks and fingerspelling sequences (layer 2)

| Source | What it contains |
| --- | --- |
| [Google Isolated Sign Language Recognition](https://www.kaggle.com/competitions/asl-signs) (Kaggle, 2023) | Landmark sequences (face, hands, pose) for 250 isolated ASL signs. About 94k sequences. No raw video required. Best ready-made set if you want words without building a detector. |
| [ASL Fingerspelling Recognition](https://www.kaggle.com/competitions/asl-fingerspelling) (Kaggle) | Landmark sequences of fingerspelled phrases, not whole-word signs. |
| Your own MediaPipe capture | The right “dataset” for a personal vocabulary. Record 30+ short clips per sign, several people. |

### Isolated whole-sign video (layer 4)

| Source | Scale and language | Notes |
| --- | --- | --- |
| [WLASL](https://dxli94.github.io/WLASL/) | ~2,000 ASL glosses, ~21k clips | Annotations plus video URLs. Many clips have disappeared from YouTube. Word-level only. |
| [MS-ASL](https://www.microsoft.com/en-us/research/project/ms-asl/) | 1,000 ASL signs, ~25k clips | Also URL-based. Microsoft research use terms. |
| [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) | ~2,700 ASL signs, ~83k videos | Collected with Deaf signers; one of the better isolated-ASL sets. Download requires accepting the terms. |
| [PopSign ASL](https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0) | Isolated ASL for a vocabulary game | Smaller, designed for real-time isolated recognition. |
| [AUTSL](https://chalearnlap.cvc.uab.cat/dataset/40/description/) | 226 Turkish Sign Language signs, 38k clips | RGB and depth. Useful if your language is TİD, misleading if you mix it with ASL. |
| [LSA64](https://facundoq.github.io/datasets/lsa64/) | 64 Argentinian Sign Language signs, 3,200 clips | Small enough to train on a single GPU while you learn video models. |
| [INCLUDE](https://github.com/AI4Bharat/INCLUDE) | Indian Sign Language words | Use if the product is ISL. |
| [ASLLRP / SignStream](https://dai.cs.rutgers.edu/dai/s/signstream) (Boston University / Rutgers) | Linguistically annotated ASL | Heavier to parse. Better when you care about linguistics than when you want a quick demo. |

### Continuous signing (layer 5)

| Source | Language | Why people use it |
| --- | --- | --- |
| [RWTH-PHOENIX-Weather 2014T](https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX/) | German Sign Language (DGS) | Weather-forecast videos with glosses and German text. The classic translation benchmark. Domain is narrow. |
| [How2Sign](https://how2sign.github.io/) | American Sign Language | Instructional speech translated into ASL, multi-view, some green screen, aligned English. Large and messy. |
| [OpenASL](https://github.com/chevalierNoir/OpenASL) | ASL | Continuous ASL from public video, with English. |
| [YouTube-ASL](https://github.com/google-research/google-research/tree/master/youtube_asl) and YouTube-SL-25 | ASL and many sign languages | Very large, caption-aligned. Noisy. |
| [CSL-Daily](https://github.com/HCIILAB/CSL-Daily) | Chinese Sign Language | Daily-life sentences, gloss and written Chinese. |
| [BOBSL](https://www.robots.ox.ac.uk/~vgg/data/bobsl/) | British Sign Language | BBC broadcasts. Access is restricted. |

### Recording your own (the set that matches SignDETR)

Public sets rarely look like his folders. To extend **this** code, the matching format is:

- `.jpg` stills
- a sibling `.txt` with one YOLO line per hand
- class ids that match `config.json`

Record those yourself, or take a Roboflow detection project that already exports YOLO and only keep the classes you intend to support. Do not merge ASL, ISL, and BSL labels into one head. The same handshape is a different word in different sign languages.

---

## 9. Effort, relative to starting from this repo

| Goal | Reuse SignDETR? | Rough effort if you already program in Python |
| --- | --- | --- |
| Run his three signs on your webcam | Yes, almost unchanged | A few hours. Install `uv`, Python 3.13, add OpenCV and SciPy, fix the camera index. |
| Add a handful of your own static poses | Yes, new data, new head, retrain | Several days of filming and labeling, then a training run. Understanding the loss can wait. |
| Reliable letters A–Z on new people | No. Use a classifier or landmarks | One to three weeks, mostly data and evaluation. |
| Dozens of moving signs | No. Use clip-level or landmark-sequence models | One to three months, plus a published dataset. |
| Continuous sign-to-text | No | A long project. Start from How2Sign or PHOENIX papers, not from this repo. |

---

## 10. File map

| File | Role |
| --- | --- |
| `src/config.json` | The only vocabulary list, plus box colors |
| `src/utils/collect_images.py` | Webcam capture |
| `src/utils/setup.py` | Loads the config |
| `src/data.py` | Dataset and augmentation |
| `src/utils/boxes.py` | Box conversion, GIoU, batch collation |
| `src/model.py` | DETR |
| `src/loss.py` | Hungarian match, cross-entropy, L1, GIoU |
| `src/train.py` | 100-epoch loop, starts from his checkpoint |
| `src/test.py` | One test batch, drawn with matplotlib |
| `src/realtime.py` | Live window, confidence 0.8 |
| `pretrained/4426_model.pt` | His trained weights for exactly these 3 signs |
| `data/train`, `data/test` | 100 + 15 labeled photos |
