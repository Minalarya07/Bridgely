# asl_live — offline ASL word recognition (Sprint A)

Loads the pre-trained 250-word `Transformer_Model_ASL` and runs it on landmark
sequences. **No training happens here.**

## Files

| File | Purpose |
| --- | --- |
| `config.py` | Paths to the read-only reference files, plus camera/FPS settings for the later webcam stage. |
| `labels.py` | Reads `sign_to_prediction_index_map.json` out of `samples.zip` and gives index <-> word lookups. |
| `model_def.py` | The notebook architecture: `Preprocess`, `SmartMasking`, `ECA`, `LateDropout`, `CausalDWConv1D`, attention, `Conv1DBlock`, `TransformerBlock`, `SignLanguageTransformer`. |
| `predict.py` | Public API: `predict_sequence(raw)` -> 250 probabilities, `top_k(probs, k)`. |
| `test_golden.py` | Runs the 60 sample parquet files and prints top-1 / top-5 accuracy. |

## Input contract

`predict_sequence` takes one raw sequence:

```
float32 numpy array, shape [T, 543, 3]
landmark order: face 0-467, left_hand 468-488, pose 489-521, right_hand 522-542
missing landmark = NaN
```

Everything else (frame filtering, normalisation, padding, label lookup) is
handled inside the package.

## Run the golden test

From the project root, using the Python 3.11 environment:

```powershell
.\.venv311\Scripts\python.exe -m asl_live.test_golden
.\.venv311\Scripts\python.exe -m asl_live.test_golden --limit 5
```

Expected result on the provided samples: top-1 ~0.95, top-5 1.00. These files
come from the training set, so this checks the plumbing, not webcam accuracy.

## Pipeline, step by step (viva notes)

1. **Read parquet** -> `[T, 543, 3]`, rows placed by `frame` and
   `type` offset + `landmark_index`.
2. **Drop frames** where every selected landmark is NaN.
3. **`Preprocess`**
   - centre on face landmark 17, fall back to 0.5 if missing,
   - keep the 118 selected nodes (lips, both hands, nose, both eyes),
   - divide by the NaN-std over time and nodes,
   - truncate to 384 frames, keep only x and y,
   - append velocity and acceleration (zero-padded at the end),
   - replace remaining NaNs with 0.
4. **Pad** the sequence to 384 frames with `PAD = -100`.
5. **Model**: `Dense` stem -> 3x `Conv1DBlock` -> `TransformerBlock` -> 3x
   `Conv1DBlock` -> `TransformerBlock` -> `Dense(384)` -> global average pool
   -> `Dense(250)`.
6. **Softmax** -> top-5 words.

`SmartMasking` uses `-100` rows to build a mask so padding does not affect the
attention or the average pooling.

## Why the label order is safe

The notebook built labels with `sorted(train_df["sign"].unique())`. The provided
`sign_to_prediction_index_map.json` already stores its keys in that same sorted
order (`TV` = 0 ... `zipper` = 249), so both orders agree.
