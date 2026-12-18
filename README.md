# Age & Gender Detector

A web app that finds every face in a photo and estimates each person's age and gender. One model predicts both, using a MobileNetV2 network fine-tuned on the UTKFace dataset.

![The app's start page](docs/screenshot.png)

## Results

Measured on 3,557 test photos that were not used for training or for choosing when to stop.

| Metric | Model | Baseline* |
|---|---|---|
| Age: mean absolute error | **7.64 years** | 15.38 years |
| Age: within 5 years | 47.9% | – |
| Gender: accuracy | **86.5%** | 52.3% |
| Gender: ROC-AUC | 0.941 | – |

\* Always guessing the average training age and the most common gender.

Accuracy varies by age group:

| Age | Test photos | Age error (years) | Gender accuracy |
|---|---|---|---|
| 0–5 | 355 | 3.6 | 61.4% |
| 6–12 | 157 | 7.0 | 82.2% |
| 13–18 | 162 | 7.5 | 83.3% |
| 19–25 | 472 | 5.0 | 89.6% |
| 26–35 | 1,121 | 6.2 | 89.2% |
| 36–45 | 448 | 8.1 | 91.7% |
| 46–60 | 482 | 10.5 | 92.7% |
| 61–75 | 232 | 13.8 | 89.7% |
| 76+ | 128 | 18.1 | 82.8% |

## Run the app

You need Python 3.10. The trained model (`model.h5`) is included.

```
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 and upload a photo or use your camera.

## How it works

1. **Find faces.** OpenCV's Haar cascade detector locates each face.
2. **Crop to match the training data.** Each face is framed the way UTKFace frames its photos.
3. **Predict.** The model takes a 128×128 colour image and returns an age and a gender probability.

### Training

- **Data:** 23,708 photos, split 70/15/15 into training, validation and test sets, with the same mix of ages and genders in each.
- **Stage 1:** MobileNetV2, pretrained on ImageNet, stays frozen while the new age and gender layers train on its output. That output is computed once (2–3 minutes on a laptop CPU) and saved, so training the layers themselves takes under a minute.
- **Stage 2:** the last 20 MobileNetV2 layers are fine-tuned at a low learning rate. In the final run this cut test age error from 8.01 to 7.64 years.
- **Losses:** Huber loss for age and binary cross-entropy for gender, scaled so that neither dominates. Less common age groups get more weight.

### Two problems worth knowing about

- **Unshuffled validation data.** The files are sorted by name, and names start with the person's age. Keras' `validation_split` takes the last 20% without shuffling, so the model was being validated on ages it had barely trained on. A shuffled, stratified split fixed this.
- **Face framing.** Adding a 20% margin around detected faces cut gender accuracy to 63% on a sample of about 1,400 test faces. Matching UTKFace's framing brought it back to 85%.

## Retrain the model

1. Download the aligned and cropped version of [UTKFace](https://susanqq.github.io/UTKFace/) and put the photos in a `UTKFace` folder in this project.
2. Run `AGE AND GENDER DETECTION.ipynb` from top to bottom. It takes roughly 12 to 20 minutes on a 4-core laptop CPU and replaces `model.h5`.

## Limitations

- Age estimates get less accurate after about 45, and gender predictions for children under 6 are unreliable.
- The face detector can miss faces that are tilted, side-on or partly covered.
- UTKFace labels gender as only male or female, so the model cannot represent everyone.
- Results have not been compared across ethnic groups, and everyday photos may score lower than the test set.
- This is a learning project. It should not be used for age verification or decisions about people.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `style.css`, `.streamlit/config.toml` | Page styling and theme |
| `AGE AND GENDER DETECTION.ipynb` | Training and evaluation |
| `model.h5` | Trained model |

## Dataset credit

[UTKFace](https://susanqq.github.io/UTKFace/) is provided for non-commercial research use. Its photos are not included in this repository.
