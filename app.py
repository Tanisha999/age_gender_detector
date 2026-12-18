
import base64
import io
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from keras.models import load_model
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.h5"
IMG_SIZE = 128          # input size the model was trained on
CAMERA_WIDTH = 480      # camera preview width in pixels; the height follows automatically
MAX_SIDE = 1280         # large photos are shrunk to this before face detection

# How far to extend the detector's box on each side (left, top, right, bottom), as a fraction of
# its size; negative = trim. Measured on UTKFace validation images so crops are framed like the
# training data. The model is very sensitive to this: a 20% margin drops gender accuracy to ~63%.
FACE_MARGINS = (-0.02, -0.10, -0.014, 0.066)

ACCENT = "#F2B632"   # marigold: face boxes and highlights
INK = "#10322C"      # deep green: header and text

st.set_page_config(page_title="Age & Gender Detector", page_icon="🙂", layout="wide")

st.html(BASE_DIR / "style.css")   # all page styling lives in style.css


@st.cache_resource(show_spinner="Loading model…")
def get_model():
    return load_model(MODEL_PATH, compile=False)


@st.cache_resource
def get_face_detector():
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def read_image(file):
    """Open an upload as RGB, honouring the phone's rotation tag, at a sensible size."""
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def find_faces(img):
    """Return face boxes (left, top, right, bottom), framed like UTKFace, ordered left to right."""
    gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    min_side = max(40, min(img.size) // 15)
    found = get_face_detector().detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=6, minSize=(min_side, min_side)
    )
    boxes = []
    for x, y, w, h in found:
        ml, mt, mr, mb = FACE_MARGINS
        boxes.append((max(0, int(x - ml * w)), max(0, int(y - mt * h)),
                      min(img.width, int(x + w + mr * w)), min(img.height, int(y + h + mb * h))))
    return sorted(boxes)


def predict(crops):
    """Predict all faces in one batch. The model rescales pixels itself, so send raw 0-255."""
    batch = np.stack([np.asarray(c.resize((IMG_SIZE, IMG_SIZE)), dtype=np.uint8) for c in crops])
    p_female, ages = get_model().predict(batch, verbose=0)
    results = []
    for p, age in zip(p_female.ravel(), ages.ravel()):
        p = float(p)
        results.append({
            "gender": "Female" if p >= 0.5 else "Male",
            "confidence": max(p, 1 - p),
            "age": max(0, round(float(age))),
        })
    return results


def draw_boxes(img, boxes):
    out = img.copy()
    draw = ImageDraw.Draw(out)
    width = max(3, min(img.size) // 130)
    font = ImageFont.load_default(size=max(18, min(img.size) // 18))
    for n, (left, top, right, bottom) in enumerate(boxes, 1):
        draw.rectangle((left, top, right, bottom), outline=ACCENT, width=width)
        text_box = draw.textbbox((left + width * 2, top + width * 2), str(n), font=font)
        pad = width * 2
        draw.rectangle((left, top, text_box[2] + pad, text_box[3] + pad), fill=ACCENT)
        draw.text((left + pad, top + pad), str(n), fill=INK, font=font)
    return out


def result_card(title, crop, r):
    thumb = io.BytesIO()
    crop.resize((232, 232)).save(thumb, "JPEG", quality=88)
    src = base64.b64encode(thumb.getvalue()).decode()
    pct = min(99, round(r["confidence"] * 100))   # never claim 100%
    st.html(f"""
    <div class="card">
      <img src="data:image/jpeg;base64,{src}" alt="{title}">
      <div class="body">
        <div class="note">{title}</div>
        <div class="top"><span class="age">{r['age']}</span><span class="note">years old</span></div>
        <div class="gender-row"><span class="gender">{r['gender']}</span> <span class="note">{pct}% confident</span></div>
        <div class="bar"><div style="width:{pct}%"></div></div>
      </div>
    </div>""")


# ---------------------------------------------------------------- page
st.html("""
<div class="hero">
  <div>
    <h1>How old do<br>you look?</h1>
    <p>Add a photo to see the estimated age and gender of every face in it.</p>
  </div>
</div>""")

if not MODEL_PATH.exists():
    st.error("`model.h5` was not found next to this app. Run the notebook to the last cell to create it.")
    st.stop()

with st.container(key="panel"):
    pick, option = st.columns([3, 2], vertical_alignment="center")
    source = pick.radio("Photo source", ["Upload a photo", "Use camera"],
                        horizontal=True, label_visibility="collapsed")
    detect = option.toggle("Find faces automatically", value=True,
                           help="Turn this off if your photo is already cropped to one face.")
    if source == "Upload a photo":
        file = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png", "webp"],
                                label_visibility="collapsed")
    else:
        with st.container(horizontal_alignment="center"):
            file = st.camera_input("Take a photo", label_visibility="collapsed", width=CAMERA_WIDTH)

if file is None:
    st.html("""
    <div class="tips">
      <div><b>Face the camera</b><span>Side views and tilted heads are easy for the face finder to miss.</span></div>
      <div><b>Use even light</b><span>Strong shadows and filters throw off the age estimate.</span></div>
      <div><b>Groups are fine</b> <span>Each face gets its own number and its own result.</span></div>
    </div>""")
else:
    try:
        image = read_image(file)
    except (UnidentifiedImageError, OSError):
        st.error("That file couldn't be read as an image. Please try a JPG or PNG.")
        st.stop()

    with st.spinner("Looking for faces…"):
        boxes = find_faces(image) if detect else []
        crops = [image.crop(b) for b in boxes] or [image]
        results = predict(crops)

    left, right = st.columns([3, 2], gap="medium")
    with left:
        st.image(draw_boxes(image, boxes), width="stretch")
    with right:
        if detect and not boxes:
            st.warning("No face was found, so the whole photo was used. The result may be unreliable.")
        for n, (crop, r) in enumerate(zip(crops, results), 1):
            result_card(f"Face {n}" if boxes else "Whole photo", crop, r)
