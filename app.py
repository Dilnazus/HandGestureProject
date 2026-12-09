
import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from collections import deque

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Пути к файлам
MODEL_PATH = "models/hand_gesture_model_v3.keras"
CLASSES_PATH = "models/gesture_classes_v3.npy"
HAND_MODEL_PATH = "models/hand_landmarker.task"

# Длина последовательности кадров для V3
SEQUENCE_LENGTH = 30


# Названия жестов на русском языке
GESTURE_NAMES = {
    "D0X": "Нет жеста",
    "B0A": "Указание одним пальцем",
    "B0B": "Указание двумя пальцами",
    "G01": "Клик одним пальцем",
    "G02": "Клик двумя пальцами",
    "G03": "Движение вверх",
    "G04": "Движение вниз",
    "G05": "Движение влево",
    "G06": "Движение вправо",
    "G07": "Двойное раскрытие ладони",
    "G08": "Двойной клик одним пальцем",
    "G09": "Двойной клик двумя пальцами",
    "G10": "Увеличение масштаба",
    "G11": "Уменьшение масштаба",
}


# Настройки страницы
st.set_page_config(
    page_title="HandGesture AI",
    page_icon="AI",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# Стили интерфейса
st.markdown("""
<style>
    .stApp {
        background:
            radial-gradient(ellipse at 10% 0%, #18234b 0%, transparent 42%),
            radial-gradient(ellipse at 90% 10%, #241847 0%, transparent 38%),
            #090d1b;
        color: #eef2ff;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    h1, h2, h3, p, label {
        color: #eef2ff !important;
    }

    .hero {
        padding: 12px 0 28px 0;
    }

    .eyebrow {
        color: #70d9ff;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 3px;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    .hero-title {
        font-size: 48px;
        font-weight: 800;
        letter-spacing: -1.5px;
        line-height: 1.1;
        background: linear-gradient(
            100deg, #ffffff 15%, #86a9ff 55%, #c18aff 100%
        );
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-subtitle {
        color: #9ba9c8 !important;
        font-size: 16px;
        margin-top: 12px;
    }

    .metric-card {
        background: linear-gradient(
            135deg, rgba(29, 42, 77, 0.92),
            rgba(20, 25, 51, 0.92)
        );
        border: 1px solid rgba(133, 158, 255, 0.19);
        border-radius: 18px;
        padding: 22px 24px;
        min-height: 125px;
        box-shadow: 0 12px 35px rgba(0, 0, 0, 0.16);
    }

    .metric-label {
        color: #94a4c7;
        font-size: 13px;
        margin-bottom: 12px;
    }

    .metric-value {
        color: #f3f6ff;
        font-size: 29px;
        font-weight: 750;
    }

    .metric-note {
        color: #75d8d0;
        font-size: 11px;
        margin-top: 5px;
    }

    .section-title {
        font-size: 21px;
        font-weight: 700;
        color: #f0f3ff;
        margin-bottom: 5px;
    }

    .section-subtitle {
        font-size: 13px;
        color: #8999bb;
        margin-bottom: 18px;
    }

    .info-box {
        background: rgba(67, 100, 190, 0.14);
        border: 1px solid rgba(110, 145, 255, 0.22);
        border-radius: 13px;
        padding: 15px;
        color: #b9caff;
        font-size: 13px;
        line-height: 1.6;
        margin-top: 18px;
    }

    div[data-testid="stWebRtc"] {
        border: 1px solid rgba(125, 153, 255, 0.25);
        border-radius: 16px;
        overflow: hidden;
        background: #111a30;
    }

    div[data-testid="stButton"] button {
        background: linear-gradient(100deg, #536dfe, #9365f5);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 700;
    }

    div[data-testid="stButton"] button:hover {
        border: 1px solid #91a8ff;
        color: white;
    }

    hr {
        border-color: rgba(130, 153, 220, 0.16);
    }
</style>
""", unsafe_allow_html=True)


# Загружаем обученную модель и список классов
@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    classes = np.load(
        CLASSES_PATH,
        allow_pickle=True
    )

    return model, classes


# Шрифт с поддержкой русского языка
def load_russian_font(size):

    font_paths = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]

    for font_path in font_paths:

        if Path(font_path).exists():

            try:
                return ImageFont.truetype(font_path, size)

            except OSError:
                pass

    return ImageFont.load_default()


# Выводим название жеста и уверенность модели
def draw_result(image, title, confidence=None, y=18):

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    pil_image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_image)

    title_font = load_russian_font(25)
    detail_font = load_russian_font(17)

    title_box = draw.textbbox(
        (0, 0),
        title,
        font=title_font
    )

    title_width = title_box[2] - title_box[0]

    if confidence is not None:

        detail = f"Уверенность модели: {confidence:.1f}%"

        detail_box = draw.textbbox(
            (0, 0),
            detail,
            font=detail_font
        )

        box_width = max(
            title_width,
            detail_box[2] - detail_box[0]
        ) + 36

        box_height = 88

    else:

        detail = None
        box_width = title_width + 36
        box_height = 52

    box_width = min(
        box_width,
        image.shape[1] - 30
    )

    draw.rounded_rectangle(
        (15, y, 15 + box_width, y + box_height),
        radius=12,
        fill=(16, 24, 48),
        outline=(112, 145, 255),
        width=2
    )

    draw.text(
        (31, y + 9),
        title,
        font=title_font,
        fill=(240, 245, 255)
    )

    if detail:

        draw.text(
            (31, y + 49),
            detail,
            font=detail_font,
            fill=(112, 220, 208)
        )

    return cv2.cvtColor(
        np.array(pil_image),
        cv2.COLOR_RGB2BGR
    )


# Обработка видеопотока с камеры
class GestureProcessor(VideoProcessorBase):

    def __init__(self, model, classes):

        self.model = model
        self.classes = classes
        self.timestamp_ms = 0

        # V3 принимает последовательность из 30 кадров
        self.sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)

        base_options = python.BaseOptions(
            model_asset_path=HAND_MODEL_PATH
        )

        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1
        )

        self.landmarker = vision.HandLandmarker.create_from_options(
            options
        )

        self.connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17)
        ]

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_image
        )

        self.timestamp_ms += 33

        result = self.landmarker.detect_for_video(
            mp_image,
            self.timestamp_ms
        )

        height, width, _ = image.shape

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            features = []
            points = []

            # Получаем координаты 21 ключевой точки руки
            for landmark in hand:

                features.extend([
                    landmark.x,
                    landmark.y,
                    landmark.z
                ])

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))

            # Добавляем 63 признака текущего кадра в буфер
            self.sequence_buffer.append(features)

            if len(self.sequence_buffer) == SEQUENCE_LENGTH:

                # Формируем входной массив размером 1 x 30 x 63
                input_data = np.array(
                    [list(self.sequence_buffer)],
                    dtype=np.float32
                )

                prediction = self.model.predict(
                    input_data,
                    verbose=0
                )

                class_index = int(
                    np.argmax(prediction[0])
                )

                confidence = float(
                    prediction[0][class_index]
                )

                gesture_code = str(
                    self.classes[class_index]
                )

                gesture_name = GESTURE_NAMES.get(
                    gesture_code,
                    gesture_code
                )

                image = draw_result(
                    image,
                    gesture_name,
                    confidence * 100
                )

            else:

                # Показываем прогресс, пока собираются 30 кадров
                image = draw_result(
                    image,
                    f"Сбор кадров: {len(self.sequence_buffer)}/30"
                )

            # Рисуем соединения между ключевыми точками
            for start, end in self.connections:

                cv2.line(
                    image,
                    points[start],
                    points[end],
                    (220, 130, 255),
                    2,
                    cv2.LINE_AA
                )

            # Рисуем ключевые точки
            for x, y in points:

                cv2.circle(
                    image,
                    (x, y),
                    7,
                    (255, 190, 70),
                    -1,
                    cv2.LINE_AA
                )

                cv2.circle(
                    image,
                    (x, y),
                    9,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

        else:

            # Если рука пропала, начинаем собирать новую последовательность
            self.sequence_buffer.clear()

            image = draw_result(
                image,
                "Покажите руку"
            )

        return frame.from_ndarray(
            image,
            format="bgr24"
        )


# Проверяем наличие необходимых файлов
required_files = [
    MODEL_PATH,
    CLASSES_PATH,
    HAND_MODEL_PATH
]

missing_files = [
    file for file in required_files
    if not Path(file).exists()
]

if missing_files:

    st.error("Не найдены необходимые файлы:")

    for file in missing_files:
        st.write(file)

    st.stop()


# Загружаем модель
model, classes = load_model()


# Заголовок сайта
st.markdown("""
<div class="hero">
    <div class="eyebrow">COMPUTER VISION / DEEP LEARNING</div>
    <div class="hero-title">HandGesture AI</div>
    <div class="hero-subtitle">
        Интеллектуальная система распознавания жестов рук
        в режиме реального времени
    </div>
</div>
""", unsafe_allow_html=True)


# Карточки статистики
col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">GESTURE CLASSES</div>
        <div class="metric-value">14</div>
        <div class="metric-note">Классы жестов</div>
    </div>
    """, unsafe_allow_html=True)


with col2:

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">TEST ACCURACY</div>
        <div class="metric-value">72.49%</div>
        <div class="metric-note">Результат модели V3</div>
    </div>
    """, unsafe_allow_html=True)


with col3:

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">TECHNOLOGY</div>
        <div class="metric-value">AI + CV</div>
        <div class="metric-note">MediaPipe / TensorFlow</div>
    </div>
    """, unsafe_allow_html=True)


st.write("")
st.write("")


# Основная область распознавания
st.markdown("""
<div class="section-title">Распознавание жестов</div>
<div class="section-subtitle">
    Покажите одну руку в камеру. Название жеста и уверенность модели
    появятся прямо на видеопотоке.
</div>
""", unsafe_allow_html=True)


# Запускаем камеру
webrtc_streamer(
    key="gesture-recognition",
    video_processor_factory=lambda: GestureProcessor(
        model,
        classes
    ),
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)


st.markdown("""
<div class="info-box">
    Система отслеживает 21 ключевую точку руки. Для распознавания V3
    собирает последовательность из 30 кадров, каждый из которых содержит
    63 координатных признака. Затем модель определяет жест и показывает
    уверенность предсказания.
</div>
""", unsafe_allow_html=True)


# Нижняя часть сайта
st.divider()

st.markdown("""
<div class="section-title">О проекте</div>
<div class="info-box">
    HandGesture AI — учебный проект по компьютерному зрению.
    MediaPipe обнаруживает ключевые точки руки,
    а нейронная сеть TensorFlow классифицирует жест
    на основе полученных координат.
</div>

<div style="text-align:center; color:#687896; font-size:12px; padding-top:25px;">
    HANDGESTURE AI · COMPUTER VISION PROJECT · 2026
</div>
""", unsafe_allow_html=True)
