# edge-ai-demo

[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/inference-ONNX%20Runtime-orange.svg)](https://onnxruntime.ai/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Reference implementation of an **on-device (edge) AI classification pipeline for UAVs/drones**, sized for a Raspberry Pi–class board. No cloud, no constant link required — capture, classify and decide right on the aircraft.

---

## 🇷🇺 Русский

### Что это
Референс-пайплайн **бортовой ИИ-классификации объектов для БПЛА** на устройстве класса Raspberry Pi. Кадр захватывается камерой (или подаётся файлом/видео для теста), проходит препроцессинг, классифицируется ONNX-моделью, после чего простая логика автономного решения выбирает действие (лог / алерт / игнор) — **всё на борту, без облака и без устойчивой связи**.

Это учебный/демонстрационный каркас: архитектура и код реальные, но **готовая модель в комплект не входит** — её нужно скачать отдельно (см. ниже). Никаких «зашитых» результатов или фейковых весов здесь нет.

### Архитектура

```
  ┌─────────┐   ┌────────────┐   ┌──────────────────┐   ┌──────────────┐   ┌────────────────────┐
  │ capture │ → │ preprocess │ → │ inference        │ → │ classify     │ → │ autonomous decision│
  │ camera/ │   │ resize,    │   │ (ONNX Runtime)   │   │ argmax +     │   │ rules: class +     │
  │ image/  │   │ normalize, │   │ CPU on Pi-class  │   │ softmax →    │   │ confidence →       │
  │ video   │   │ NCHW       │   │ device           │   │ {label,conf} │   │ LOG/ALERT/IGNORE   │
  └─────────┘   └────────────┘   └──────────────────┘   └──────────────┘   └────────────────────┘
```

- **capture** — `opencv-python`: камера, отдельное изображение или видеофайл.
- **preprocess** — ресайз под вход модели, нормализация, перестановка осей в `NCHW`.
- **inference** — `onnxruntime` на CPU (подходит для Raspberry Pi 4/5, Jetson Nano и т.п.).
- **classify** — softmax + argmax по выходному вектору, сопоставление с `labels.txt`.
- **autonomous decision** — чистый модуль правил (`decision.py`): класс + уверенность → действие.

### Гражданские применения
То же ядро (ИИ-классификация на edge + автономные решения на борту) применимо к гражданским задачам:
- **Инспекция инфраструктуры** дронами — ЛЭП, вышки, мосты, кровли, солнечные и ветроэлектростанции.
- **Поиск пропавших людей** — детекция человека в лесу/поле (в связке с тепловизором).
- **Мониторинг лесов** — раннее обнаружение очагов возгорания и незаконных рубок.
- **Агромониторинг** — состояние посевов, контроль скота.
- **Обнаружение утечек** на гражданских ЛЭП и трубопроводах (тепловые/визуальные аномалии).

Преимущество edge: решения принимаются **на борту**, без облака и без устойчивой связи — важно для удалённых объектов и зон без покрытия.

### Как запустить
```bash
# 1. Зависимости
pip install -r requirements.txt

# 2. Скачать ONNX-модель классификации (пример — MobileNet v2 из ONNX Model Zoo)
#    https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet
mkdir -p models
# скачайте mobilenetv2-12.onnx в models/ и пропишите путь в config.yaml

# 3. Тест без камеры — на одном изображении
python -m src.pipeline --image sample/test.jpg --config config.yaml

# 4. Видеофайл
python -m src.pipeline --video clip.mp4 --config config.yaml

# 5. Живая камера (Raspberry Pi / USB)
python -m src.pipeline --camera 0 --config config.yaml
```

### Ограничения и дисклеймер
- Это **референс-каркас**, а не готовый продукт. Модель, набор классов и пороги нужно настраивать под задачу.
- В комплект **не входят веса** — скачайте публичную модель сами.
- Точность зависит от выбранной модели и условий съёмки; гражданские применения описаны как **возможности технологии**, без обещаний результата.
- Применение БПЛА — **в строгом соответствии с законодательством РФ** и при наличии необходимых разрешительных документов.

---

## 🇬🇧 English

### What it is
A reference pipeline for **on-board AI object classification on UAVs/drones**, sized for a Raspberry Pi–class device. A frame is captured from a camera (or fed from a file/video for testing), preprocessed, classified by an ONNX model, and a small autonomous-decision module picks an action (log / alert / ignore) — **all on the edge, no cloud and no reliable link required**.

This is a demonstration scaffold: the architecture and code are real, but **no model ships with it** — download one separately (see below). There are no hardcoded results or fake weights here.

### Architecture

```
  capture (camera/image/video) → preprocess (resize, normalize, NCHW)
    → inference (ONNX Runtime, CPU on Pi-class device)
    → classify (softmax + argmax → {label, confidence})
    → autonomous decision (rules: class + confidence → LOG / ALERT / IGNORE)
```

- **capture** — `opencv-python`: camera, a single image, or a video file.
- **preprocess** — resize to the model input, normalize, transpose to `NCHW`.
- **inference** — `onnxruntime` on CPU (fits Raspberry Pi 4/5, Jetson Nano, etc.).
- **classify** — softmax + argmax over the output vector, mapped against `labels.txt`.
- **autonomous decision** — a pure rules module (`decision.py`): class + confidence → action.

### Civilian applications
The same core (edge AI classification + on-board autonomous decisions) applies to civilian work:
- **Infrastructure inspection** by drones — power lines, towers, bridges, roofs, solar and wind farms.
- **Search for missing people** — human detection over forest/field (paired with a thermal camera).
- **Forest monitoring** — early detection of fire seeds and illegal logging.
- **Agriculture monitoring** — crop condition, livestock tracking.
- **Leak detection** on civilian power lines and pipelines (thermal/visual anomalies).

Edge advantage: decisions are made **on board**, with no cloud and no stable connectivity — essential for remote sites and areas with no coverage.

### How to run
```bash
# 1. Dependencies
pip install -r requirements.txt

# 2. Download an ONNX classification model (example: MobileNet v2 from the ONNX Model Zoo)
#    https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet
mkdir -p models
# put mobilenetv2-12.onnx into models/ and set the path in config.yaml

# 3. Test without a camera — on a single image
python -m src.pipeline --image sample/test.jpg --config config.yaml

# 4. Video file
python -m src.pipeline --video clip.mp4 --config config.yaml

# 5. Live camera (Raspberry Pi / USB)
python -m src.pipeline --camera 0 --config config.yaml
```

### Limitations & disclaimer
- This is a **reference scaffold**, not a finished product. The model, class set and thresholds must be tuned to your task.
- **No weights are bundled** — download a public model yourself.
- Accuracy depends on the chosen model and capture conditions; civilian applications are described as **technology capabilities**, with no guarantee of outcome.
- UAV operation must comply with applicable law and require the proper permits and authorizations.

---

> Reference implementation inspired by VOLKODAV edge-AI — https://volkodav-system.ru
