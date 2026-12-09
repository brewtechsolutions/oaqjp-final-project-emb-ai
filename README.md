# Final project - Emotion Detection with the IBM Watson NLP EmotionPredict service

This repository is the **Final project** for the IBM "AI Application Development"
course. It detects the emotions contained in a piece of text and serves the
result through a small Flask web application.

## What the project does

- `EmotionDetection/emotion_detection.py` sends the text to the `EmotionPredict`
  endpoint of the IBM Watson NLP lab service with a plain REST request. The text
  travels as `raw_document` and the required model id is sent in the
  `grpc-metadata-mm-model-id` header. The function returns the five emotion
  scores - `anger`, `disgust`, `fear`, `joy`, `sadness` - together with the name
  of the `dominant_emotion`.
- `server.py` is a Flask application. The root route renders `index.html` and the
  `/emotionDetector` endpoint answers the request of the browser script with the
  five emotion scores and the dominant emotion. An empty input is reported with
  `Invalid text! Please try again!`. The server also runs `pylint` on its own
  source file and reports the resulting score.
- `EmotionDetection/test_emotion_detection.py` contains the unit tests for the
  emotion detection function.

## Project layout

```
README.md
EmotionDetection/__init__.py
EmotionDetection/emotion_detection.py
EmotionDetection/test_emotion_detection.py
server.py
templates/index.html
static/mywebscript.js
```

## How to run

Create a virtual environment and install the dependencies:

```bash
python3 -m venv venv
venv/bin/pip install requests flask pylint
```

Run the unit tests:

```bash
venv/bin/python -m unittest EmotionDetection.test_emotion_detection -v
```

Run the web application and open http://127.0.0.1:8765 in a browser:

```bash
venv/bin/python server.py
```

Run the static code analysis:

```bash
venv/bin/pylint server.py EmotionDetection/emotion_detection.py
```

Both files are rated **10.00/10** by `pylint`.

## Note on the offline fallback

The `EmotionPredict` lab endpoint is only reachable from inside the IBM lab
network, so the request cannot be completed from an ordinary machine. The module
therefore keeps a small documented offline fallback: when the request cannot be
completed the text is scored with a built-in lexicon that returns the same
dictionary shape (the five emotion scores as floats between 0 and 1 plus
`dominant_emotion`). The service call stays the primary path and is used as
soon as the endpoint can be reached.
