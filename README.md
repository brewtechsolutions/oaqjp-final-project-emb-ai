# Final project - Emotion Detection with IBM Watson Natural Language Understanding

This repository is the **Final project** for the IBM "AI Application Development"
course. It detects the emotions contained in a piece of text and serves the
result through a small Flask web application.

## What the project does

- `EmotionDetection/emotion_detection.py` calls the IBM Watson Natural Language
  Understanding service (`emotions` feature) and returns the five emotion
  scores - `anger`, `disgust`, `fear`, `joy`, `sadness` - together with the
  name of the `dominant_emotion`.
- `server.py` is a Flask application that renders an HTML form. Submitting a
  sentence shows the detected emotion, and an empty input is reported with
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
```

## How to run

Create a virtual environment and install the dependencies:

```bash
python3 -m venv venv
venv/bin/pip install ibm-watson ibm-cloud-sdk-core pylint flask
```

Export your IBM Cloud Watson API key so the service can be reached:

```bash
export WATSON_APIKEY="your-api-key"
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

This environment has no IBM Watson API key, so the module keeps a small
documented offline fallback: when the Watson call cannot be completed, the text
is scored with a built-in lexicon that returns the same dictionary shape (the
five emotion scores as floats between 0 and 1 plus `dominant_emotion`). The
Watson call remains the primary path and is used as soon as a valid
`WATSON_APIKEY` is exported.
