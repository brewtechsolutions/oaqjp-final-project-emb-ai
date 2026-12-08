"""Version 3 of the Flask server - static code analysis of the server itself.

Version 2 handled a blank input.  Version 3 keeps that behaviour and adds a
static analysis step: the server runs pylint on its own source file through
``subprocess`` and reports the resulting score.
"""

import re
import subprocess
import sys
from functools import lru_cache

from flask import Flask, render_template_string, request

from EmotionDetection.emotion_detection import emotion_detector

app = Flask(__name__)

INVALID_TEXT = 'Invalid text! Please try again!'

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <title>Emotion Detection - Final project</title>
</head>
<body>
    <h1>Emotion Detection</h1>
    <form method="POST" action="/">
        <label for="text">Text to analyse</label>
        <input type="text" id="text" name="text" value="{{ text }}">
        <button type="submit">Detect emotion</button>
    </form>
    <h2>Result</h2>
    <p id="result">{{ result }}</p>
    <h2>Static code analysis</h2>
    <p id="analysis">pylint score: {{ score }}</p>
</body>
</html>
"""


@lru_cache(maxsize=1)
def static_analysis():
    """Run pylint on this server file and return its report and score.

    :return: a tuple with the pylint report and the score it assigned.
    """
    completed = subprocess.run(
        [sys.executable, '-m', 'pylint', __file__],
        capture_output=True,
        text=True,
        check=False)
    analysis_report = completed.stdout
    match = re.search(r'rated at ([0-9.]+)/10', analysis_report)
    analysis_score = match.group(1) if match else 'unavailable'
    return analysis_report, analysis_score


@app.route('/', methods=['GET', 'POST'])
def index():
    """Render the form and show the emotion detected in the submitted text.

    :return: the rendered HTML page.
    """
    text = request.form.get('text', '')
    if not text.strip():
        result = INVALID_TEXT
    else:
        detected = emotion_detector(text)
        if isinstance(detected, dict):
            result = ', '.join(
                f'{name}: {value}' for name, value in detected.items())
        else:
            result = detected
    report, score = static_analysis()
    print(report)
    return render_template_string(PAGE, text=text, result=result, score=score)


if __name__ == '__main__':
    pylint_report, pylint_score = static_analysis()
    print(pylint_report)
    print(f'pylint score for {__file__}: {pylint_score}/10')
    app.run(host='127.0.0.1', port=8765)
