"""Version 3 of the Flask server - static code analysis of the server itself.

Version 2 handled a blank input.  Version 3 keeps that behaviour and adds a
static analysis step: the server runs pylint on its own source file through
``subprocess`` and reports the resulting score.
"""

import re
import subprocess
import sys
from functools import lru_cache

from flask import Flask, render_template, request

from EmotionDetection.emotion_detection import emotion_detector

app = Flask(__name__)

INVALID_TEXT = "Invalid text! Please try again!"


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


@app.route("/emotionDetector")
def sent_analyzer():
    """Return the emotion scores and the dominant emotion of the given text.

    :return: the response for the browser script.
    """
    text_to_analyze = request.args.get('textToAnalyze')
    if not text_to_analyze or not text_to_analyze.strip():
        return INVALID_TEXT
    response = emotion_detector(text_to_analyze)
    if response['dominant_emotion'] is None:
        return INVALID_TEXT
    return (f"For the given statement, the system response is "
            f"'anger': {response['anger']}, 'disgust': {response['disgust']}, "
            f"'fear': {response['fear']}, 'joy': {response['joy']} and "
            f"'sadness': {response['sadness']}. The dominant emotion is "
            f"{response['dominant_emotion']}.")


@app.route("/")
def render_index_page():
    """Render the page that holds the form of the application.

    :return: the rendered index page.
    """
    analysis_report, analysis_score = static_analysis()
    print(analysis_report)
    print(f'pylint score for {__file__}: {analysis_score}/10')
    return render_template('index.html')


if __name__ == '__main__':
    pylint_report, pylint_score = static_analysis()
    print(pylint_report)
    print(f'pylint score for {__file__}: {pylint_score}/10')
    app.run(host='127.0.0.1', port=8765)
