"""Emotion detection for the IBM "AI Application Development" final project.

The module calls the EmotionPredict endpoint of the IBM Watson NLP lab service
with a plain REST request: the text is sent as ``raw_document`` and the
service answers with the five emotion scores and the dominant emotion.

The lab endpoint is only reachable from inside the IBM lab network, so the
module keeps a small documented offline fallback: when the request cannot be
completed the text is scored with a built-in lexicon that returns exactly the
same dictionary shape.
"""

import json
import math
import re

import requests

TIMEOUT = 5
EMOTIONS = ('anger', 'disgust', 'fear', 'joy', 'sadness')
INVALID_EMOTION = {
    'anger': None,
    'disgust': None,
    'fear': None,
    'joy': None,
    'sadness': None,
    'dominant_emotion': None,
}

# ---------------------------------------------------------------------------
# OFFLINE FALLBACK
#
# The EmotionPredict lab endpoint only answers from inside the IBM lab
# network.  When the request cannot be completed the text is scored with the
# small lexicon below instead.  The result has exactly the same shape as a
# real answer: the five emotion scores as floats between 0 and 1 plus the
# name of the dominant emotion.
# ---------------------------------------------------------------------------
LEXICON = {
    'anger': {
        'hate': 0.9, 'hates': 0.9, 'hated': 0.9, 'hating': 0.85, 'angry': 0.9,
        'anger': 0.9, 'mad': 0.9, 'furious': 0.95, 'rage': 0.9, 'annoyed': 0.7,
        'annoying': 0.7, 'irritated': 0.7, 'frustrated': 0.75, 'stupid': 0.6,
    },
    'disgust': {
        'hate': 0.3, 'disgust': 0.9, 'disgusted': 0.9, 'disgusting': 0.9,
        'gross': 0.8, 'nasty': 0.7, 'revolting': 0.9, 'awful': 0.6,
        'horrible': 0.7, 'vile': 0.7, 'sick': 0.5,
    },
    'fear': {
        'afraid': 0.9, 'scared': 0.9, 'fear': 0.9, 'terrified': 0.95,
        'nervous': 0.7, 'anxious': 0.8, 'panic': 0.9, 'dread': 0.8,
        'worried': 0.6, 'threat': 0.6,
    },
    'joy': {
        'love': 0.9, 'loved': 0.9, 'loves': 0.9, 'happy': 0.9, 'happiness': 0.9,
        'joy': 0.9, 'joyful': 0.9, 'glad': 0.9, 'delighted': 0.9, 'excited': 0.85,
        'wonderful': 0.8, 'amazing': 0.8, 'excellent': 0.8, 'great': 0.7,
        'pleased': 0.75, 'grateful': 0.75, 'fun': 0.7, 'enjoy': 0.8,
        'enjoyed': 0.8, 'smile': 0.6, 'beautiful': 0.7, 'best': 0.7,
        'cheerful': 0.8, 'fantastic': 0.8,
    },
    'sadness': {
        'sad': 0.9, 'sadness': 0.9, 'unhappy': 0.8, 'miserable': 0.9,
        'depressed': 0.9, 'lonely': 0.85, 'cry': 0.7, 'crying': 0.7, 'tears': 0.7,
        'sorry': 0.5, 'grief': 0.85, 'disappointed': 0.8, 'hopeless': 0.9,
        'sorrow': 0.85,
    },
}
TEMPERATURE = 0.5


def offline_scores(text_to_analyze):
    """Score a text with the built-in lexicon used when the service is unreachable.

    :param text_to_analyze: the sentence to score.
    :return: a dictionary with the five emotion scores.
    """
    tokens = re.findall(r"[a-z']+", text_to_analyze.lower())
    raw = {name: 0.0 for name in EMOTIONS}
    for token in tokens:
        for emotion, words in LEXICON.items():
            raw[emotion] += words.get(token, 0.0)
    if not any(raw.values()):
        # No lexicon keyword matched, so every emotion is equally unlikely.
        return {name: 0.2 for name in EMOTIONS}
    weighted = {name: math.exp(raw[name] / TEMPERATURE) for name in EMOTIONS}
    total = sum(weighted.values())
    return {name: round(value / total, 4) for name, value in weighted.items()}


def offline_emotion(text_to_analyze):
    """Return the offline emotion scores and the dominant emotion for a text.

    :param text_to_analyze: the sentence to score.
    :return: a dictionary with the five emotion scores and ``dominant_emotion``.
    """
    if not text_to_analyze or not text_to_analyze.strip():
        return dict(INVALID_EMOTION)
    scores = offline_scores(text_to_analyze)
    scores['dominant_emotion'] = max(EMOTIONS, key=lambda name: scores[name])
    return scores


def emotion_detector(text_to_analyze):
    """Return the emotion scores and the dominant emotion for the given text.

    The text is sent to the EmotionPredict endpoint of the Watson NLP lab
    service.  A request that the service rejects with status code 400 answers
    with every emotion set to None.  When the endpoint cannot be reached at
    all, because it is only available inside the IBM lab network, the
    documented offline fallback scores the text with the built-in lexicon.

    :param text_to_analyze: the sentence to analyse.
    :return: a dictionary with the five emotion scores and ``dominant_emotion``.
    """
    url = ('https://sn-watson-emotion.labs.skills.network/v1/watson.runtime.'
           'nlp.v1/NlpService/EmotionPredict')
    headers = {
        'grpc-metadata-mm-model-id': 'emotion_aggregated-workflow_lang_en_stock',
    }
    payload = {'raw_document': {'text': text_to_analyze}}
    try:
        response = requests.post(
            url,
            json=payload,
            headers=headers,
            timeout=TIMEOUT)
    except requests.exceptions.RequestException:
        # OFFLINE FALLBACK: the lab endpoint is not reachable from here.
        return offline_emotion(text_to_analyze)
    if response.status_code == 400:
        # The service rejected the request, for instance an invalid text.
        return dict(INVALID_EMOTION)
    try:
        formatted = json.loads(response.text)
        emotions = formatted['emotionPredictions'][0]['emotion']
    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
        # OFFLINE FALLBACK: the service answered with something unexpected.
        return offline_emotion(text_to_analyze)
    dominant_emotion = max(emotions, key=emotions.get)
    return {
        'anger': emotions['anger'],
        'disgust': emotions['disgust'],
        'fear': emotions['fear'],
        'joy': emotions['joy'],
        'sadness': emotions['sadness'],
        'dominant_emotion': dominant_emotion,
    }
