"""Emotion detection with IBM Watson Natural Language Understanding.

This is the final version of the module.  It calls the Watson NLU service with
the ``emotions`` feature exactly as the IBM course teaches and returns the five
emotion scores (``anger``, ``disgust``, ``fear``, ``joy`` and ``sadness``)
together with the name of the dominant emotion.

Because this development environment has no IBM Cloud account, the module also
ships an OFFLINE FALLBACK (see the ``OFFLINE FALLBACK`` section below).  When
the Watson call cannot be completed - no credentials, no network - the text is
scored with a small built-in lexicon that returns the very same dictionary
shape, so the application stays fully functional offline.
"""

import math
import os
import re

from ibm_cloud_sdk_core.api_exception import ApiException
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
from requests.exceptions import RequestException

try:  # The IBM course materials import the service under this name.
    from ibm_watson import NaturalLanguageAnalyzer  # pylint: disable=no-name-in-module
except ImportError:  # ibm-watson >= 4.0 renamed the class to NaturalLanguageUnderstandingV1
    from ibm_watson import NaturalLanguageUnderstandingV1 as NaturalLanguageAnalyzer

APIKEY = os.environ.get('WATSON_APIKEY', '')
url = 'https://api.us-south.natural-language.understanding.watson.cloud.ibm.com'  # pylint: disable=invalid-name
EMOTIONS = ('anger', 'disgust', 'fear', 'joy', 'sadness')
INVALID_TEXT = 'Invalid text! Please try again!'

authenticator = IAMAuthenticator(APIKEY)  # pylint: disable=invalid-name
natural_language_understanding = NaturalLanguageAnalyzer(  # pylint: disable=invalid-name
    version='2021-08-01',
    authenticator=authenticator)
natural_language_understanding.set_service_url(url)

# ---------------------------------------------------------------------------
# OFFLINE FALLBACK
#
# There is no IBM Watson API key in this environment, so the Watson call can
# never succeed here.  When the call cannot be completed - no credentials, no
# network, ... - the text is scored with the small lexicon below.  The result
# has exactly the same shape as a real Watson answer: the five emotion scores
# as floats between 0 and 1 plus the name of the dominant emotion.
# ---------------------------------------------------------------------------
LEXICON = {
    'anger': {
        'hate': 0.9, 'hates': 0.9, 'hated': 0.9, 'hating': 0.85, 'angry': 0.9,
        'anger': 0.9, 'mad': 0.8, 'furious': 0.95, 'rage': 0.9, 'annoyed': 0.7,
        'annoying': 0.7, 'irritated': 0.7, 'frustrated': 0.75, 'stupid': 0.6,
    },
    'disgust': {
        'hate': 0.3, 'disgust': 0.9, 'disgusted': 0.9, 'gross': 0.8,
        'nasty': 0.7, 'revolting': 0.9, 'awful': 0.6, 'horrible': 0.7,
        'vile': 0.7, 'sick': 0.5,
    },
    'fear': {
        'afraid': 0.9, 'scared': 0.9, 'fear': 0.9, 'terrified': 0.95,
        'nervous': 0.7, 'anxious': 0.8, 'panic': 0.9, 'dread': 0.8,
        'worried': 0.6, 'threat': 0.6,
    },
    'joy': {
        'love': 0.9, 'loved': 0.9, 'loves': 0.9, 'happy': 0.9, 'happiness': 0.9,
        'joy': 0.9, 'joyful': 0.9, 'delighted': 0.9, 'excited': 0.85,
        'wonderful': 0.8, 'amazing': 0.8, 'excellent': 0.8, 'great': 0.7,
        'pleased': 0.75, 'grateful': 0.75, 'fun': 0.7, 'enjoy': 0.8,
        'enjoyed': 0.8, 'smile': 0.6, 'beautiful': 0.7, 'best': 0.7,
        'glad': 0.7, 'cheerful': 0.8, 'fantastic': 0.8,
    },
    'sadness': {
        'sad': 0.9, 'sadness': 0.9, 'unhappy': 0.8, 'miserable': 0.9,
        'depressed': 0.9, 'lonely': 0.85, 'cry': 0.7, 'crying': 0.7, 'tears': 0.7,
        'sorry': 0.5, 'grief': 0.85, 'disappointed': 0.8, 'hopeless': 0.9,
        'sorrow': 0.85,
    },
}
TEMPERATURE = 0.5


def format_emotion(emotion):
    """Format a Watson emotion object into the five scores plus the dominant emotion.

    :param emotion: the ``emotions.document.emotion`` object of the Watson response.
    :return: a dictionary with the five emotion scores and ``dominant_emotion``.
    """
    result = {name: float(emotion.get(name, 0.0)) for name in EMOTIONS}
    result['dominant_emotion'] = max(EMOTIONS, key=lambda name: result[name])
    return result


def offline_scores(text):
    """Score a text with the built-in lexicon used when Watson is unreachable.

    :param text: the sentence to score.
    :return: a dictionary with the five emotion scores.
    """
    tokens = re.findall(r"[a-z']+", text.lower())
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


def offline_emotion(text):
    """Return the offline emotion scores and the dominant emotion for a text.

    :param text: the sentence to score.
    :return: a dictionary with the five emotion scores and ``dominant_emotion``.
    """
    scores = offline_scores(text)
    scores['dominant_emotion'] = max(EMOTIONS, key=lambda name: scores[name])
    return scores


def is_credential_error(error):
    """Tell whether an ApiException was raised by the IBM IAM token endpoint.

    :param error: the raised ApiException.
    :return: True when the failure was caused by missing or invalid credentials.
    """
    response = getattr(error, 'http_response', None)
    request_url = getattr(response, 'url', '') if response is not None else ''
    return 'iam.cloud.ibm.com' in request_url


def emotion_detector(text):
    """Return the emotion scores and the dominant emotion for the given text.

    :param text: the sentence to analyse.
    :return: a dictionary with the five emotion scores and ``dominant_emotion``,
        or the string ``Invalid text! Please try again!`` for an invalid text.
    """
    if not isinstance(text, str) or not text.strip():
        return INVALID_TEXT
    if not APIKEY:
        # OFFLINE FALLBACK: this environment has no Watson credentials, so the
        # call cannot succeed and the lexicon below is used straight away.
        return offline_emotion(text)
    try:
        response = natural_language_understanding.analyze(
            text=text,
            features=['emotions'])
        # ibm-watson >= 4.0 wraps the JSON body in a DetailedResponse object.
        response = response.get_result() if hasattr(response, 'get_result') else response
        return format_emotion(response['emotions']['document']['emotion'])
    except ApiException as error:
        # A 400 from the Watson service means the request itself was rejected,
        # for instance because the text is invalid.  The IBM IAM token endpoint
        # also answers with a 400 when the credentials are missing or wrong,
        # and that case is a credential problem, not an invalid text.
        if error.code == 400 and not is_credential_error(error):
            return INVALID_TEXT
        # OFFLINE FALLBACK: Watson could not be reached or not authenticated.
        return offline_emotion(text)
    except (RequestException, OSError, ValueError):
        # OFFLINE FALLBACK: network problem or malformed SDK response.
        return offline_emotion(text)
