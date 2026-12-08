"""Unit tests for the emotion detection module."""

import unittest

from EmotionDetection.emotion_detection import emotion_detector

EMOTION_KEYS = ('anger', 'disgust', 'fear', 'joy', 'sadness')
INVALID_TEXT = 'Invalid text! Please try again!'


class TestEmotionDetector(unittest.TestCase):
    """Verify the emotion_detector function for the different kinds of input."""

    def test_joy_sentence(self):
        """A sentence about something new is detected as joy."""
        result = emotion_detector('I love this new technology.')
        self.assertIsInstance(result, dict)
        self.assertEqual(result['dominant_emotion'], 'joy')

    def test_happy_sentence(self):
        """A sentence about being happy is detected as joy."""
        result = emotion_detector('I am so happy I am doing this')
        self.assertIsInstance(result, dict)
        self.assertEqual(result['dominant_emotion'], 'joy')

    def test_anger_sentence(self):
        """A sentence about disliking something is detected as anger."""
        result = emotion_detector('I hate working long hours')
        self.assertIsInstance(result, dict)
        self.assertEqual(result['dominant_emotion'], 'anger')

    def test_result_contains_all_emotions(self):
        """The result holds the five emotion scores and the dominant emotion."""
        result = emotion_detector('I am so happy I am doing this')
        for key in EMOTION_KEYS:
            self.assertIn(key, result)
            self.assertIsInstance(result[key], float)
            self.assertGreaterEqual(result[key], 0.0)
            self.assertLessEqual(result[key], 1.0)
        self.assertIn('dominant_emotion', result)

    def test_dominant_emotion_is_the_highest_score(self):
        """The dominant emotion is the one with the highest score."""
        result = emotion_detector('I hate working long hours')
        highest = max(EMOTION_KEYS, key=lambda key: result[key])
        self.assertEqual(result['dominant_emotion'], highest)

    def test_blank_text_is_invalid(self):
        """An empty text is reported as invalid."""
        self.assertEqual(emotion_detector(''), INVALID_TEXT)

    def test_whitespace_text_is_invalid(self):
        """A text made of spaces only is reported as invalid."""
        self.assertEqual(emotion_detector('   '), INVALID_TEXT)


if __name__ == '__main__':
    unittest.main()
