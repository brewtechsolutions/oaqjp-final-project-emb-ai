"""Unit tests for the emotion detection module."""

import unittest

from EmotionDetection.emotion_detection import emotion_detector

EMOTION_KEYS = ('anger', 'disgust', 'fear', 'joy', 'sadness')


class TestEmotionDetector(unittest.TestCase):
    """Verify the emotion_detector function for the different kinds of input."""

    def test_joy_sentence(self):
        """A glad statement is detected as joy."""
        result = emotion_detector('I am glad this happened')
        self.assertEqual(result['dominant_emotion'], 'joy')

    def test_anger_sentence(self):
        """An angry statement is detected as anger."""
        result = emotion_detector('I am really mad about this')
        self.assertEqual(result['dominant_emotion'], 'anger')

    def test_disgust_sentence(self):
        """A disgusted statement is detected as disgust."""
        result = emotion_detector('I feel disgusted just hearing about this')
        self.assertEqual(result['dominant_emotion'], 'disgust')

    def test_sadness_sentence(self):
        """A sad statement is detected as sadness."""
        result = emotion_detector('I am so sad about this')
        self.assertEqual(result['dominant_emotion'], 'sadness')

    def test_fear_sentence(self):
        """An afraid statement is detected as fear."""
        result = emotion_detector('I am really afraid that this will happen')
        self.assertEqual(result['dominant_emotion'], 'fear')

    def test_result_contains_all_emotions(self):
        """The result holds the five emotion scores and the dominant emotion."""
        result = emotion_detector('I am glad this happened')
        for key in EMOTION_KEYS:
            self.assertIn(key, result)
            self.assertIsInstance(result[key], float)
            self.assertGreaterEqual(result[key], 0.0)
            self.assertLessEqual(result[key], 1.0)
        self.assertIn('dominant_emotion', result)

    def test_dominant_emotion_is_the_highest_score(self):
        """The dominant emotion is the one with the highest score."""
        result = emotion_detector('I am really mad about this')
        highest = max(EMOTION_KEYS, key=lambda key: result[key])
        self.assertEqual(result['dominant_emotion'], highest)

    def test_blank_text_is_invalid(self):
        """An empty text carries no emotion at all."""
        result = emotion_detector('')
        self.assertIsNone(result['dominant_emotion'])
        for key in EMOTION_KEYS:
            self.assertIsNone(result[key])

    def test_whitespace_text_is_invalid(self):
        """A text made of spaces only carries no emotion at all."""
        result = emotion_detector('   ')
        self.assertIsNone(result['dominant_emotion'])
        for key in EMOTION_KEYS:
            self.assertIsNone(result[key])


if __name__ == '__main__':
    unittest.main()
