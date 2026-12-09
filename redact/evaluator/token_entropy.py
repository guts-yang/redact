import nltk
import numpy as np


class TokenEntropy:
    name = "token_entropy"

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def evaluate(self, answers, generated_answers):
        return [self._detail(ga)["token_entropy"] for ga in generated_answers]

    def evaluate_detailed(self, answers, generated_answers):
        """Same sample order as evaluate(), with raw entropy and denominator."""
        return [self._detail(ga) for ga in generated_answers]

    def _detail(self, text):
        tokens = self.tokenizer.tokenize(text)
        token_count = len(tokens)
        if token_count <= 1:
            return {
                "token_entropy": 0.0,
                "token_entropy_raw": 0.0,
                "token_entropy_tokens": token_count,
            }
        fdist = nltk.FreqDist(nltk.ngrams(tokens, 1))
        freqs = np.array([freq for _, freq in fdist.items()])
        freqs = freqs / freqs.sum()
        entropy = float(np.sum(-freqs * np.log2(freqs)))
        max_entropy = np.log2(token_count)
        return {
            "token_entropy": entropy / max_entropy,
            "token_entropy_raw": entropy,
            "token_entropy_tokens": token_count,
        }
