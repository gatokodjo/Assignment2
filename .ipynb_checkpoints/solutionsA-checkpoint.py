"""Language modeling solutions for Assignment 2 (Python 3.12+)."""

import math
import collections
import nltk
import time

# Constants you need when filling the functions
START_SYMBOL = '*'
STOP_SYMBOL = 'STOP'
MINUS_INFINITY_SENTENCE_LOG_PROB = -1000


def calc_probabilities(training_corpus: list[str]) -> tuple[dict, dict, dict]:
    """
    Calculates unigram, bigram, and trigram log probabilities from the training corpus.

    Each sentence is tokenized, and start/stop symbols are added.
    Returns dictionaries mapping n-grams (as tuples) to log2 probabilities.
    """

    unigram_counts = collections.defaultdict(int)
    bigram_counts = collections.defaultdict(int)
    trigram_counts = collections.defaultdict(int)

    total_tokens = 0

    for sentence in training_corpus:
        tokens = sentence.strip().split()

        # Add start and stop symbols
        tokens = [START_SYMBOL, START_SYMBOL] + tokens + [STOP_SYMBOL]

        total_tokens += len(tokens) - 2  # exclude the two start symbols

        # Unigrams
        for word in tokens[2:]:
            unigram_counts[(word,)] += 1

        # Bigrams
        for i in range(1, len(tokens)):
            bigram_counts[(tokens[i-1], tokens[i])] += 1

        # Trigrams
        for i in range(2, len(tokens)):
            trigram_counts[(tokens[i-2], tokens[i-1], tokens[i])] += 1

    unigram_p = {}
    bigram_p = {}
    trigram_p = {}

    # Unigram probabilities
    for unigram in unigram_counts:
        prob = unigram_counts[unigram] / total_tokens
        unigram_p[unigram] = math.log2(prob)

    # Bigram probabilities
    for bigram in bigram_counts:
        prev = (bigram[0],)
        prob = bigram_counts[bigram] / unigram_counts.get(prev, 1)
        bigram_p[bigram] = math.log2(prob)

    # Trigram probabilities
    for trigram in trigram_counts:
        prev = (trigram[0], trigram[1])
        prob = trigram_counts[trigram] / bigram_counts.get(prev, 1)
        trigram_p[trigram] = math.log2(prob)

    return unigram_p, bigram_p, trigram_p


def score(ngram_p: dict, n: int, corpus: list[str]) -> list[float]:
    """
    Computes sentence log-probabilities using an n-gram model.

    If any n-gram is missing, assigns MINUS_INFINITY_SENTENCE_LOG_PROB.
    Returns list of sentence scores.
    """

    scores: list[float] = []

    for sentence in corpus:
        tokens = sentence.strip().split()

        if n == 1:
            tokens = tokens + [STOP_SYMBOL]
        elif n == 2:
            tokens = [START_SYMBOL] + tokens + [STOP_SYMBOL]
        elif n == 3:
            tokens = [START_SYMBOL, START_SYMBOL] + tokens + [STOP_SYMBOL]

        sentence_score = 0
        valid = True

        if n == 1:
            for word in tokens:
                key = (word,)
                if key not in ngram_p:
                    valid = False
                    break
                sentence_score += ngram_p[key]

        elif n == 2:
            for i in range(1, len(tokens)):
                key = (tokens[i-1], tokens[i])
                if key not in ngram_p:
                    valid = False
                    break
                sentence_score += ngram_p[key]

        elif n == 3:
            for i in range(2, len(tokens)):
                key = (tokens[i-2], tokens[i-1], tokens[i])
                if key not in ngram_p:
                    valid = False
                    break
                sentence_score += ngram_p[key]

        if not valid:
            scores.append(MINUS_INFINITY_SENTENCE_LOG_PROB)
        else:
            scores.append(sentence_score)

    return scores


def linearscore(
        unigrams: dict[tuple[str], float],
        bigrams: dict[tuple[str, str], float],
        trigrams: dict[tuple[str, str, str], float],
        corpus: list[str]
    ) -> list[float]:
    """
    Computes sentence log-probabilities using linear interpolation of unigram,
    bigram, and trigram models with equal weights.

    Returns list of sentence scores.
    """

    scores: list[float] = []

    lambda1 = lambda2 = lambda3 = 1/3

    for sentence in corpus:
        tokens = sentence.strip().split()
        tokens = [START_SYMBOL, START_SYMBOL] + tokens + [STOP_SYMBOL]

        sentence_score = 0
        valid = True

        for i in range(2, len(tokens)):
            w = tokens[i]
            bigram = (tokens[i-1], w)
            trigram = (tokens[i-2], tokens[i-1], w)

            p_uni = 2 ** unigrams.get((w,), float('-inf'))
            p_bi = 2 ** bigrams.get(bigram, float('-inf'))
            p_tri = 2 ** trigrams.get(trigram, float('-inf'))

            prob = lambda1 * p_uni + lambda2 * p_bi + lambda3 * p_tri

            if prob == 0:
                valid = False
                break

            sentence_score += math.log2(prob)

        if not valid:
            scores.append(MINUS_INFINITY_SENTENCE_LOG_PROB)
        else:
            scores.append(sentence_score)

    return scores


# ✅ ADDED (missing functions)

def q1_output(
        unigrams: dict[tuple[str], float],
        bigrams: dict[tuple[str, str], float],
        trigrams: dict[tuple[str, str, str], float],
        filename: str
    ) -> None:
    """ Write n-gram log probabilities to a file. """

    outfile = open(filename, 'w')

    for unigram in sorted(unigrams.keys()):
        outfile.write('UNIGRAM ' + unigram[0] + ' ' + str(unigrams[unigram]) + '\n')

    for bigram in sorted(bigrams.keys()):
        outfile.write('BIGRAM ' + bigram[0] + ' ' + bigram[1]  + ' ' + str(bigrams[bigram]) + '\n')

    for trigram in sorted(trigrams.keys()):
        outfile.write('TRIGRAM ' + trigram[0] + ' ' + trigram[1] + ' ' + trigram[2] + ' ' + str(trigrams[trigram]) + '\n')

    outfile.close()


def score_output(scores: list[float], filename: str) -> None:
    """Write sentence scores to a file."""

    outfile = open(filename, 'w')
    for score in scores:
        outfile.write(str(score) + '\n')
    outfile.close()


DATA_PATH = 'data/'
OUTPUT_PATH = 'output/'


def main():
    """Run all steps for Part A and write outputs."""
    start_time = time.perf_counter()

    infile = open(DATA_PATH + 'Brown_train.txt', 'r')
    corpus = infile.readlines()
    infile.close()

    unigrams, bigrams, trigrams = calc_probabilities(corpus)

    q1_output(unigrams, bigrams, trigrams, OUTPUT_PATH + 'A1.txt')

    uniscores = score(unigrams, 1, corpus)
    biscores = score(bigrams, 2, corpus)
    triscores = score(trigrams, 3, corpus)

    score_output(uniscores, OUTPUT_PATH + 'A2.uni.txt')
    score_output(biscores, OUTPUT_PATH + 'A2.bi.txt')
    score_output(triscores, OUTPUT_PATH + 'A2.tri.txt')

    linearscores = linearscore(unigrams, bigrams, trigrams, corpus)

    score_output(linearscores, OUTPUT_PATH + 'A3.txt')

    infile = open(DATA_PATH + 'Sample1.txt', 'r')
    sample1 = infile.readlines()
    infile.close()
    infile = open(DATA_PATH + 'Sample2.txt', 'r')
    sample2 = infile.readlines()
    infile.close()

    sample1scores = linearscore(unigrams, bigrams, trigrams, sample1)
    sample2scores = linearscore(unigrams, bigrams, trigrams, sample2)

    score_output(sample1scores, OUTPUT_PATH + 'Sample1_scored.txt')
    score_output(sample2scores, OUTPUT_PATH + 'Sample2_scored.txt')

    elapsed = time.perf_counter() - start_time
    print("Part A time: " + str(elapsed) + ' sec')


if __name__ == "__main__":
    main()