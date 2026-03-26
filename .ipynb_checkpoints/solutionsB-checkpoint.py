"""POS tagging solutions for Assignment 2 (Python 3.12+)."""

import collections
import itertools
import math
import time
import nltk

START_SYMBOL = '*'
STOP_SYMBOL = 'STOP'
RARE_SYMBOL = '_RARE_'
RARE_WORD_MAX_FREQ = 5
LOG_PROB_OF_ZERO = -1000


def split_wordtags(brown_train: list[str]) -> tuple[list[list[str]], list[list[str]]]:
    """Split tagged sentences into word and tag sequences with START/STOP symbols."""

    brown_words: list[list[str]] = []
    brown_tags: list[list[str]] = []

    for sentence in brown_train:
        words = [START_SYMBOL, START_SYMBOL]
        tags = [START_SYMBOL, START_SYMBOL]

        tokens = sentence.strip().split()

        for token in tokens:
            if "/" not in token:
                continue
            w, t = token.rsplit("/", 1)
            words.append(w)
            tags.append(t)

        words.append(STOP_SYMBOL)
        tags.append(STOP_SYMBOL)

        brown_words.append(words)
        brown_tags.append(tags)

    return brown_words, brown_tags


def calc_trigrams(brown_tags: list[list[str]]) -> dict[tuple[str, str, str], float]:
    """Compute trigram log probabilities of tags."""

    trigram_counts = collections.Counter()
    bigram_counts = collections.Counter()

    for sent in brown_tags:
        for i in range(len(sent) - 2):
            trigram = (sent[i], sent[i+1], sent[i+2])
            bigram = (sent[i], sent[i+1])
            trigram_counts[trigram] += 1
            bigram_counts[bigram] += 1

    q_values = {}

    for (t1, t2, t3), count in trigram_counts.items():
        denom = bigram_counts[(t1, t2)]
        q_values[(t1, t2, t3)] = math.log(count / denom)

    return q_values


def calc_known(brown_words: list[list[str]]) -> set[str]:
    """Return words appearing more than RARE_WORD_MAX_FREQ times."""

    freq = collections.Counter()

    for sent in brown_words:
        for w in sent:
            if w not in [START_SYMBOL, STOP_SYMBOL]:
                freq[w] += 1

    known = {w for w, c in freq.items() if c > RARE_WORD_MAX_FREQ}
    return known


def replace_rare(brown_words: list[list[str]], known_words: set[str]) -> list[list[str]]:
    """Replace rare words with _RARE_."""

    output = []

    for sent in brown_words:
        new_sent = []
        for w in sent:
            if w in [START_SYMBOL, STOP_SYMBOL]:
                new_sent.append(w)
            elif w in known_words:
                new_sent.append(w)
            else:
                new_sent.append(RARE_SYMBOL)
        output.append(new_sent)

    return output


def calc_emission(
        brown_words_rare: list[list[str]],
        brown_tags: list[list[str]]
    ) -> tuple[dict[tuple[str, str], float], set[str]]:
    """Compute emission probabilities and tag set."""

    word_tag_counts = collections.Counter()
    tag_counts = collections.Counter()
    tags_list = set()

    for words, tags in zip(brown_words_rare, brown_tags):
        for w, t in zip(words, tags):
            word_tag_counts[(w, t)] += 1
            tag_counts[t] += 1
            tags_list.add(t)

    e_values = {}

    for (w, t), count in word_tag_counts.items():
        e_values[(w, t)] = math.log(count / tag_counts[t])

    return e_values, tags_list


def viterbi(brown_dev_words, taglist, known_words, q_values, e_values):

    tagged_sentences = []
    tags = list(taglist)

    for sentence in brown_dev_words:

        obs = [
            w if w in known_words else RARE_SYMBOL
            for w in sentence
        ]

        n = len(obs)

        pi = collections.defaultdict(lambda: LOG_PROB_OF_ZERO)
        bp = {}

        # correct initialization
        pi[(0, START_SYMBOL, START_SYMBOL)] = 0.0

        # DP
        for k in range(1, n):

            word = obs[k]

            for u in tags:
                for v in tags:

                    best_score = float("-inf")
                    best_tag = None

                    for w in tags:

                        prev = pi[(k-1, w, u)]
                        if prev == LOG_PROB_OF_ZERO:
                            continue

                        q = q_values.get((w, u, v), LOG_PROB_OF_ZERO)
                        e = e_values.get((word, v), LOG_PROB_OF_ZERO)

                        score = prev + q + e

                        if score > best_score:
                            best_score = score
                            best_tag = w

                    pi[(k, u, v)] = best_score
                    bp[(k, u, v)] = best_tag

        # termination
        best_score = float("-inf")
        u_best, v_best = None, None

        for u in tags:
            for v in tags:
                score = pi[(n-1, u, v)] + q_values.get((u, v, STOP_SYMBOL), LOG_PROB_OF_ZERO)
                if score > best_score:
                    best_score = score
                    u_best, v_best = u, v

        # backtrack SAFE
        tags_sequence = [None] * n
        tags_sequence[n-1] = v_best
        tags_sequence[n-2] = u_best

        for k in range(n-3, -1, -1):
            key = (k+2, tags_sequence[k+1], tags_sequence[k+2])

            if key in bp:
                tags_sequence[k] = bp[key]
            else:
                tags_sequence[k] = tags[0]

        # IMPORTANT: ensure no /*
        result = []
        for i in range(n):
            tag = tags_sequence[i] if tags_sequence[i] is not None else tags[0]
            result.append(f"{sentence[i]}/{tag}")

        tagged_sentences.append(" ".join(result) + "\n")

    return tagged_sentences


def nltk_tagger(
        brown_words: list[list[str]],
        brown_tags: list[list[str]],
        brown_dev_words: list[list[str]]
    ) -> list[str]:
    """NLTK unigram + default backoff tagger."""

    training = [list(zip(brown_words[i], brown_tags[i]))
                for i in range(len(brown_words))]

    default_tagger = nltk.DefaultTagger("NN")
    unigram_tagger = nltk.UnigramTagger(training, backoff=default_tagger)

    tagged_sentences = []

    for sent in brown_dev_words:
        tagged = unigram_tagger.tag(sent)
        tagged_sentences.append(
            " ".join([f"{w}/{t}" for w, t in tagged]) + "\n"
        )

    return tagged_sentences


def q2_output(q_values: dict[tuple[str, str, str], float], filename: str) -> None:
    outfile = open(filename, "w")
    for trigram in sorted(q_values.keys()):
        output = " ".join(['TRIGRAM', trigram[0], trigram[1], trigram[2], str(q_values[trigram])])
        outfile.write(output + '\n')
    outfile.close()


def q3_output(rare: list[list[str]], filename: str) -> None:
    outfile = open(filename, 'w')
    for sentence in rare:
        outfile.write(' '.join(sentence[2:-1]) + '\n')
    outfile.close()


def q4_output(e_values: dict[tuple[str, str], float], filename: str) -> None:
    outfile = open(filename, "w")
    for item in sorted(e_values.keys()):
        output = " ".join([item[0], item[1], str(e_values[item])])
        outfile.write(output + '\n')
    outfile.close()


def q5_output(tagged: list[str], filename: str) -> None:
    outfile = open(filename, 'w')
    for sentence in tagged:
        outfile.write(sentence)
    outfile.close()


def q6_output(tagged, filename):
    outfile = open(filename, 'w')
    for sentence in tagged:
        outfile.write(sentence)
    outfile.close()


DATA_PATH = 'data/'
OUTPUT_PATH = 'output/'


def main():
    start_time = time.perf_counter()

    infile = open(DATA_PATH + "Brown_tagged_train.txt", "r")
    brown_train = infile.readlines()
    infile.close()

    brown_words, brown_tags = split_wordtags(brown_train)

    q_values = calc_trigrams(brown_tags)
    q2_output(q_values, OUTPUT_PATH + 'B2.txt')

    known_words = calc_known(brown_words)
    brown_words_rare = replace_rare(brown_words, known_words)

    q3_output(brown_words_rare, OUTPUT_PATH + "B3.txt")

    e_values, taglist = calc_emission(brown_words_rare, brown_tags)
    q4_output(e_values, OUTPUT_PATH + "B4.txt")

    del brown_train
    del brown_words_rare

    infile = open(DATA_PATH + "Brown_dev.txt", "r")
    brown_dev = infile.readlines()
    infile.close()

    brown_dev_words = []
    for sentence in brown_dev:
        brown_dev_words.append(sentence.split(" ")[:-1])

    viterbi_tagged = viterbi(brown_dev_words, taglist, known_words, q_values, e_values)
    q5_output(viterbi_tagged, OUTPUT_PATH + 'B5.txt')

    nltk_tagged = nltk_tagger(brown_words, brown_tags, brown_dev_words)
    q6_output(nltk_tagged, OUTPUT_PATH + 'B6.txt')

    elapsed = time.perf_counter() - start_time
    print("Part B time: " + str(elapsed) + ' sec')


if __name__ == "__main__":
    main()