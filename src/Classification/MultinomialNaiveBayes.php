<?php

declare(strict_types=1);

namespace ML\Classification;

use ML\Contracts\Classifier;
use ML\Support\Math;
use RuntimeException;

/**
 * Multinomial Naive Bayes - THE classic spam filter: classify by word
 * counts, asking each class "how likely were YOUR words to produce
 * this document?"
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Each sample is a bag of COUNTS (how often each vocabulary word
 * appears), and each class has its own idea of which words are common.
 * Spam talks about "buy" and "cheap"; work mail talks about "meeting"
 * and "report". The model learns, for every word, the probability of
 * seeing it in spam versus in ham, and for a new document multiplies
 * the probabilities of all its words under each class. The class that
 * assigns the higher overall probability wins.
 *
 * Like GaussianNaiveBayes it is "naive" - words are treated as if they
 * appear independently of each other, which is false (where there is
 * "buy" there is often "cheap"), yet the model is famously effective.
 * It has been guarding mailboxes since the 1990s.
 *
 * ---------------------------------------------------------------------------
 * HOW IT LEARNS
 * ---------------------------------------------------------------------------
 * Per class, count how often every vocabulary word occurs in that
 * class's documents, then convert counts to probabilities:
 *
 *     P(word | class) = (times word appears in class + alpha)
 *                       / (total words in class + alpha * vocabulary size)
 *
 * Scoring a new document (in log space, so long chains of small
 * multiplications cannot underflow to zero):
 *
 *     log P(class) + sum over words of  count(word) * log P(word | class)
 *
 * The class with the highest log score wins.
 *
 * WHY ALPHA (LAPLACE SMOOTHING) EXISTS
 * ---------------------------------------------------------------------------
 * Suppose the word "kitten" has never appeared in any spam email.
 * Without smoothing, P("kitten" | spam) = 0, and one kitten in an
 * otherwise obvious spam mail drags the whole product to zero - the
 * classic division-by-zero story of naive Bayes. Smoothing pretends
 * every word was seen a tiny number of extra times (alpha each), so
 * no probability is ever zero: unseen words just count as very
 * unlikely, not impossible. alpha = 1 (Laplace smoothing) is the
 * standard choice.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Spam filtering, sentiment analysis, topic sorting - anything
 *     where samples are word counts or word frequencies
 *   - Many classes and a big vocabulary: training is just counting
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - Continuous numeric features (use GaussianNaiveBayes)
 *   - Negative counts make no sense here and will produce nonsense
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + The battle-tested spam filter  | - Independence assumption
 * + Training is just counting -    | - Only meant for count data
 *   instant even on huge corpora   | - Ignores word ORDER entirely
 * + Smoothing makes it robust to   |   ("dog bites man" == "man
 *   words never seen before        |   bites dog")
 * + Naturally multiclass           |
 */
final class MultinomialNaiveBayes implements Classifier
{
    /**
     * The class labels in first-seen order.
     *
     * @var array<int, mixed>
     */
    private array $classes = [];

    /**
     * Log of the prior probability per class index.
     *
     * @var array<int, float>
     */
    private array $logPriors = [];

    /**
     * Per class index: total count of every vocabulary word
     * (feature) inside that class's documents.
     *
     * @var array<int, array<float>>
     */
    private array $wordCounts = [];

    /**
     * Per class index: the denominator of the smoothing formula,
     * totalWords(class) + alpha * vocabularySize - precomputed once.
     *
     * @var array<int, float>
     */
    private array $smoothingDenominators = [];

    /**
     * How many distinct vocabulary words (features) the model saw.
     */
    private int $vocabularySize = 0;

    private bool $trained = false;

    /**
     * @param float $alpha Laplace smoothing: pretend every word was
     *                     seen `alpha` extra times in every class, so
     *                     no word is ever impossible and no division
     *                     by zero can happen. Must be positive;
     *                     1.0 is the classic choice.
     */
    public function __construct(private readonly float $alpha = 1.0)
    {
        if ($this->alpha <= 0.0) {
            throw new \InvalidArgumentException(
                "alpha (smoothing) must be positive, got {$this->alpha}."
            );
        }
    }

    public function train(array $samples, array $targets): static
    {
        if (count($samples) !== count($targets) || $samples === []) {
            throw new \InvalidArgumentException(
                'train() needs the same, non-zero number of samples and targets.'
            );
        }

        $this->classes = Math::unique($targets);

        if (count($this->classes) < 2) {
            throw new \InvalidArgumentException(
                'MultinomialNaiveBayes needs at least two distinct classes in the targets.'
            );
        }

        $sampleCount = count($samples);
        $this->vocabularySize = count($samples[0]);

        $this->logPriors = [];
        $this->wordCounts = [];
        $this->smoothingDenominators = [];

        foreach ($this->classes as $classIndex => $class) {
            $classCount = 0;
            $counts = array_fill(0, $this->vocabularySize, 0.0);

            foreach ($targets as $i => $target) {
                if ($target !== $class) {
                    continue;
                }
                $classCount++;

                // Add this document's counts to the class totals -
                // training really is just counting.
                foreach (array_values($samples[$i]) as $j => $count) {
                    $counts[$j] += (float) $count;
                }
            }

            $totalWords = array_sum($counts);

            $this->logPriors[$classIndex] = log($classCount / $sampleCount);
            $this->wordCounts[$classIndex] = $counts;
            $this->smoothingDenominators[$classIndex] =
                $totalWords + $this->alpha * $this->vocabularySize;
        }

        $this->trained = true;

        return $this;
    }

    public function predict(array $samples): array
    {
        $this->assertTrained();

        return array_map(
            fn (array $sample): mixed => $this->classes[
                self::argmaxScore($this->logJointScores($sample))
            ],
            $samples
        );
    }

    /**
     * Predicted probability of every class for the given samples.
     *
     * Return shape (identical to GaussianNaiveBayes): one entry per
     * sample (aligned with $samples), and each entry is an
     * ASSOCIATIVE array mapping the class label to its probability -
     * the keys are the labels from classes(), in that order. The
     * probabilities of each entry sum to ~1.
     *
     * Example for two classes 'spam' and 'ham':
     *
     *     predictProbability([[3, 2, 0, 0]])   // counts of 4 words
     *     // -> [ ['spam' => 0.97, 'ham' => 0.03] ]
     *
     * @param array $samples One or more count rows (same shape as train()).
     *
     * @return array<int, array<float>> One associative array per sample.
     */
    public function predictProbability(array $samples): array
    {
        $this->assertTrained();

        $result = [];
        foreach ($samples as $sample) {
            $scores = $this->logJointScores($sample);

            // Softmax with the max subtracted: turns arbitrary log
            // scores into probabilities that sum to 1.
            $maxScore = max($scores);
            $exponentials = array_map(
                static fn (float $score): float => exp($score - $maxScore),
                $scores
            );
            $total = array_sum($exponentials);

            $probabilities = [];
            foreach ($this->classes as $classIndex => $class) {
                $probabilities[(string) $class] = $exponentials[$classIndex] / $total;
            }

            $result[] = $probabilities;
        }

        return $result;
    }

    public function isTrained(): bool
    {
        return $this->trained;
    }

    /**
     * The class labels seen during training, in first-seen order.
     */
    public function classes(): array
    {
        $this->assertTrained();

        return $this->classes;
    }

    /**
     * Log of the joint score of one document under every class:
     *
     *     log prior + sum over words of count(word) * log P(word | class)
     *
     * Working in log space turns "multiply a probability for every
     * word" into "add a log for every word", which cannot underflow.
     *
     * @return array<float> One log score per class index.
     */
    private function logJointScores(array $sample): array
    {
        $scores = [];
        foreach ($this->classes as $classIndex => $class) {
            $score = $this->logPriors[$classIndex];
            $denominator = $this->smoothingDenominators[$classIndex];

            foreach (array_values($sample) as $j => $count) {
                $count = (float) $count;
                if ($count === 0.0) {
                    continue; // Word not in the document: no contribution.
                }

                // P(word | class) with Laplace smoothing.
                $probability =
                    ($this->wordCounts[$classIndex][$j] + $this->alpha) / $denominator;

                $score += $count * log($probability);
            }

            $scores[$classIndex] = $score;
        }

        return $scores;
    }

    /**
     * Index of the largest value. Written locally (starting from
     * -INF) because log scores are usually ALL negative, and a
     * "smallest value" sentinel that is a tiny positive number
     * would make every negative score lose.
     */
    private static function argmaxScore(array $values): int
    {
        $bestIndex = 0;
        $bestValue = -INF;

        foreach (array_values($values) as $i => $value) {
            if ((float) $value > $bestValue) {
                $bestValue = (float) $value;
                $bestIndex = $i;
            }
        }

        return $bestIndex;
    }

    private function assertTrained(): void
    {
        if (!$this->trained) {
            throw new RuntimeException('The model must be trained before predicting. Call train() first.');
        }
    }
}
