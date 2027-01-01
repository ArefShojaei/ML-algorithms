<?php

declare(strict_types=1);

namespace ML\Classification;

use ML\Contracts\Classifier;
use ML\Support\Math;
use RuntimeException;

/**
 * Gaussian Naive Bayes - classify by asking, for every class: "how
 * typical would this sample be if it came from YOU?" and picking the
 * class where it fits best.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Imagine sorting mail into "urgent" and "junk" piles. Naive Bayes
 * learns, for each pile separately, what a typical item looks like:
 * how common the pile is (the PRIOR probability) plus, for every
 * feature, its average value and spread in that pile (a bell curve -
 * a "Gaussian" - per feature). To classify a new item it asks each
 * pile: "what is the chance an item like THIS came from you?", then
 * picks the pile with the highest chance.
 *
 * The "naive" part: it assumes every feature is INDEPENDENT given the
 * class - that knowing one feature tells you nothing about the others.
 * This is almost never true in real life (house size and room count
 * are obviously related), yet the model is surprisingly hard to beat
 * in practice. The errors from the false assumption partly cancel out,
 * and the vote of many slightly-wrong features still points at the
 * right class far more often than chance.
 *
 * ---------------------------------------------------------------------------
 * HOW IT LEARNS
 * ---------------------------------------------------------------------------
 * For each class, just compute:
 *   - the prior: (number of samples in the class) / (total samples)
 *   - per feature: the mean and standard deviation of that feature
 *     within the class
 *
 * To predict, evaluate the bell-curve density of every feature value
 * under every class and multiply the densities together with the
 * prior. All of this is done in LOG space: multiplying many small
 * probabilities underflows to zero quickly (0.01 * 0.01 * ... -> 0),
 * while adding their logarithms is numerically safe. The class with
 * the highest total log score wins.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Text / spam / medical / any classification with many features
 *   - Little training data - it only needs a mean and a spread per
 *     feature, so it stabilizes fast
 *   - When you want a fast, strong baseline before anything fancy
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - Features must be numeric (for word COUNTS use
 *     MultinomialNaiveBayes, which is built for them)
 *   - When features interact strongly (the "naive" assumption bites);
 *     logistic regression or trees handle interactions better
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Extremely fast to train and  | - Independence assumption is
 *   predict                      |   almost never true
 * + Works well with little data  | - Features must be numeric
 * + Naturally multiclass, no     | - A single extreme outlier can
 *   one-vs-rest tricks needed    |   skew a class's bell curve
 * + Handles hundreds of features |
 */
final class GaussianNaiveBayes implements Classifier
{
    /**
     * The class labels in first-seen order.
     *
     * @var array<int, mixed>
     */
    private array $classes = [];

    /**
     * Log of the prior probability per class index:
     * log(samples in class / total samples).
     *
     * @var array<int, float>
     */
    private array $logPriors = [];

    /**
     * Per class index: mean of every feature within that class.
     *
     * @var array<int, array<float>>
     */
    private array $means = [];

    /**
     * Per class index: standard deviation of every feature within
     * that class.
     *
     * @var array<int, array<float>>
     */
    private array $stddevs = [];

    private bool $trained = false;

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
                'GaussianNaiveBayes needs at least two distinct classes in the targets.'
            );
        }

        $sampleCount = count($samples);
        $featureCount = count($samples[0]);

        $this->logPriors = [];
        $this->means = [];
        $this->stddevs = [];

        foreach ($this->classes as $classIndex => $class) {
            // Gather the rows that belong to this class.
            $rows = [];
            $classCount = 0;
            foreach ($targets as $i => $target) {
                if ($target === $class) {
                    $rows[] = $samples[$i];
                    $classCount++;
                }
            }

            $this->logPriors[$classIndex] = log($classCount / $sampleCount);

            // Per-feature bell curve: just a mean and a spread.
            $means = [];
            $stddevs = [];
            for ($j = 0; $j < $featureCount; $j++) {
                $column = array_map(
                    static fn (array $row): float => (float) $row[$j],
                    $rows
                );

                $means[$j] = Math::mean($column);
                // A tiny floor so a feature that is constant inside a
                // class does not divide by zero later.
                $stddevs[$j] = max(Math::stddev($column), 1e-9);
            }

            $this->means[$classIndex] = $means;
            $this->stddevs[$classIndex] = $stddevs;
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
     * Return shape: one entry per sample (aligned with $samples),
     * and each entry is an ASSOCIATIVE array mapping the class label
     * to its probability - the keys are the labels from classes(), in
     * that order. The probabilities of each entry sum to ~1.
     *
     * Example for two classes 'spam' and 'ham':
     *
     *     predictProbability([[2.5, 0.1]])
     *     // -> [ ['spam' => 0.92, 'ham' => 0.08] ]
     *
     * @param array $samples One or more input rows (same shape as train()).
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
            // scores into probabilities that sum to 1, without ever
            // exponentiating huge numbers.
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
     * Log of the joint score of one sample under every class:
     *
     *     log prior + sum over features of log bell-curve density
     *
     * Working in log space turns a long chain of small multiplications
     * (which underflows to 0) into a sum of comfortable numbers.
     *
     * @return array<float> One log score per class index.
     */
    private function logJointScores(array $sample): array
    {
        $scores = [];
        foreach ($this->classes as $classIndex => $class) {
            $score = $this->logPriors[$classIndex];

            foreach (array_values($sample) as $j => $value) {
                $mean = $this->means[$classIndex][$j];
                $std = $this->stddevs[$classIndex][$j];
                $diff = (float) $value - $mean;

                // Log of the Gaussian bell-curve density at this value:
                // the height of the bell, taken in log form.
                $score += -0.5 * log(2.0 * M_PI) - log($std)
                    - ($diff * $diff) / (2.0 * $std * $std);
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
