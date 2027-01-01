<?php

declare(strict_types=1);

namespace ML\Classification;

use ML\Contracts\Classifier;
use ML\Support\Math;
use RuntimeException;

/**
 * Logistic Regression - predict the PROBABILITY of a category, by
 * squashing a straight line through the data into a value between 0
 * and 1.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Linear regression pushes a straight line through your data to output
 * any number. Many questions, however, are yes/no: will this customer
 * leave? is this tumor malignant? will this student pass? For those we
 * want a PROBABILITY between 0 and 1. Logistic regression takes the
 * same weighted sum as linear regression,
 *
 *     z = w1 * feature1 + w2 * feature2 + ... + b
 *
 * and squashes it through the sigmoid function, an S-shaped curve that
 * maps any number into (0, 1):
 *
 *     probability = 1 / (1 + e^-z)
 *
 * Very negative z -> probability near 0, very positive z -> near 1,
 * z = 0 -> exactly 0.5. The standard decision rule: probability 0.5 or
 * higher means "yes", below means "no".
 *
 * ---------------------------------------------------------------------------
 * HOW IT LEARNS
 * ---------------------------------------------------------------------------
 * Gradient descent, like linear regression, but with a different
 * "wrongness" measure: cross-entropy, which punishes confident wrong
 * answers very hard (predicting 0.99 when the truth is 0 costs a lot)
 * and barely punishes confident right ones. Step by step, the weights
 * are nudged to raise the probability of the correct class.
 *
 * Features are standardized internally (mean 0, std 1) so gradient
 * descent converges reliably; predict() applies the same
 * standardization invisibly, so the caller never notices.
 *
 * More than two classes? No S-curve can output three values, so the
 * model automatically switches to one-vs-rest: it trains one binary
 * "this class vs everything else" model per class and predicts the
 * class whose model is most confident.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Customer churn: will this account cancel next month?
 *   - Disease risk: how likely is this patient to develop the condition?
 *   - Pass/fail prediction, credit default, ad click prediction
 *   - Anytime you want a calibrated-sounding NUMBER, not just a label
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - Features must be numeric (encode categories as numbers first)
 *   - Complex non-linear boundaries (a wiggly border between classes)
 *     are out of reach - a straight squashed line can only cut the
 *     space with a flat boundary; try KNN or a decision tree instead
 *   - When features are heavily duplicated and data is tiny (consider
 *     regularization, or remove the duplicates)
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Outputs probabilities, not     | - Needs numeric features
 *   just labels                     | - Struggles with complex
 * + Fast to train and predict      |   non-linear boundaries
 * + Weights show what pushes the   | - Boundary is a flat line/
 *   answer up or down              |   plane, nothing curvier
 * + Handles many classes via       |
 *   one-vs-rest automatically      |
 */
final class LogisticRegression implements Classifier
{
    /**
     * One binary sub-model per class (one-vs-rest) or, in the binary
     * case, a single model stored under the positive class index.
     * Each entry: ['weights' => [...], 'bias' => float].
     *
     * @var array<int, array{weights: array<float>, bias: float}>
     */
    private array $models = [];

    /**
     * The class labels in the order they were first seen in the
     * training targets. For binary problems the SECOND seen class is
     * the positive one.
     *
     * @var array<int, mixed>
     */
    private array $classes = [];

    /**
     * Column means, remembered when train() internally standardizes
     * the features (see computeFeatureStats()).
     *
     * @var array<int, float>
     */
    private array $featureMeans = [];

    /**
     * Column standard deviations, same purpose as featureMeans.
     *
     * @var array<int, float>
     */
    private array $featureStddevs = [];

    private bool $trained = false;

    /**
     * @param float $learningRate  How big each gradient-descent step is.
     *                             Too big overshoots, too small is slow.
     * @param int   $maxIterations How many gradient-descent steps to take.
     */
    public function __construct(
        private readonly float $learningRate = 0.1,
        private readonly int $maxIterations = 1000
    ) {
        if ($this->learningRate <= 0.0) {
            throw new \InvalidArgumentException(
                "learningRate must be positive, got {$this->learningRate}."
            );
        }

        if ($this->maxIterations < 1) {
            throw new \InvalidArgumentException(
                "maxIterations must be at least 1, got {$this->maxIterations}."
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
                'LogisticRegression needs at least two distinct classes in the targets.'
            );
        }

        // Standardize internally - same trick as LinearRegression.
        $this->computeFeatureStats($samples);
        $standardized = array_map($this->standardizeRow(...), $samples);

        $this->models = [];

        if (count($this->classes) === 2) {
            // Binary: the SECOND class seen is the positive one (the
            // "yes" the probability refers to), matching classes()[1].
            $labels = [];
            foreach ($targets as $target) {
                $labels[] = $target === $this->classes[1] ? 1.0 : 0.0;
            }

            $this->models[1] = $this->translateBack(
                $this->fitBinary($standardized, $labels)
            );

            return $this->finishTraining();
        }

        // Multiclass: one binary model per class (one-vs-rest).
        foreach ($this->classes as $classIndex => $class) {
            $labels = [];
            foreach ($targets as $target) {
                $labels[] = $target === $class ? 1.0 : 0.0;
            }

            $this->models[$classIndex] = $this->translateBack(
                $this->fitBinary($standardized, $labels)
            );
        }

        return $this->finishTraining();
    }

    public function predict(array $samples): array
    {
        $this->assertTrained();

        $predictions = [];
        foreach ($samples as $sample) {
            $probabilities = $this->classProbabilities($sample);
            $predictions[] = $this->classes[Math::argmax($probabilities)];
        }

        return $predictions;
    }

    /**
     * Predicted probabilities for the given samples.
     *
     * Return shape (a flat list, one entry per sample):
     *
     *  - BINARY problems: the probability of the POSITIVE class. The
     *    positive class is the SECOND class seen in the training
     *    targets, i.e. `classes()[1]` - the first-seen class plays
     *    the "no" role. Example: targets `['stay', 'leave', ...]`
     *    make 'leave' positive, and predictProbability() answers
     *    "how likely is 'leave'?".
     *
     *  - MULTICLASS problems: the probability of the WINNING class
     *    (the one predict() would return).
     *
     * @param array $samples One or more input rows (same shape as train()).
     *
     * @return array<float> One probability per input row, each in (0, 1).
     */
    public function predictProbability(array $samples): array
    {
        $this->assertTrained();

        $probabilities = [];
        foreach ($samples as $sample) {
            $perClass = $this->classProbabilities($sample);

            if (count($this->classes) === 2) {
                $probabilities[] = $perClass[1];
            } else {
                $probabilities[] = $perClass[Math::argmax($perClass)];
            }
        }

        return $probabilities;
    }

    public function isTrained(): bool
    {
        return $this->trained;
    }

    /**
     * The class labels, in the order they first appeared in the
     * training targets. For binary problems classes()[1] is the
     * positive class that predictProbability() reports.
     */
    public function classes(): array
    {
        $this->assertTrained();

        return $this->classes;
    }

    /**
     * Train one binary sub-model with gradient descent on cross-entropy.
     *
     * The gradient of cross-entropy has a beautifully simple form:
     * (predicted probability - truth) times the feature value. That
     * "how wrong and in which direction" signal is accumulated over
     * all samples and one small step is taken downhill.
     *
     * @param array $standardized Standardized samples.
     * @param array<float> $labels 1.0 for the positive class, 0.0 otherwise.
     *
     * @return array{weights: array<float>, bias: float}
     */
    private function fitBinary(array $standardized, array $labels): array
    {
        $sampleCount = count($standardized);
        $featureCount = count($standardized[0]);

        $weights = array_fill(0, $featureCount, 0.0);
        $bias = 0.0;

        for ($iteration = 0; $iteration < $this->maxIterations; $iteration++) {
            $weightGradients = array_fill(0, $featureCount, 0.0);
            $biasGradient = 0.0;

            foreach ($standardized as $i => $sample) {
                $predicted = Math::sigmoid(Math::dot($sample, $weights) + $bias);
                $error = $predicted - $labels[$i];

                for ($j = 0; $j < $featureCount; $j++) {
                    $weightGradients[$j] += $error * $sample[$j];
                }
                $biasGradient += $error;
            }

            for ($j = 0; $j < $featureCount; $j++) {
                $weights[$j] -= $this->learningRate * $weightGradients[$j] / $sampleCount;
            }
            $bias -= $this->learningRate * $biasGradient / $sampleCount;
        }

        return ['weights' => $weights, 'bias' => $bias];
    }

    /**
     * Class probabilities for a single raw sample, indexed by class
     * index (aligned with classes()).
     *
     * Binary: [P(negative), P(positive)] - complements of one sigmoid.
     * Multiclass: the one-vs-rest sigmoid scores, normalized to sum
     * to 1 (a common convention so they behave like probabilities).
     *
     * @return array<float>
     */
    private function classProbabilities(array $sample): array
    {
        if (count($this->classes) === 2) {
            $positive = Math::sigmoid($this->score($sample, $this->models[1]));

            return [1.0 - $positive, $positive];
        }

        $scores = [];
        foreach ($this->models as $classIndex => $model) {
            $scores[$classIndex] = Math::sigmoid($this->score($sample, $model));
        }

        $total = array_sum($scores);
        if ($total < 1e-12) {
            // Degenerate case: no model fires. Fall back to uniform.
            return array_fill(0, count($scores), 1.0 / count($scores));
        }

        return array_map(
            static fn (float $score): float => $score / $total,
            $scores
        );
    }

    /**
     * Raw decision score of one sub-model: weights . features + bias.
     */
    private function score(array $sample, array $model): float
    {
        return Math::dot($sample, $model['weights']) + $model['bias'];
    }

    /**
     * The descent ran on standardized features; translate the weights
     * back to the ORIGINAL scale so predict() can work on raw inputs:
     *
     *     z = w_s * (x - mean) / std + b_s
     *       = (w_s / std) * x + (b_s - w_s * mean / std)
     *
     * @param array{weights: array<float>, bias: float} $model
     *
     * @return array{weights: array<float>, bias: float}
     */
    private function translateBack(array $model): array
    {
        $bias = $model['bias'];
        $weights = [];

        foreach ($model['weights'] as $j => $standardizedWeight) {
            $std = $this->featureStddevs[$j];
            $mean = $this->featureMeans[$j];

            if ($std > 1e-12) {
                $weights[$j] = $standardizedWeight / $std;
                $bias -= $standardizedWeight * $mean / $std;
            } else {
                // Constant column: contributes nothing.
                $weights[$j] = 0.0;
            }
        }

        return ['weights' => $weights, 'bias' => $bias];
    }

    private function finishTraining(): static
    {
        $this->trained = true;

        return $this;
    }

    /**
     * Remember the mean/std of every column for standardization.
     */
    private function computeFeatureStats(array $samples): void
    {
        $featureCount = count($samples[0]);

        $this->featureMeans = [];
        $this->featureStddevs = [];

        for ($j = 0; $j < $featureCount; $j++) {
            $column = array_map(static fn (array $row): float => (float) $row[$j], $samples);
            $this->featureMeans[$j] = Math::mean($column);
            $this->featureStddevs[$j] = Math::stddev($column);
        }
    }

    /**
     * (value - mean) / std for one row; a std of zero means the
     * column is constant, which is safe to leave at 0.
     */
    private function standardizeRow(array $sample): array
    {
        $result = [];
        foreach (array_values($sample) as $j => $value) {
            $std = $this->featureStddevs[$j];
            $result[$j] = $std > 1e-12
                ? ((float) $value - $this->featureMeans[$j]) / $std
                : 0.0;
        }

        return $result;
    }

    private function assertTrained(): void
    {
        if (!$this->trained) {
            throw new RuntimeException('The model must be trained before predicting. Call train() first.');
        }
    }
}
