<?php

declare(strict_types=1);

namespace ML\Classification;

use ML\Contracts\Classifier;
use ML\Support\Math;
use RuntimeException;

/**
 * Linear Support Vector Machine (LinearSVC) - the classifier that
 * does not just separate two classes, but separates them with the
 * WIDEST possible gap.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Many straight lines can divide two clusters of points. Some hug the
 * circles, some hug the crosses, some wobble through the middle. The
 * SVM picks the line that leaves the widest empty STREET between the
 * two classes - think of two neighborhoods: the best wall between
 * them is the THICKEST one, with room to spare on both sides. A fat
 * separator tolerates noise: a new point that lands slightly on the
 * wrong side of its cluster still ends up on the right side of the
 * wall.
 *
 * The learned model is still just weights and a bias (a LINEAR
 * model), like logistic regression - the difference is what it
 * optimizes: not "make wrong answers improbable" but "make the gap
 * between the classes as wide as possible".
 *
 * ---------------------------------------------------------------------------
 * HOW IT LEARNS
 * ---------------------------------------------------------------------------
 * The hinge loss only cares about points that are misclassified or
 * uncomfortably CLOSE to the boundary (closer than 1 unit of margin).
 * A point that is correctly classified AND comfortably far away is
 * ignored entirely - it contributes zero. Training is stochastic
 * subgradient descent: walk through the training points one by one,
 * and for each of them:
 *
 *   - too close or wrong side -> push the line toward the correct
 *     side for this point (weighted by `cost`)
 *   - comfortable -> just apply a mild decay to the weights, which
 *     keeps them small (the "widest street" pressure)
 *
 * The `cost` parameter C sets how much misbehavior is tolerated:
 * a big C means "every mistake is a disaster" -> the street narrows
 * to satisfy every training point (risk: overfitting to noise); a
 * small C means "a few points inside the street are fine" -> a wider,
 * calmer street (risk: underfitting).
 *
 * Features are standardized internally (mean 0, std 1) - essential,
 * because distances and margins mean nothing when one feature is
 * measured in thousands and another in fractions. For more than two
 * classes, one binary model per class is trained (one-vs-rest) and
 * the class with the highest raw score wins.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - High-dimensional data (many features, e.g. text vectors) -
 *     SVMs shine exactly where other models drown
 *   - When you care about robustness, not probabilities (the raw
 *     scores are not probabilities)
 *   - Memory-conscious settings: the model is just one weight vector
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - You want probabilities out (use LogisticRegression)
 *   - Huge datasets: this implementation is plain PHP SGD, fine for
 *     thousands of rows, not millions
 *   - Strongly non-linear boundaries: this is the LINEAR kernel only
 *     (KNN or a decision tree curves around data; a full SVM with
 *     kernels would too, but is not implemented here)
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Widest margin = robust to      | - Linear boundary only
 *   noise near the border          |   (linear kernel here)
 * + Very effective in high         | - No probabilities, just scores
 *   dimensions                     | - Slow on huge datasets
 * + Memory-efficient: one weight   | - Needs feature scaling (done
 *   vector per class               |   internally) and tuning of C
 */
final class LinearSVC implements Classifier
{
    /**
     * One binary sub-model per class (one-vs-rest), or in the binary
     * case a single model stored under the positive class index.
     * Each entry: ['weights' => [...], 'bias' => float].
     *
     * @var array<int, array{weights: array<float>, bias: float}>
     */
    private array $models = [];

    /**
     * The class labels in first-seen order.
     *
     * @var array<int, mixed>
     */
    private array $classes = [];

    /**
     * Column means for internal standardization.
     *
     * @var array<int, float>
     */
    private array $featureMeans = [];

    /**
     * Column standard deviations for internal standardization.
     *
     * @var array<int, float>
     */
    private array $featureStddevs = [];

    private bool $trained = false;

    /**
     * @param float $learningRate  How big each SGD step is. SVMs like
     *                             it small (the default 0.001).
     * @param float $cost          The C parameter: how strictly mistakes
     *                             are punished. Big C -> narrow street,
     *                             follows every training point, risk of
     *                             overfitting. Small C -> wide, relaxed
     *                             street. Must be positive.
     * @param int   $maxIterations How many passes over the training set.
     * @param int   $seed          Makes the SGD shuffling reproducible.
     */
    public function __construct(
        private readonly float $learningRate = 0.001,
        private readonly float $cost = 1.0,
        private readonly int $maxIterations = 1000,
        private readonly int $seed = 42
    ) {
        if ($this->learningRate <= 0.0) {
            throw new \InvalidArgumentException(
                "learningRate must be positive, got {$this->learningRate}."
            );
        }

        if ($this->cost <= 0.0) {
            throw new \InvalidArgumentException(
                "cost (C) must be positive, got {$this->cost}."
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
                'LinearSVC needs at least two distinct classes in the targets.'
            );
        }

        mt_srand($this->seed);

        // Standardize internally - margins are meaningless otherwise.
        $this->computeFeatureStats($samples);
        $standardized = array_map($this->standardizeRow(...), $samples);

        $this->models = [];

        if (count($this->classes) === 2) {
            // Binary: second class seen = positive side (+1).
            $labels = [];
            foreach ($targets as $target) {
                $labels[] = $target === $this->classes[1] ? 1.0 : -1.0;
            }

            $this->models[1] = $this->fitOneClass($standardized, $labels);
        } else {
            // Multiclass: one-vs-rest, one model per class.
            foreach ($this->classes as $classIndex => $class) {
                $labels = [];
                foreach ($targets as $target) {
                    $labels[] = $target === $class ? 1.0 : -1.0;
                }

                $this->models[$classIndex] = $this->fitOneClass($standardized, $labels);
            }
        }

        $this->trained = true;

        return $this;
    }

    public function predict(array $samples): array
    {
        $this->assertTrained();

        $predictions = [];
        foreach ($samples as $sample) {
            $scores = $this->decisionScores($sample);
            $predictions[] = $this->classes[self::argmaxScore($scores)];
        }

        return $predictions;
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
     * Train one binary SVM with stochastic subgradient descent on
     * the hinge loss.
     *
     * @param array $standardized Standardized samples.
     * @param array<float> $labels +1.0 / -1.0 encoded targets.
     *
     * @return array{weights: array<float>, bias: float}
     */
    private function fitOneClass(array $standardized, array $labels): array
    {
        $sampleCount = count($standardized);
        $featureCount = count($standardized[0]);

        $weights = array_fill(0, $featureCount, 0.0);
        $bias = 0.0;

        for ($iteration = 0; $iteration < $this->maxIterations; $iteration++) {
            // Visit the points in random order each pass - that is
            // what makes this "stochastic" (reproducible via seed).
            $order = range(0, $sampleCount - 1);
            shuffle($order);

            foreach ($order as $i) {
                $sample = $standardized[$i];
                $y = $labels[$i];

                // Margin: distance from the boundary, signed by class.
                $margin = $y * (Math::dot($sample, $weights) + $bias);

                if ($margin < 1.0) {
                    // Misclassified, or sitting too close to the
                    // street: hinge loss is active. Push the line
                    // toward this point's correct side, scaled by C,
                    // while the weight decay keeps the street wide.
                    for ($j = 0; $j < $featureCount; $j++) {
                        $weights[$j] += $this->learningRate
                            * ($this->cost * $y * $sample[$j] - $weights[$j]);
                    }
                    $bias += $this->learningRate * $this->cost * $y;
                } else {
                    // Correctly classified AND comfortable: hinge
                    // loss ignores this point entirely - only the
                    // mild weight decay (widest-street pressure)
                    // applies.
                    for ($j = 0; $j < $featureCount; $j++) {
                        $weights[$j] -= $this->learningRate * $weights[$j];
                    }
                }
            }
        }

        return ['weights' => $weights, 'bias' => $bias];
    }

    /**
     * Raw decision scores of one sample per class (aligned with
     * classes()). The highest score wins; scores are NOT
     * probabilities.
     *
     * @return array<float>
     */
    private function decisionScores(array $sample): array
    {
        if (count($this->classes) === 2) {
            // The models are stored in standardized space; score the
            // sample there (the caller's raw input is standardized
            // invisibly, exactly like during training).
            $positive = Math::dot($this->standardizeRow($sample), $this->models[1]['weights'])
                + $this->models[1]['bias'];

            // Mirror the score for the negative class so argmax picks
            // classes[1] exactly when the point is on the positive
            // side of the line.
            return [-$positive, $positive];
        }

        $scores = [];
        foreach ($this->models as $classIndex => $model) {
            $scores[$classIndex] = Math::dot(
                $this->standardizeRow($sample),
                $model['weights']
            ) + $model['bias'];
        }

        return $scores;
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

    /**
     * Index of the largest value. Written locally (starting from
     * -INF) because raw decision scores are regularly ALL negative,
     * and a "smallest value" sentinel that is a tiny positive
     * number would make every negative score lose.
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
