<?php

declare(strict_types=1);

namespace ML\Classification;

use ML\Contracts\Classifier;
use ML\Support\Math;
use RuntimeException;

/**
 * Perceptron - the 1957 ancestor of neural networks: a single
 * "neuron" that learns a straight line (or flat plane) separating
 * two classes.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Picture points on a 2D sheet: circles for one class, crosses for
 * the other. The perceptron searches for a straight line with all
 * circles on one side and all crosses on the other. Such data is
 * called LINEARLY SEPARABLE. The learned line is described by a
 * weight vector and a bias, and a new point is classified by which
 * side of the line it lands on.
 *
 * Historically this tiny model started the whole neural-network
 * field: its "adjust the weights a little when wrong" idea is, at its
 * core, the same rule modern networks still use - just stacked in
 * many layers.
 *
 * ---------------------------------------------------------------------------
 * HOW IT LEARNS
 * ---------------------------------------------------------------------------
 * Internally the two classes are encoded as +1 and -1. The model
 * starts with all-zero weights and walks through the training points
 * again and again:
 *
 *   - If a point is on the WRONG side of the current line (or exactly
 *     on it), the line is nudged toward that point:
 *         w += learningRate * y * x,   b += learningRate * y
 *     (y is +1 or -1, so the nudge always pulls toward the right side.)
 *   - If the point is already correct, nothing happens.
 *
 * If the data IS linearly separable, this provably stops making
 * mistakes after finitely many updates. If it is NOT separable, the
 * poor thing never settles - it keeps shuffling the line forever,
 * chasing points it can never all satisfy. That is exactly why
 * maxIterations exists: it is the safety net that forces the loop to
 * end and return the best line found so far.
 *
 * Features are standardized internally (mean 0, std 1), which makes
 * the nudges well-scaled; predict() applies the same
 * standardization invisibly.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Learning how neural networks work - it is the clearest possible
 *     teaching example of "weights adjusted by mistakes"
 *   - Small, clearly separable two-class problems
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - More than TWO classes: it refuses (it only knows one line).
 *     Use LogisticRegression, which handles multiclass automatically.
 *   - Not clearly separable data: use LogisticRegression (its
 *     probabilities degrade gracefully) or LinearSVC (it tolerates
 *     misfits by design).
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Tiny, fast, easy to explain    | - Binary problems only
 * + Guaranteed to converge on      | - Only learns linearly
 *   separable data                 |   separable data
 * + The seed of every neural       | - Never settles on messy
 *   network - great for learning   |   (non-separable) data
 */
final class Perceptron implements Classifier
{
    /**
     * The learned weights, in the ORIGINAL feature scale.
     *
     * @var array<float>
     */
    private array $weights = [];

    /**
     * The learned bias, in the original feature scale.
     */
    private float $bias = 0.0;

    /**
     * The two class labels in first-seen order; the second one is
     * encoded as +1 (the positive side of the line).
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
     * @param float $learningRate  How far the line is nudged per mistake.
     * @param int   $maxIterations How many passes over the training set
     *                             to make at most. The safety net for
     *                             non-separable data (see above).
     * @param int   $seed          Reproducibility seed. The classic
     *                             update rule is deterministic, but the
     *                             seed is kept for API consistency with
     *                             the other models.
     */
    public function __construct(
        private readonly float $learningRate = 0.1,
        private readonly int $maxIterations = 1000,
        private readonly int $seed = 42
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

        if (count($this->classes) > 2) {
            throw new \InvalidArgumentException(
                'Perceptron is strictly a two-class model, got '
                . count($this->classes)
                . ' classes. Use LogisticRegression instead - it handles'
                . ' multiple classes automatically.'
            );
        }

        if (count($this->classes) < 2) {
            throw new \InvalidArgumentException(
                'Perceptron needs exactly two distinct classes in the targets.'
            );
        }

        mt_srand($this->seed);

        // Standardize internally, like LinearRegression does.
        $this->computeFeatureStats($samples);
        $standardized = array_map($this->standardizeRow(...), $samples);

        // Encode the SECOND class seen as +1, the first as -1.
        $labels = [];
        foreach ($targets as $target) {
            $labels[] = $target === $this->classes[1] ? 1.0 : -1.0;
        }

        $featureCount = count($standardized[0]);
        $this->weights = array_fill(0, $featureCount, 0.0);
        $this->bias = 0.0;

        for ($iteration = 0; $iteration < $this->maxIterations; $iteration++) {
            $mistakes = 0;

            foreach ($standardized as $i => $sample) {
                $y = $labels[$i];

                // Wrong side of the line (or sitting on it)?
                if ($y * (Math::dot($sample, $this->weights) + $this->bias) <= 0.0) {
                    // Nudge the line toward this point.
                    for ($j = 0; $j < $featureCount; $j++) {
                        $this->weights[$j] += $this->learningRate * $y * $sample[$j];
                    }
                    $this->bias += $this->learningRate * $y;

                    $mistakes++;
                }
            }

            // A full pass without mistakes: the line separates the
            // data, so we are done.
            if ($mistakes === 0) {
                break;
            }
        }

        $this->translateBackToOriginalScale();

        $this->trained = true;

        return $this;
    }

    public function predict(array $samples): array
    {
        $this->assertTrained();

        return array_map(
            fn (array $sample): mixed => $this->predictSample($sample),
            $samples
        );
    }

    public function isTrained(): bool
    {
        return $this->trained;
    }

    /**
     * The two class labels, in first-seen order. The second one
     * (classes()[1]) is the positive side of the learned line.
     */
    public function classes(): array
    {
        $this->assertTrained();

        return $this->classes;
    }

    /**
     * Classify one sample: positive side of the line (+1 side) ->
     * the second class, negative side -> the first class.
     */
    private function predictSample(array $sample): mixed
    {
        $sum = $this->bias;
        foreach (array_values($sample) as $j => $value) {
            $sum += $this->weights[$j] * (float) $value;
        }

        return $sum >= 0.0 ? $this->classes[1] : $this->classes[0];
    }

    /**
     * The update rule ran on standardized features; translate the
     * weights back to the ORIGINAL scale (the same algebraic identity
     * LinearRegression uses) so predict() works on raw inputs and
     * the sign of the score is unchanged.
     */
    private function translateBackToOriginalScale(): void
    {
        $rawBias = $this->bias;

        foreach ($this->weights as $j => $standardizedWeight) {
            $std = $this->featureStddevs[$j];
            $mean = $this->featureMeans[$j];

            if ($std > 1e-12) {
                $this->weights[$j] = $standardizedWeight / $std;
                $rawBias -= $standardizedWeight * $mean / $std;
            } else {
                // Constant column: contributes nothing.
                $this->weights[$j] = 0.0;
            }
        }

        $this->bias = $rawBias;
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
