<?php

declare(strict_types=1);

namespace ML\Regression;

use ML\Contracts\Regressor;
use ML\Support\Math;
use ML\Support\Matrix;
use RuntimeException;

/**
 * Linear Regression - predict a NUMBER from features, by drawing the
 * best straight line (or flat plane) through your data.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Imagine plotting house sizes (x) against prices (y) on paper and
 * drawing the straight line that follows the points as closely as
 * possible. Once the line is drawn, you can read the price of ANY
 * size just by following the line. That is linear regression:
 *
 *     prediction = w1 * feature1 + w2 * feature2 + ... + b
 *
 * The model "learns" the weights (w) and the bias (b) that make its
 * predictions as close as possible to the real answers.
 *
 * ---------------------------------------------------------------------------
 * HOW IT LEARNS
 * ---------------------------------------------------------------------------
 * Two interchangeable strategies are implemented (Strategy pattern):
 *
 *   - 'normal-equation':  a closed-form formula that computes the
 *     PERFECT weights in one shot using matrix algebra. Exact, no
 *     tuning knobs - but needs to invert a matrix, which gets slow
 *     and fragile with many features.
 *
 *   - 'gradient-descent': starts with random weights and improves
 *     them step by step, like walking downhill in fog: feel the
 *     slope under your feet (the gradient) and take a small step
 *     downhill. With enough steps you reach the valley bottom (the
 *     best weights). Scales to huge datasets, but has knobs
 *     (learning rate, iterations) that need care.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - House price, salary, sales forecasting from numeric features
 *   - Any problem where "more input -> more output, roughly in proportion"
 *   - As a BASELINE: always try it first; it trains in milliseconds
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - When the relationship is clearly curved (use PolynomialRegression)
 *   - When features are perfectly duplicated (matrix inversion fails
 *     with the normal equation)
 *   - When you need to predict a CATEGORY, not a number (that is
 *     classification, see ML\Classification)
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Extremely fast to train        | - Only captures LINEAR patterns
 * + Weights are interpretable      | - Sensitive to outliers
 *   ("each square meter adds $x")  | - Struggles with collinear features
 * + No tuning needed (normal eq.)  |
 */
final class LinearRegression implements Regressor
{
    /**
     * The learned weights (one per feature).
     */
    private array $weights = [];

    /**
     * The learned bias (the value when all features are zero -
     * where the line crosses the y axis).
     */
    private float $bias = 0.0;

    /**
     * Column means, remembered when gradient descent internally
     * standardizes the features (see train()).
     */
    private array $featureMeans = [];

    /**
     * Column standard deviations, same purpose as featureMeans.
     */
    private array $featureStddevs = [];

    private bool $trained = false;

    /**
     * @param float  $learningRate  How big each gradient-descent step is.
     *                              Too big -> the model overshoots and
     *                              diverges; too small -> learning is slow.
     *                              Ignored by the 'normal-equation' solver.
     * @param int    $maxIterations How many gradient-descent steps to take.
     *                              Ignored by the 'normal-equation' solver.
     * @param string $solver        'normal-equation' (default, exact) or
     *                              'gradient-descent' (iterative, scales).
     */
    public function __construct(
        private readonly float $learningRate = 0.1,
        private readonly int $maxIterations = 1000,
        private readonly string $solver = 'normal-equation'
    ) {
        if (!in_array($solver, ['normal-equation', 'gradient-descent'], true)) {
            throw new \InvalidArgumentException(
                "Unknown solver '{$solver}'. Use 'normal-equation' or 'gradient-descent'."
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

        match ($this->solver) {
            'normal-equation' => $this->trainWithNormalEquation($samples, $targets),
            'gradient-descent' => $this->trainWithGradientDescent($samples, $targets),
        };

        $this->trained = true;

        return $this;
    }

    public function predict(array $samples): array
    {
        $this->assertTrained();

        return array_map(fn (array $sample): float => $this->predictSample($sample), $samples);
    }

    /**
     * Predict for a single row - the heart of the model:
     * weights . features + bias.
     */
    public function predictSample(array $sample): float
    {
        $this->assertTrained();

        return Math::dot($sample, $this->weights) + $this->bias;
    }

    public function isTrained(): bool
    {
        return $this->trained;
    }

    /**
     * The learned weights, one per feature. Large positive weight =
     * strong positive influence on the prediction, and so on.
     */
    public function coefficients(): array
    {
        $this->assertTrained();

        return $this->weights;
    }

    /**
     * The learned bias term.
     */
    public function intercept(): float
    {
        $this->assertTrained();

        return $this->bias;
    }

    /**
     * Exact, one-shot solution via the normal equation:
     *
     *     w = (X^T X)^-1 X^T y
     *
     * where a column of ones is prepended to X so the bias is
     * computed together with the weights.
     */
    private function trainWithNormalEquation(array $samples, array $targets): void
    {
        $targets = array_map(floatval(...), $targets);

        // Prepend a 1.0 column so the bias is learned like a weight.
        $design = [];
        foreach ($samples as $sample) {
            $design[] = array_merge([1.0], array_map(floatval(...), $sample));
        }

        $designT = Matrix::transpose($design);
        $gram = Matrix::multiply($designT, $design);
        $moment = Matrix::multiply($designT, array_map(static fn ($t): array => [(float) $t], $targets));

        $solution = Matrix::multiply(Matrix::inverse($gram), $moment);

        $this->bias = $solution[0][0];
        $this->weights = [];
        foreach (array_slice($solution, 1) as $row) {
            $this->weights[] = $row[0];
        }
    }

    /**
     * Iterative solution via gradient descent. Features are
     * standardized internally (mean 0, std 1) because gradient
     * descent converges badly when one feature is measured in
     * thousands and another in fractions - predict() applies the
     * same standardization, so the caller never notices.
     */
    private function trainWithGradientDescent(array $samples, array $targets): void
    {
        $targets = array_map(floatval(...), $targets);
        $featureCount = count($samples[0]);

        $this->computeFeatureStats($samples);

        $standardized = array_map($this->standardizeRow(...), $samples);

        $this->weights = array_fill(0, $featureCount, 0.0);
        $this->bias = 0.0;

        $sampleCount = count($standardized);

        for ($iteration = 0; $iteration < $this->maxIterations; $iteration++) {
            $weightGradients = array_fill(0, $featureCount, 0.0);
            $biasGradient = 0.0;

            // Accumulate "how wrong and in which direction" over all samples.
            foreach ($standardized as $i => $sample) {
                $error = Math::dot($sample, $this->weights) + $this->bias - $targets[$i];

                for ($j = 0; $j < $featureCount; $j++) {
                    $weightGradients[$j] += $error * $sample[$j];
                }
                $biasGradient += $error;
            }

            // Take one small step downhill (averaged over the samples).
            for ($j = 0; $j < $featureCount; $j++) {
                $this->weights[$j] -= $this->learningRate * $weightGradients[$j] / $sampleCount;
            }
            $this->bias -= $this->learningRate * $biasGradient / $sampleCount;
        }

        // The descent ran on standardized features; translate the
        // weights back to the ORIGINAL scale so both solvers expose
        // identical, human-readable coefficients:
        //
        //     y = w_s * (x - mean) / std + b_s
        //       = (w_s / std) * x + (b_s - w_s * mean / std)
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
            $column = array_map(static fn (array $row) => (float) $row[$j], $samples);
            $this->featureMeans[$j] = Math::mean($column);
            $this->featureStddevs[$j] = Math::stddev($column);
        }
    }

    /**
     * (value - mean) / std  for one row; a std of zero means the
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
