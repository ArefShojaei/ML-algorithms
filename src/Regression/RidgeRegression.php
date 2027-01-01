<?php

declare(strict_types=1);

namespace ML\Regression;

use ML\Contracts\Regressor;
use ML\Support\Matrix;
use RuntimeException;

/**
 * Ridge Regression - linear regression with a complexity penalty, so the
 * model learns to be careful instead of memorizing noise.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Plain linear regression finds the weights that fit the training data
 * perfectly - and that is exactly its weakness. When two features carry
 * almost the same information (say "house size" and "number of rooms")
 * or when there are many features, the plain solution can pick wild,
 * huge weights that cancel each other out: +1000 for size and -999 for
 * rooms. The predictions look fine on the training data, but the model
 * has memorized noise and will fail on new data.
 *
 * Ridge keeps the same "best line through the points" idea, but adds a
 * simple rule to the learning: every weight also COSTS something. The
 * model therefore fits the data well while keeping the weights as small
 * as possible. The `alpha` knob controls how expensive weights are:
 *
 *     alpha = 0   -> plain linear regression (penalty off)
 *     small alpha -> mild shrinkage
 *     big alpha   -> weights are squeezed hard toward zero
 *
 * ---------------------------------------------------------------------------
 * HOW IT LEARNS
 * ---------------------------------------------------------------------------
 * Same one-shot matrix formula as plain linear regression (the "normal
 * equation"), with one small change. Instead of solving
 *
 *     (X^T X) w = X^T y
 *
 * ridge solves
 *
 *     (X^T X + P) w = X^T y
 *
 * where P is a penalty matrix: zeros for the bias (the bias is just the
 * average level, shrinking it makes no sense) and `alpha` added on the
 * diagonal for every feature weight. Adding a bit of alpha to the
 * diagonal also makes the matrix invertible even when features are
 * duplicated or heavily correlated - a case where plain regression
 * simply crashes.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Features are correlated with each other (very common in real data)
 *   - Many features relative to the number of samples
 *   - Plain LinearRegression produced huge, unstable coefficients
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - When you need a CATEGORY, not a number (see ML\Classification)
 *   - When the relationship is curved (see PolynomialRegression)
 *
 * HOW TO PICK ALPHA
 * ---------------------------------------------------------------------------
 * There is no single right answer, so try a few values - 0.1, 1 and 10
 * are a good starting ladder - and keep the one that predicts best on
 * data the model did NOT train on (a validation set). Bigger alpha =
 * simpler model; smaller alpha = model closer to plain regression.
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Handles correlated features    | - One more knob (alpha) to choose
 * + Weights stay small and stable  | - Shrinks even useful weights a bit
 * + Alpha = 0 gives EXACTLY plain  | - Still only captures LINEAR
 *   linear regression              |   patterns
 */
final class RidgeRegression implements Regressor
{
    /**
     * The learned weights (one per feature).
     */
    private array $weights = [];

    /**
     * The learned bias (where the line crosses the y axis).
     */
    private float $bias = 0.0;

    private bool $trained = false;

    /**
     * @param float $alpha How strongly weights are shrunk toward zero.
     *                     0 turns ridge into plain linear regression;
     *                     larger values squeeze the weights harder.
     *                     Must be zero or positive.
     */
    public function __construct(private readonly float $alpha = 1.0)
    {
        if ($this->alpha < 0.0) {
            throw new \InvalidArgumentException(
                "alpha must be zero or positive, got {$this->alpha}."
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

        $targets = array_map(floatval(...), $targets);

        // Prepend a 1.0 column so the bias is learned like a weight.
        $design = [];
        foreach ($samples as $sample) {
            $design[] = array_merge([1.0], array_map(floatval(...), $sample));
        }

        $designT = Matrix::transpose($design);
        $gram = Matrix::multiply($designT, $design);
        $moment = Matrix::multiply($designT, array_map(
            static fn (float $t): array => [$t],
            $targets
        ));

        // The ridge trick: add the penalty only to the FEATURE weights.
        // The top-left cell is the bias column, so it stays unpenalized.
        for ($i = 1; $i < count($gram); $i++) {
            $gram[$i][$i] += $this->alpha;
        }

        $solution = Matrix::multiply(Matrix::inverse($gram), $moment);

        $this->bias = $solution[0][0];
        $this->weights = [];
        foreach (array_slice($solution, 1) as $row) {
            $this->weights[] = $row[0];
        }

        $this->trained = true;

        return $this;
    }

    public function predict(array $samples): array
    {
        $this->assertTrained();

        return array_map(
            fn (array $sample): float => $this->predictSample($sample),
            $samples
        );
    }

    /**
     * Predict for a single row: weights . features + bias.
     */
    public function predictSample(array $sample): float
    {
        $this->assertTrained();

        $sum = $this->bias;
        foreach (array_values($sample) as $j => $value) {
            $sum += $this->weights[$j] * (float) $value;
        }

        return $sum;
    }

    public function isTrained(): bool
    {
        return $this->trained;
    }

    /**
     * The learned weights, one per feature. Compared with plain
     * LinearRegression, these stay small and stable - that is the
     * whole point of the ridge penalty.
     */
    public function coefficients(): array
    {
        $this->assertTrained();

        return $this->weights;
    }

    /**
     * The learned bias term (not shrunk by the penalty).
     */
    public function intercept(): float
    {
        $this->assertTrained();

        return $this->bias;
    }

    private function assertTrained(): void
    {
        if (!$this->trained) {
            throw new RuntimeException('The model must be trained before predicting. Call train() first.');
        }
    }
}
