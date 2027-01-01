<?php

declare(strict_types=1);

namespace ML\Regression;

use ML\Contracts\Regressor;
use ML\Support\Matrix;
use RuntimeException;

/**
 * Polynomial Regression - linear regression whose "line" is allowed to
 * BEND, by feeding it extra features that are powers of the originals.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * A straight line simply cannot follow a curve. If the true pattern is
 * "price grows faster and faster as the engine size grows", no straight
 * line will capture it. Polynomial regression's trick: give linear
 * regression extra made-up features - the squares, cubes and products
 * of the existing ones - and let it fit those.
 *
 * For a single feature x with degree 2, the model becomes:
 *
 *     prediction = w1*x + w2*x^2 + b
 *
 * which is still "just a weighted sum" (so linear regression can solve
 * it), but the x^2 term lets the line curve. With two features
 * [x1, x2] and degree 2, every monomial up to total degree 2 is added:
 *
 *     [x1, x2, x1^2, x1*x2, x2^2]
 *
 * and the fitted surface can now bend in any direction.
 *
 * ---------------------------------------------------------------------------
 * HOW IT LEARNS
 * ---------------------------------------------------------------------------
 * 1. Expand every row into all monomials with total degree between 1
 *    and `degree` (the degree-0 monomial is the constant 1, which the
 *    bias column already covers).
 * 2. Solve the expanded problem with the exact, one-shot normal
 *    equation - the same matrix formula plain linear regression uses.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Growth that accelerates (compound interest, reaction speeds)
 *   - Anything with a natural U-shape or curve (drug dose vs effect)
 *   - As a quick upgrade when LinearRegression systematically
 *     over- and under-predicts at the ends
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - DEGREE > 4 IS RARELY A GOOD IDEA. Two things explode:
 *     (a) the VALUES: x = 10 to the 5th power is 100,000, and matrix
 *         inversion gets numerically shaky;
 *     (b) the FEATURE COUNT: with 2 features and degree d there are
 *         roughly d*(d+3)/2 monomials, and it grows fast - with many
 *         features you quickly have more columns than rows, which is
 *         a recipe for memorizing noise (overfitting).
 *   - When the pattern is not smooth at all (decision trees handle
 *     that better)
 *   - When you need a CATEGORY, not a number (see ML\Classification)
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Fits curves, not just lines    | - Easy to overfit with high degree
 * + Still solved exactly (no      | - Extrapolation is wild: the curve
 *   iteration, no learning rate)   |   shoots up/down outside the
 * + Degree is a single clear knob  |   training range
 *                                  | - Explodes numerically for
 *                                  |   degree > 4 or large feature
 *                                  |   values
 */
final class PolynomialRegression implements Regressor
{
    /**
     * The learned weights, one per expanded monomial.
     */
    private array $weights = [];

    /**
     * The learned bias term.
     */
    private float $bias = 0.0;

    /**
     * The exponent tuples of the expanded monomials, e.g. for
     * features [x1, x2] and degree 2: [[1,0], [0,1], [2,0], [1,1], [0,2]].
     *
     * @var array<int, array<int, int>>
     */
    private array $monomials = [];

    private bool $trained = false;

    /**
     * @param int $degree The highest total power of features to add.
     *                    1 behaves exactly like plain linear
     *                    regression; 2 lets the line curve once.
     *                    Must be at least 1. Values above 4 are
     *                    possible but usually counterproductive
     *                    (see WHEN NOT TO USE IT above).
     */
    public function __construct(private readonly int $degree = 2)
    {
        if ($this->degree < 1) {
            throw new \InvalidArgumentException(
                "degree must be at least 1, got {$this->degree}."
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
        $featureCount = count($samples[0]);

        // Work out the monomial list once, then expand every row.
        $this->monomials = [];
        for ($total = 1; $total <= $this->degree; $total++) {
            foreach ($this->exponentTuples($total, $featureCount) as $tuple) {
                $this->monomials[] = $tuple;
            }
        }

        $design = [];
        foreach ($samples as $sample) {
            $design[] = array_merge(
                [1.0],
                array_map(floatval(...), $this->expand($sample))
            );
        }

        $designT = Matrix::transpose($design);
        $gram = Matrix::multiply($designT, $design);
        $moment = Matrix::multiply($designT, array_map(
            static fn (float $t): array => [$t],
            $targets
        ));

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
     * Predict for a single row: expand it to monomials, then take the
     * weighted sum plus bias.
     */
    public function predictSample(array $sample): float
    {
        $this->assertTrained();

        $sum = $this->bias;
        foreach ($this->expand($sample) as $j => $monomialValue) {
            $sum += $this->weights[$j] * $monomialValue;
        }

        return $sum;
    }

    public function isTrained(): bool
    {
        return $this->trained;
    }

    /**
     * The learned weights, one per expanded monomial (same order as
     * monomials(); for two features and degree 2 that order is
     * x1, x2, x1^2, x1*x2, x2^2).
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
     * The monomials the model actually uses, as exponent tuples, so
     * coefficients() can be interpreted. For features [x1, x2] and
     * degree 2 this returns [[1,0], [0,1], [2,0], [1,1], [0,2]],
     * meaning x1, x2, x1^2, x1*x2, x2^2.
     *
     * @return array<int, array<int, int>>
     */
    public function monomials(): array
    {
        $this->assertTrained();

        return $this->monomials;
    }

    /**
     * Expand one row into all monomials up to the chosen degree.
     *
     * @return array<int, float>
     */
    private function expand(array $sample): array
    {
        $values = array_map(floatval(...), $sample);

        $expanded = [];
        foreach ($this->monomials as $tuple) {
            $product = 1.0;
            foreach ($tuple as $j => $exponent) {
                for ($p = 0; $p < $exponent; $p++) {
                    $product *= $values[$j];
                }
            }
            $expanded[] = $product;
        }

        return $expanded;
    }

    /**
     * All exponent tuples (e1, ..., eN) whose sum is exactly $total,
     * ordered so higher powers of earlier features come first
     * (x1^2, then x1*x2, then x2^2).
     *
     * @return array<int, array<int, int>>
     */
    private function exponentTuples(int $total, int $featureCount): array
    {
        if ($featureCount === 1) {
            return [[$total]];
        }

        $tuples = [];
        for ($first = $total; $first >= 0; $first--) {
            foreach ($this->exponentTuples($total - $first, $featureCount - 1) as $rest) {
                $tuples[] = array_merge([$first], $rest);
            }
        }

        return $tuples;
    }

    private function assertTrained(): void
    {
        if (!$this->trained) {
            throw new RuntimeException('The model must be trained before predicting. Call train() first.');
        }
    }
}
