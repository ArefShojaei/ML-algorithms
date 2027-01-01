<?php

declare(strict_types=1);

namespace ML\Metrics;

use ML\Support\Math;

/**
 * RegressionMetrics - the standard scores for models that predict
 * numbers.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Classifiers can simply count hits, but a price prediction of
 * 245,300 is never exactly right - it is CLOSE or FAR. These metrics
 * turn "how far off" into a single number; pick the one whose
 * behavior matches your problem:
 *
 *   - MSE punishes big misses super-linearly (a 4x bigger error
 *     counts 16x) - use it when large mistakes are disproportionately
 *     expensive.
 *   - RMSE is the square root of MSE: same preferences, but expressed
 *     in the target's own unit ("off by about 2,300 euros" instead
 *     of "5.3 million euros squared").
 *   - MAE treats every euro of error equally - robust, no squaring,
 *     but ignores that some mistakes are worse than others.
 *   - R² compares your model against the dumbest possible baseline:
 *     always predicting the average.
 *   - MAPE expresses the error as a percentage of each true value,
 *     which makes it comparable across scales.
 *
 * All five are computed on pairs (actual, predicted) of equal length.
 */
final class RegressionMetrics
{
    /** Private constructor - this class must never be instantiated. */
    private function __construct()
    {
    }

    /**
     * Mean Squared Error: the average of the squared differences
     * between predictions and truth.
     *
     * The unit is the target's unit SQUARED (euros x euros), which is
     * hard to picture - that is what RMSE is for. What MSE is good
     * at: being the quantity gradient descent actually minimizes.
     *
     * @param array $actual    The true values.
     * @param array $predicted The model's predictions, same length.
     *
     * @return float 0.0 means every prediction was perfect.
     */
    public static function mse(array $actual, array $predicted): float
    {
        self::assertValidPair($actual, $predicted);

        $squaredErrors = [];
        foreach (array_values($actual) as $i => $truth) {
            $difference = (float) $truth - (float) $predicted[$i];
            $squaredErrors[] = $difference ** 2;
        }

        return Math::mean($squaredErrors);
    }

    /**
     * Root Mean Squared Error: the square root of MSE.
     *
     * Same "big mistakes count extra" behavior as MSE, but expressed
     * in the SAME UNIT as the target: an RMSE of 2300 on house prices
     * reads as "typically off by about 2,300 euros".
     *
     * @return float In the target's unit; 0.0 means perfect.
     */
    public static function rmse(array $actual, array $predicted): float
    {
        return sqrt(self::mse($actual, $predicted));
    }

    /**
     * Mean Absolute Error: the average size of the miss, no squaring.
     *
     * Every unit of error counts exactly once, so one wild outlier
     * cannot dominate the score the way it does in MSE. Unit: the
     * target's own unit.
     *
     * @return float In the target's unit; 0.0 means perfect.
     */
    public static function mae(array $actual, array $predicted): float
    {
        self::assertValidPair($actual, $predicted);

        $absoluteErrors = [];
        foreach (array_values($actual) as $i => $truth) {
            $absoluteErrors[] = abs((float) $truth - (float) $predicted[$i]);
        }

        return Math::mean($absoluteErrors);
    }

    /**
     * R-squared (coefficient of determination): how much better the
     * model is than always predicting the average of the data.
     *
     * In words:
     *   1.0     = perfect predictions
     *   0.0     = no better than always predicting the average
     *   negative = worse than that baseline - the model is actively
     *             harmful and you should be suspicious
     *
     * Edge case: when the actual values are all identical, the
     * "variance to explain" is zero and R-squared is mathematically
     * undefined; by convention this returns 1.0 for a perfect fit and
     * 0.0 otherwise.
     *
     * @return float Typically between 0.0 and 1.0, but can go
     *               arbitrarily negative.
     */
    public static function r2Score(array $actual, array $predicted): float
    {
        self::assertValidPair($actual, $predicted);

        $actual = array_map(floatval(...), $actual);
        $mean = Math::mean($actual);

        $totalVariation = 0.0; // what a constant-average model gets wrong
        $residualVariation = 0.0; // what OUR model gets wrong

        foreach ($actual as $i => $truth) {
            $totalVariation += ($truth - $mean) ** 2;
            $residualVariation += ($truth - (float) $predicted[$i]) ** 2;
        }

        if ($totalVariation < 1e-12) {
            return $residualVariation < 1e-12 ? 1.0 : 0.0;
        }

        return 1.0 - $residualVariation / $totalVariation;
    }

    /**
     * Mean Absolute Percentage Error: the average miss as a percentage
     * of each true value.
     *
     * "15.0" means the predictions are typically off by 15 percent -
     * which makes scores comparable across products measured in very
     * different units. Pairs whose actual value is 0 are skipped
     * (a percentage of zero is undefined); if no valid pairs remain,
     * 0.0 is returned.
     *
     * @return float A percentage (0.0 = perfect), NOT a 0..1 fraction.
     */
    public static function mape(array $actual, array $predicted): float
    {
        self::assertValidPair($actual, $predicted);

        $percentageErrors = [];
        foreach (array_values($actual) as $i => $truth) {
            $truth = (float) $truth;
            if (abs($truth) < 1e-12) {
                continue;
            }
            $percentageErrors[] = abs($truth - (float) $predicted[$i]) / abs($truth);
        }

        if ($percentageErrors === []) {
            return 0.0;
        }

        return Math::mean($percentageErrors) * 100.0;
    }

    /**
     * Both arrays must be non-empty and of the same length - one
     * prediction per truth, or the scores are meaningless.
     */
    private static function assertValidPair(array $actual, array $predicted): void
    {
        if ($actual === [] || count($actual) !== count($predicted)) {
            throw new \InvalidArgumentException(
                'Metrics need two non-empty arrays of the same length.'
            );
        }
    }
}
