<?php

declare(strict_types=1);

namespace ML\ModelSelection;

use ML\Contracts\Classifier;
use ML\Contracts\Estimator;
use ML\Metrics\Accuracy;
use ML\Metrics\RegressionMetrics;
use ML\Support\Math;

/**
 * CrossValidator - k-fold cross validation: judge a model on every
 * slice of the data, not just one lucky slice.
 *
 * ---------------------------------------------------------------------------
 * WHY K-FOLD?
 * ---------------------------------------------------------------------------
 * A single train/test split can flatter or slander a model depending
 * on which rows happened to land in the test slice - with a small
 * dataset that is a real risk. K-fold removes the luck:
 *
 *   1. The data is shuffled and cut into k blocks ("folds") of
 *      near-equal size.
 *   2. The blocks take turns being the test set: for each round, the
 *      model is trained from scratch on the other k-1 blocks and
 *      scored on the current one.
 *   3. The k scores are summarized by their mean (how good the model
 *      is, on average) and their standard deviation (how much the
 *      score depends on which slice you judge it on - a telltale of
 *      instability).
 *
 * Every sample is used for both training and testing across the
 * rounds, so no data is wasted on a single hold-out - which is why
 * k-fold gives a more reliable score on small datasets. The price is
 * simple: the model is trained k times instead of once, so expect
 * roughly k-times the training cost.
 *
 * ---------------------------------------------------------------------------
 * IMPORTANT: THE ESTIMATOR IS A PROTOTYPE
 * ---------------------------------------------------------------------------
 * The estimator you pass in is NEVER trained directly. Each fold
 * trains a CLONE of it from scratch, so the object you passed keeps
 * its fresh, untrained state. Pass a freshly-constructed, untrained
 * model (with all its settings), not a model that has already seen
 * data - fold models must learn only from their fold's training
 * block, or the validation is leaked and worthless.
 *
 * The default metric is accuracy when the estimator is a Classifier
 * and R-squared otherwise; pass your own callable - it receives
 * (actualTargets, predictedTargets) and returns a float.
 */
final class CrossValidator
{
    /** Private constructor - this class must never be instantiated. */
    private function __construct()
    {
    }

    /**
     * Run k-fold validation and summarize the per-fold scores.
     *
     *     validate(new LinearRegression(), $x, $y, folds: 5, seed: 42)
     *     -> ['scores' => [0.99, 1.0, ...],   // one score per fold
     *         'mean'   => 0.998,              // average score
     *         'std'    => 0.001]              // score spread across folds
     *
     * @param Estimator    $estimator A FRESH, untrained prototype. It is
     *                                never trained directly - each fold
     *                                trains a clone of it.
     * @param array        $samples   Rows to validate on.
     * @param array        $targets   One target per row.
     * @param int          $folds     Number of blocks to rotate through
     *                                (k), between 2 and the sample count.
     * @param callable|null $metric   Scorer: fn(array $actual,
     *                                array $predicted): float. Defaults
     *                                to accuracy for classifiers, R²
     *                                for everything else.
     * @param int|null     $seed      Shuffle seed for reproducible folds.
     *
     * @return array{
     *     scores: array<int, float>,
     *     mean: float,
     *     std: float
     * }
     */
    public static function validate(
        Estimator $estimator,
        array $samples,
        array $targets,
        int $folds = 5,
        ?callable $metric = null,
        ?int $seed = null
    ): array {
        if ($samples === [] || count($samples) !== count($targets)) {
            throw new \InvalidArgumentException(
                'validate() needs the same, non-zero number of samples and targets.'
            );
        }

        $count = count($samples);

        if ($folds < 2) {
            throw new \InvalidArgumentException(
                "folds must be at least 2, got {$folds}."
            );
        }

        if ($folds > $count) {
            throw new \InvalidArgumentException(
                "folds ({$folds}) cannot exceed the number of samples ({$count})."
            );
        }

        // Default scorer: accuracy for classifiers, R² for regressors
        // and everything else.
        $metric ??= $estimator instanceof Classifier
            ? Accuracy::score(...)
            : RegressionMetrics::r2Score(...);

        $samples = array_values($samples);
        $targets = array_values($targets);

        // Shuffle row indices so fold membership is random (fully
        // reproducible when a seed is given).
        $indices = range(0, $count - 1);

        if ($seed !== null) {
            mt_srand($seed);
        }

        $randomPosition = [];
        foreach ($indices as $i) {
            $randomPosition[$i] = mt_rand() / mt_getrandmax();
        }
        usort($indices, static fn ($a, $b) => $randomPosition[$a] <=> $randomPosition[$b]);

        if ($seed !== null) {
            // Restore unseeded randomness so later code is unaffected.
            mt_srand((int) (microtime(true) * 1000));
        }

        // Deal the shuffled indices into k blocks, round-robin, so the
        // blocks differ in size by at most one row.
        $blocks = array_fill(0, $folds, []);
        foreach ($indices as $position => $index) {
            $blocks[$position % $folds][] = $index;
        }

        $scores = [];

        foreach ($blocks as $testIndices) {
            // The current block tests; every other block trains.
            $isTest = array_fill(0, $count, false);
            foreach ($testIndices as $index) {
                $isTest[$index] = true;
            }

            $trainSamples = [];
            $trainTargets = [];
            $testSamples = [];
            $testTargets = [];

            foreach ($indices as $index) {
                if ($isTest[$index]) {
                    $testSamples[] = $samples[$index];
                    $testTargets[] = $targets[$index];
                } else {
                    $trainSamples[] = $samples[$index];
                    $trainTargets[] = $targets[$index];
                }
            }

            // Clone the prototype: the caller's estimator stays fresh,
            // and this fold's model learns only from this fold's
            // training block.
            $model = clone $estimator;
            $model->train($trainSamples, $trainTargets);

            $predicted = $model->predict($testSamples);

            $scores[] = (float) $metric($testTargets, $predicted);
        }

        return [
            'scores' => $scores,
            'mean' => Math::mean($scores),
            'std' => Math::stddev($scores),
        ];
    }
}
