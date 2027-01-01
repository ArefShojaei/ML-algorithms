<?php

declare(strict_types=1);

namespace ML\Metrics;

/**
 * Accuracy - the simplest classifier score: "how often were we right?"
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Count the predictions that exactly match the truth, divide by the
 * number of predictions. 0.75 means: right 3 times out of 4. It is
 * the first number everyone understands, which makes it a good
 * headline - but a misleading one on its own.
 *
 * ---------------------------------------------------------------------------
 * WHY ACCURACY ALONE MISLEADS
 * ---------------------------------------------------------------------------
 * Accuracy ignores WHICH mistakes were made, and it is dominated by
 * the most common class. Suppose only 1% of emails are spam. A model
 * that lazily answers "no" to everything - it never even looks at the
 * email - is 99% accurate while being completely useless: it catches
 * no spam at all. On imbalanced data like that, always check
 * precision, recall and the confusion matrix
 * (see ConfusionMatrix and ClassificationReport), which expose what
 * accuracy hides.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Quick sanity checks and roughly balanced classes.
 *   - When every mistake costs about the same.
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - Imbalanced classes (fraud, disease, churn): the score looks
 *     great while the interesting class is ignored.
 *   - When false alarms and misses have very different costs.
 */
final class Accuracy
{
    /** Private constructor - this class must never be instantiated. */
    private function __construct()
    {
    }

    /**
     * The fraction of predictions that exactly match the truth.
     *
     *     score(['a', 'b', 'a'], ['a', 'b', 'b'])  ->  2 / 3
     *
     * Labels are compared strictly (===): 1 and "1" are different
     * labels, so encode both sides the same way.
     *
     * @param array $actual    The true labels.
     * @param array $predicted The model's predictions, same length.
     *
     * @return float Between 0.0 (all wrong) and 1.0 (all right).
     */
    public static function score(array $actual, array $predicted): float
    {
        if ($actual === [] || count($actual) !== count($predicted)) {
            throw new \InvalidArgumentException(
                'score() needs two non-empty arrays of the same length.'
            );
        }

        $actual = array_values($actual);
        $predicted = array_values($predicted);

        $correct = 0;
        foreach ($actual as $i => $truth) {
            if ($truth === $predicted[$i]) {
                $correct++;
            }
        }

        return $correct / count($actual);
    }
}
