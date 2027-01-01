<?php

declare(strict_types=1);

namespace ML\Metrics;

use ML\Support\Math;

/**
 * ClassificationReport - accuracy plus the per-class numbers that
 * actually explain it.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * One call produces the full scoreboard of a classification: overall
 * accuracy, macro-averaged precision / recall / F1, and a per-class
 * breakdown. All plain words, using a spam-filter running example:
 *
 *   PRECISION - of everything we flagged as spam, how much really was
 *   spam? Low precision means the spam folder is polluted: real mail
 *   is being thrown away with the junk.
 *
 *   RECALL - of all the spam that arrived, how much did we catch?
 *   Low recall means junk still sneaks into the inbox.
 *
 *   F1 - the balance of the two: the harmonic mean of precision and
 *   recall. The harmonic mean punishes lopsided scores: precision 1.0
 *   with recall 0.01 gives F1 of about 0.02, not 0.5 - you cannot
 *   compensate for catching almost nothing by being very careful.
 *
 *   SUPPORT - how many true examples of the class exist in the data.
 *   A class with support 3 should not drive your decisions the way a
 *   class with support 3,000 does.
 *
 *   MACRO - the plain average across classes. Every class counts
 *   equally, so the rare "spam" class matters as much as the common
 *   "not spam" one - exactly what plain accuracy gets wrong.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Any classification evaluation beyond a headline accuracy.
 *   - Imbalanced problems where one class dominates the data.
 *
 * Divisions that would be undefined (e.g. precision for a class that
 * was never predicted, recall for a class with no true examples)
 * gracefully return 0.0 instead of crashing.
 */
final class ClassificationReport
{
    /** Private constructor - this class must never be instantiated. */
    private function __construct()
    {
    }

    /**
     * Compute the full scoreboard in one pass.
     *
     *     generate($actual, $predicted)
     *     -> ['accuracy'        => 0.67,
     *         'macro_precision' => 0.44,
     *         'macro_recall'    => 0.56,
     *         'macro_f1'        => 0.49,
     *         'per_class'       => [
     *             'cat' => ['precision' => ..., 'recall' => ...,
     *                       'f1' => ..., 'support' => 3],
     *             ...]]
     *
     * @param array $actual    The true labels.
     * @param array $predicted The model's predictions, same length.
     *
     * @return array{
     *     accuracy: float,
     *     macro_precision: float,
     *     macro_recall: float,
     *     macro_f1: float,
     *     per_class: array<string, array{precision: float, recall: float, f1: float, support: int}>
     * }
     */
    public static function generate(array $actual, array $predicted): array
    {
        if ($actual === [] || count($actual) !== count($predicted)) {
            throw new \InvalidArgumentException(
                'generate() needs two non-empty arrays of the same length.'
            );
        }

        $matrix = ConfusionMatrix::compute($actual, $predicted);
        $classes = array_keys($matrix);

        $perClass = [];
        $precisions = [];
        $recalls = [];
        $f1s = [];

        foreach ($classes as $class) {
            // True positives sit on the diagonal of the matrix.
            $truePositives = $matrix[$class][$class];

            // Everything predicted as this class (column sum) and
            // everything that truly is this class (row sum).
            $predictedAsClass = 0;
            $trueOfClass = 0;
            foreach ($classes as $other) {
                $predictedAsClass += $matrix[$other][$class];
                $trueOfClass += $matrix[$class][$other];
            }

            // Guard the divisions: no predictions for the class ->
            // precision 0.0 by convention; no true examples -> recall
            // 0.0; both zero -> F1 0.0.
            $precision = $predictedAsClass > 0
                ? $truePositives / $predictedAsClass
                : 0.0;
            $recall = $trueOfClass > 0
                ? $truePositives / $trueOfClass
                : 0.0;
            $f1 = ($precision + $recall) > 0.0
                ? 2.0 * $precision * $recall / ($precision + $recall)
                : 0.0;

            $perClass[$class] = [
                'precision' => $precision,
                'recall' => $recall,
                'f1' => $f1,
                'support' => $trueOfClass,
            ];

            $precisions[] = $precision;
            $recalls[] = $recall;
            $f1s[] = $f1;
        }

        return [
            'accuracy' => Accuracy::score($actual, $predicted),
            'macro_precision' => Math::mean($precisions),
            'macro_recall' => Math::mean($recalls),
            'macro_f1' => Math::mean($f1s),
            'per_class' => $perClass,
        ];
    }
}
