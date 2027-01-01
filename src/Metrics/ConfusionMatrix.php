<?php

declare(strict_types=1);

namespace ML\Metrics;

use ML\Support\Math;

/**
 * ConfusionMatrix - the table where every mistake gets a name.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Accuracy says "you were right 80% of the time" but stays silent
 * about the interesting 20%. The confusion matrix lays the mistakes
 * out cell by cell: rows are the TRUE classes, columns are the
 * PREDICTED classes, and each cell counts how often that
 * (true, predicted) pair happened:
 *
 *                 predicted cat   predicted dog
 *     true cat           3               1
 *     true dog           0               4
 *
 * Reading the story: 3 cats correctly kept as cats, 1 cat mislabeled
 * as a dog, every dog found. From these counts you can derive
 * precision, recall, F1 - everything Accuracy hides.
 *
 * Classes appear in FIRST-SEEN order (scanning the actual labels,
 * then the predicted ones), so the matrix layout is stable and
 * reproducible.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Every serious classification evaluation, especially with more
 *     than two classes or imbalanced data.
 *   - Debugging a model: the biggest off-diagonal cells tell you
 *     exactly WHICH classes are being confused.
 */
final class ConfusionMatrix
{
    /** Private constructor - this class must never be instantiated. */
    private function __construct()
    {
    }

    /**
     * Count every (true label, predicted label) pair.
     *
     *     compute(['cat', 'cat', 'dog'], ['cat', 'dog', 'dog'])
     *     -> ['cat' => ['cat' => 1, 'dog' => 1],
     *         'dog' => ['cat' => 0, 'dog' => 1]]
     *
     * @param array $actual    The true labels.
     * @param array $predicted The model's predictions, same length.
     *
     * @return array 2D array: matrix[trueLabel][predictedLabel] = count.
     *               Every class pair is present, so a zero count is an
     *               explicit 0, never a missing key.
     */
    public static function compute(array $actual, array $predicted): array
    {
        if ($actual === [] || count($actual) !== count($predicted)) {
            throw new \InvalidArgumentException(
                'compute() needs two non-empty arrays of the same length.'
            );
        }

        $actual = array_values($actual);
        $predicted = array_values($predicted);

        // Class order: first-seen across actual, then predicted.
        $classes = Math::unique(array_merge($actual, $predicted));

        // Start with an all-zero matrix so every cell exists.
        $matrix = [];
        foreach ($classes as $trueClass) {
            $matrix[$trueClass] = [];
            foreach ($classes as $predictedClass) {
                $matrix[$trueClass][$predictedClass] = 0;
            }
        }

        foreach ($actual as $i => $truth) {
            $matrix[$truth][$predicted[$i]]++;
        }

        return $matrix;
    }

    /**
     * Render a confusion matrix as an aligned text table - rows are
     * the true classes, columns the predicted ones. Handy for CLI
     * reports where a raw print_r() of nested arrays is unreadable.
     *
     *     prettyPrint(compute(['cat', 'dog'], ['cat', 'cat']))
     *          | cat | dog
     *      cat |   1 |   0
     *      dog |   1 |   0
     *
     * @param array $matrix A matrix as produced by compute().
     *
     * @return string Multi-line table; columns line up because every
     *                cell is padded to the width of its widest member.
     */
    public static function prettyPrint(array $matrix): string
    {
        if ($matrix === []) {
            return '(empty confusion matrix)';
        }

        $rowLabels = array_keys($matrix);
        $columnLabels = array_keys($matrix[$rowLabels[0]]);

        // Width of every column: must fit its header AND its cells.
        $widths = [];
        foreach ($columnLabels as $c => $label) {
            $width = strlen((string) $label);
            foreach ($rowLabels as $rowLabel) {
                $cell = $matrix[$rowLabel][$label] ?? 0;
                $width = max($width, strlen((string) $cell));
            }
            $widths[$c] = $width;
        }

        // Width of the row-label gutter on the left.
        $rowLabelWidth = 0;
        foreach ($rowLabels as $label) {
            $rowLabelWidth = max($rowLabelWidth, strlen((string) $label));
        }

        $lines = [];

        // Header row: empty corner, then one column per class.
        $header = str_repeat(' ', $rowLabelWidth) . ' |';
        foreach ($columnLabels as $c => $label) {
            $header .= ' ' . str_pad((string) $label, $widths[$c], ' ', STR_PAD_LEFT) . ' |';
        }
        $lines[] = $header;
        $lines[] = str_repeat('-', strlen($header));

        // One line per true class.
        foreach ($rowLabels as $rowLabel) {
            $line = str_pad((string) $rowLabel, $rowLabelWidth, ' ', STR_PAD_LEFT) . ' |';
            foreach ($columnLabels as $c => $label) {
                $cell = (string) ($matrix[$rowLabel][$label] ?? 0);
                $line .= ' ' . str_pad($cell, $widths[$c], ' ', STR_PAD_LEFT) . ' |';
            }
            $lines[] = $line;
        }

        return implode("\n", $lines);
    }
}
