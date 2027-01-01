<?php

declare(strict_types=1);

use ML\Metrics\Accuracy;
use ML\Metrics\ClassificationReport;
use ML\Metrics\ConfusionMatrix;
use ML\Metrics\RegressionMetrics;

/*
 * Tests for the metrics classes. Expected values are hand-computed
 * so the formulas are verified against pen and paper, not against
 * themselves.
 */

test('Accuracy counts the fraction of exact matches', function () {
    assertClose(0.75, Accuracy::score(['a', 'b', 'a', 'b'], ['a', 'b', 'b', 'b']));
    assertClose(1.0, Accuracy::score(['x'], ['x']));
    assertClose(0.0, Accuracy::score(['x'], ['y']));
});

test('Accuracy rejects empty or mismatched input', function () {
    try {
        Accuracy::score([], []);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'non-empty'));
    }

    try {
        Accuracy::score(['a'], ['a', 'b']);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'same length'));
    }
});

test('ConfusionMatrix computes counts with first-seen class order', function () {
    $actual = ['cat', 'cat', 'cat', 'dog', 'dog', 'bird'];
    $predicted = ['cat', 'dog', 'cat', 'dog', 'dog', 'cat'];

    $matrix = ConfusionMatrix::compute($actual, $predicted);

    // Class order: cat, dog, bird (first-seen in the actual labels).
    assertEqual(['cat', 'dog', 'bird'], array_keys($matrix));
    assertEqual(['cat', 'dog', 'bird'], array_keys($matrix['cat']));

    // Hand-counted cells.
    assertEqual(2, $matrix['cat']['cat']);
    assertEqual(1, $matrix['cat']['dog']);
    assertEqual(0, $matrix['cat']['bird']);
    assertEqual(0, $matrix['dog']['cat']);
    assertEqual(2, $matrix['dog']['dog']);
    assertEqual(1, $matrix['bird']['cat']);
    assertEqual(0, $matrix['bird']['bird']);
});

test('ConfusionMatrix::prettyPrint renders an aligned table with headers', function () {
    $matrix = ConfusionMatrix::compute(
        ['cat', 'cat', 'dog', 'bird'],
        ['cat', 'dog', 'dog', 'cat']
    );

    $text = ConfusionMatrix::prettyPrint($matrix);

    assertTrue(is_string($text), 'prettyPrint must return a string');
    assertTrue(str_contains($text, 'cat'), 'missing header: cat');
    assertTrue(str_contains($text, 'dog'), 'missing header: dog');
    assertTrue(str_contains($text, 'bird'), 'missing header: bird');
    assertTrue(str_contains($text, '|'), 'missing table borders');

    // Every line must have the same width for the columns to line up.
    $widths = array_map(static fn (string $line): int => strlen($line), explode("\n", $text));
    assertEqual(1, count(array_unique($widths)), 'table columns are misaligned');
});

test('ClassificationReport produces hand-computed precision, recall and F1', function () {
    $actual = ['cat', 'cat', 'cat', 'dog', 'dog', 'bird'];
    $predicted = ['cat', 'dog', 'cat', 'dog', 'dog', 'cat'];

    $report = ClassificationReport::generate($actual, $predicted);

    // 4 of 6 predictions were right.
    assertClose(4.0 / 6.0, $report['accuracy'], 1e-9);

    // cat: predicted-as-cat 3 times, 2 were real -> p = r = f1 = 2/3.
    assertClose(2.0 / 3.0, $report['per_class']['cat']['precision'], 1e-9);
    assertClose(2.0 / 3.0, $report['per_class']['cat']['recall'], 1e-9);
    assertClose(2.0 / 3.0, $report['per_class']['cat']['f1'], 1e-9);
    assertEqual(3, $report['per_class']['cat']['support']);

    // dog: flagged 3 times, 2 were real dogs (p = 2/3); all 2 real
    // dogs were found (r = 1); f1 = 0.8.
    assertClose(2.0 / 3.0, $report['per_class']['dog']['precision'], 1e-9);
    assertClose(1.0, $report['per_class']['dog']['recall'], 1e-9);
    assertClose(0.8, $report['per_class']['dog']['f1'], 1e-9);
    assertEqual(2, $report['per_class']['dog']['support']);

    // bird: never predicted, never found -> all zeros.
    assertClose(0.0, $report['per_class']['bird']['precision'], 1e-9);
    assertClose(0.0, $report['per_class']['bird']['recall'], 1e-9);
    assertClose(0.0, $report['per_class']['bird']['f1'], 1e-9);
    assertEqual(1, $report['per_class']['bird']['support']);

    // Macro = plain average across the three classes.
    assertClose(4.0 / 9.0, $report['macro_precision'], 1e-9);
    assertClose(5.0 / 9.0, $report['macro_recall'], 1e-9);
    assertClose((2.0 / 3.0 + 0.8 + 0.0) / 3.0, $report['macro_f1'], 1e-9);
});

test('ClassificationReport exposes why accuracy misleads on imbalanced data', function () {
    // 99 "no" + 1 "yes"; a lazy model answers "no" to everything.
    $actual = array_merge(array_fill(0, 99, 'no'), ['yes']);
    $predicted = array_fill(0, 100, 'no');

    $report = ClassificationReport::generate($actual, $predicted);

    assertClose(0.99, $report['accuracy'], 1e-9);
    assertClose(0.0, $report['per_class']['yes']['recall'], 1e-9, 'the one "yes" was missed');
    assertEqual(1, $report['per_class']['yes']['support']);
});

test('RegressionMetrics on perfect predictions', function () {
    $actual = [3.0, 5.0, 7.0, 9.0];

    assertClose(0.0, RegressionMetrics::mse($actual, $actual), 1e-9);
    assertClose(0.0, RegressionMetrics::rmse($actual, $actual), 1e-9);
    assertClose(0.0, RegressionMetrics::mae($actual, $actual), 1e-9);
    assertClose(1.0, RegressionMetrics::r2Score($actual, $actual), 1e-9);
    assertClose(0.0, RegressionMetrics::mape($actual, $actual), 1e-9);
});

test('RegressionMetrics on hand-computed imperfect predictions', function () {
    $actual = [1.0, 2.0];
    $predicted = [1.0, 4.0];

    // mse = (0^2 + 2^2) / 2 = 2, rmse = sqrt(2), mae = (0 + 2) / 2 = 1.
    assertClose(2.0, RegressionMetrics::mse($actual, $predicted), 1e-9);
    assertClose(sqrt(2.0), RegressionMetrics::rmse($actual, $predicted), 1e-9);
    assertClose(1.0, RegressionMetrics::mae($actual, $predicted), 1e-9);

    // r2: mean = 1.5, total variation = 0.5, residual variation = 4
    // -> 1 - 4/0.5 = -7 (worse than predicting the average).
    assertClose(-7.0, RegressionMetrics::r2Score($actual, $predicted), 1e-9);
});

test('R2 is zero when the model always predicts the average', function () {
    $actual = [1.0, 2.0, 3.0];
    $predicted = [2.0, 2.0, 2.0];

    assertClose(0.0, RegressionMetrics::r2Score($actual, $predicted), 1e-9);
});

test('MAPE reports the average error as a percentage', function () {
    // Misses: 10% of 100 and 20% of 50 -> average 15%.
    assertClose(15.0, RegressionMetrics::mape([100.0, 50.0], [90.0, 60.0]), 1e-9);

    // Pairs whose actual value is 0 are skipped (10% of 100 remains).
    assertClose(10.0, RegressionMetrics::mape([0.0, 100.0], [5.0, 90.0]), 1e-9);
});

test('RegressionMetrics reject empty or mismatched input', function () {
    try {
        RegressionMetrics::mse([], []);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'same length'));
    }

    try {
        RegressionMetrics::rmse([1.0], [1.0, 2.0]);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'same length'));
    }
});
