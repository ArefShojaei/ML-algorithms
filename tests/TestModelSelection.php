<?php

declare(strict_types=1);

use ML\Metrics\RegressionMetrics;
use ML\ModelSelection\CrossValidator;
use ML\ModelSelection\TrainTestSplit;
use ML\Regression\LinearRegression;

/*
 * Tests for TrainTestSplit and CrossValidator.
 */

/**
 * Build a tiny dataset where the target IS the first feature, so any
 * split that separates a sample from its target is immediately
 * visible.
 */
function make_paired_dataset(int $count): array
{
    $samples = [];
    $targets = [];
    for ($i = 0; $i < $count; $i++) {
        $samples[] = [$i];
        $targets[] = $i;
    }

    return [$samples, $targets];
}

test('TrainTestSplit cuts a 20% test slice and loses no sample', function () {
    [$samples, $targets] = make_paired_dataset(10);

    $split = TrainTestSplit::split($samples, $targets, testSize: 0.2, seed: 7);

    assertEqual(8, count($split['train_samples']));
    assertEqual(8, count($split['train_targets']));
    assertEqual(2, count($split['test_samples']));
    assertEqual(2, count($split['test_targets']));

    // Together both sides must hold every original row exactly once.
    $all = array_merge(
        array_merge($split['train_samples'], $split['test_samples'])
    );
    $flattened = array_map(static fn (array $row): int => $row[0], $all);
    sort($flattened);
    assertEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], $flattened);
});

test('TrainTestSplit keeps every sample next to its own target', function () {
    [$samples, $targets] = make_paired_dataset(30);

    $split = TrainTestSplit::split($samples, $targets, testSize: 0.3, seed: 42);

    foreach ($split['train_samples'] as $i => $sample) {
        assertEqual($sample[0], $split['train_targets'][$i], 'train pair broken');
    }
    foreach ($split['test_samples'] as $i => $sample) {
        assertEqual($sample[0], $split['test_targets'][$i], 'test pair broken');
    }
});

test('TrainTestSplit is reproducible when seeded', function () {
    [$samples, $targets] = make_paired_dataset(12);

    $first = TrainTestSplit::split($samples, $targets, testSize: 0.25, seed: 123);
    $second = TrainTestSplit::split($samples, $targets, testSize: 0.25, seed: 123);

    assertEqual($first, $second);
});

test('TrainTestSplit rounds the slice size and fills both sides', function () {
    [$samples, $targets] = make_paired_dataset(8);

    // 8 * 0.25 = 2 test rows.
    $split = TrainTestSplit::split($samples, $targets, testSize: 0.25);
    assertEqual(2, count($split['test_samples']));
    assertEqual(6, count($split['train_samples']));

    // A tiny testSize on few rows still keeps one row on each side.
    $tiny = TrainTestSplit::split($samples, $targets, testSize: 0.01);
    assertEqual(1, count($tiny['test_samples']));
    assertEqual(7, count($tiny['train_samples']));
});

test('TrainTestSplit rejects bad arguments', function () {
    [$samples, $targets] = make_paired_dataset(4);

    // testSize must be strictly between 0 and 1.
    foreach ([0.0, 1.0, -0.5, 1.5] as $badSize) {
        try {
            TrainTestSplit::split($samples, $targets, testSize: $badSize);
            throw new RuntimeException("expected InvalidArgumentException for testSize {$badSize}");
        } catch (InvalidArgumentException $e) {
            assertTrue(str_contains($e->getMessage(), 'testSize'));
        }
    }

    // Samples and targets must match.
    try {
        TrainTestSplit::split($samples, [1, 2]);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'same'));
    }

    // Both sides need at least one row.
    try {
        TrainTestSplit::split([[1.0]], [1], testSize: 0.5);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'at least 2'));
    }
});

test('CrossValidator scores a perfect linear model at R2 ~ 1.0', function () {
    // y = 2x + 1 for x = 1..20 - linear regression fits it exactly.
    $samples = [];
    $targets = [];
    for ($x = 1; $x <= 20; $x++) {
        $samples[] = [$x];
        $targets[] = 2 * $x + 1;
    }

    $result = CrossValidator::validate(
        new LinearRegression(),
        $samples,
        $targets,
        folds: 5,
        seed: 42
    );

    assertEqual(5, count($result['scores']));
    assertClose(1.0, $result['mean'], 1e-6, 'mean R2 of a perfect fit');
    assertClose(0.0, $result['std'], 1e-6, 'scores should not vary between folds');

    foreach ($result['scores'] as $score) {
        assertTrue(is_float($score));
        assertClose(1.0, $score, 1e-6);
    }
});

test('CrossValidator never trains the passed prototype', function () {
    $samples = [];
    $targets = [];
    for ($x = 1; $x <= 10; $x++) {
        $samples[] = [$x];
        $targets[] = 3 * $x;
    }

    $prototype = new LinearRegression();

    CrossValidator::validate($prototype, $samples, $targets, folds: 3, seed: 1);

    assertEqual(false, $prototype->isTrained(), 'the prototype must stay fresh');
});

test('CrossValidator accepts a custom metric', function () {
    $samples = [];
    $targets = [];
    for ($x = 1; $x <= 16; $x++) {
        $samples[] = [$x];
        $targets[] = 5 * $x - 2;
    }

    $result = CrossValidator::validate(
        new LinearRegression(),
        $samples,
        $targets,
        folds: 4,
        metric: RegressionMetrics::rmse(...),
        seed: 7
    );

    assertEqual(4, count($result['scores']));
    assertClose(0.0, $result['mean'], 1e-6, 'a perfect fit has zero RMSE');
});

test('CrossValidator rejects bad arguments', function () {
    $samples = [[1.0], [2.0], [3.0]];
    $targets = [1, 2, 3];

    try {
        CrossValidator::validate(new LinearRegression(), $samples, $targets, folds: 1);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'at least 2'));
    }

    try {
        CrossValidator::validate(new LinearRegression(), $samples, $targets, folds: 4);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'cannot exceed'));
    }

    try {
        CrossValidator::validate(new LinearRegression(), $samples, [1, 2]);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'same'));
    }
});
