<?php

declare(strict_types=1);

use ML\Classification\DecisionTreeClassifier;
use ML\Ensemble\RandomForestClassifier;
use ML\Ensemble\RandomForestRegressor;
use ML\Regression\DecisionTreeRegressor;

/*
 * Decision trees and random forests.
 */

/**
 * Fraction of predictions that exactly match the targets (0..1).
 */
function trees_accuracy(array $predictions, array $targets): float
{
    $correct = 0;
    foreach ($predictions as $i => $prediction) {
        if ($prediction === $targets[$i]) {
            $correct++;
        }
    }

    return count($targets) === 0 ? 0.0 : $correct / count($targets);
}

/**
 * Mean squared error: the average of (prediction - target)^2.
 */
function trees_mse(array $predictions, array $targets): float
{
    $sum = 0.0;
    foreach ($predictions as $i => $prediction) {
        $sum += ((float) $prediction - (float) $targets[$i]) ** 2;
    }

    return count($targets) === 0 ? 0.0 : $sum / count($targets);
}

test('DecisionTreeClassifier separates two well-separated blobs perfectly', function () {
    $samples = [[2, 2], [1.9, 2.1], [5, 5], [5.1, 4.9]];
    $targets = ['a', 'a', 'b', 'b'];

    $tree = new DecisionTreeClassifier();
    $tree->train($samples, $targets);

    assertEqual($targets, $tree->predict($samples));

    // Unseen rows on either side of the border are classified too.
    assertEqual(['a', 'b'], $tree->predict([[0, 0], [10, 10]]));
});

test('DecisionTreeClassifier maxDepth=1 cannot solve XOR, depth=2 can', function () {
    // The XOR pattern: no single question separates it - you need two.
    $samples = [[0, 0], [0, 1], [1, 0], [1, 1]];
    $targets = [0, 1, 1, 0];

    $shallow = new DecisionTreeClassifier(maxDepth: 1);
    $shallow->train($samples, $targets);
    $shallowAccuracy = trees_accuracy($shallow->predict($samples), $targets);
    assertTrue($shallowAccuracy < 1.0, "depth 1 should not fully fit XOR, got {$shallowAccuracy}");

    $deep = new DecisionTreeClassifier(maxDepth: 2);
    $deep->train($samples, $targets);
    assertEqual($targets, $deep->predict($samples));
});

test('DecisionTreeClassifier rules() exposes readable split paths', function () {
    $samples = [[2, 2], [1.9, 2.1], [5, 5], [5.1, 4.9]];
    $targets = ['a', 'a', 'b', 'b'];

    $tree = new DecisionTreeClassifier();
    $tree->train($samples, $targets);

    $rules = $tree->rules();
    assertTrue(count($rules) >= 3, 'expected at least a root split plus two leaves');

    assertTrue(
        str_contains($rules[0], 'feature_0 <= 3.5 -> yes: [a: 2] no: [b: 2]'),
        'root rule should read: feature_0 <= 3.5 -> yes: [a: 2] no: [b: 2], got: ' . $rules[0]
    );

    $hasLeaf = false;
    foreach ($rules as $rule) {
        assertTrue(is_string($rule) && $rule !== '', 'every rule must be a non-empty string');
        $hasLeaf = $hasLeaf || str_contains($rule, '-> predict');
    }
    assertTrue($hasLeaf, 'expected at least one readable leaf rule');
});

test('DecisionTreeClassifier structure is deterministic', function () {
    $samples = [[2, 2], [1.9, 2.1], [5, 5], [5.1, 4.9], [2.2, 1.9]];
    $targets = ['a', 'a', 'b', 'b', 'a'];

    $first = new DecisionTreeClassifier(maxDepth: 3);
    $first->train($samples, $targets);

    $second = new DecisionTreeClassifier(maxDepth: 3);
    $second->train($samples, $targets);

    assertEqual($first->rules(), $second->rules());
    assertEqual($first->predict($samples), $second->predict($samples));
});

test('DecisionTreeClassifier rejects invalid constructor arguments', function () {
    try {
        new DecisionTreeClassifier(maxDepth: 0);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'maxDepth'));
    }

    try {
        new DecisionTreeClassifier(minSamplesSplit: 1);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'minSamplesSplit'));
    }
});

test('DecisionTreeClassifier refuses to predict before training', function () {
    try {
        (new DecisionTreeClassifier())->predict([[1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }
});

test('DecisionTreeRegressor staircase fits y = x^2 better with more depth', function () {
    $samples = [];
    $targets = [];
    for ($x = -3; $x <= 3; $x++) {
        $samples[] = [$x];
        $targets[] = $x * $x;
    }

    $shallow = new DecisionTreeRegressor(maxDepth: 1);
    $shallow->train($samples, $targets);
    $shallowError = trees_mse($shallow->predict($samples), $targets);

    $deep = new DecisionTreeRegressor(maxDepth: 8);
    $deep->train($samples, $targets);
    $deepError = trees_mse($deep->predict($samples), $targets);

    assertTrue($deepError < $shallowError, "deeper tree should fit better: {$deepError} vs {$shallowError}");
    assertClose(0.0, $deepError, 1e-9, 'deep enough tree memorizes the 7 distinct targets');
});

test('DecisionTreeRegressor piecewise-constant prediction is exact on training rows', function () {
    $samples = [[1.0], [2.0], [3.0], [4.0]];
    $targets = [2.0, 2.0, 7.0, 7.0];

    $tree = new DecisionTreeRegressor();
    $tree->train($samples, $targets);

    // Two flat steps: 2 below 2.5, 7 above.
    assertClose(2.0, $tree->predict([[2.4]])[0]);
    assertClose(7.0, $tree->predict([[2.6]])[0]);
    assertEqual([2.0, 2.0, 7.0, 7.0], $tree->predict($samples));
});

test('DecisionTreeRegressor refuses to predict before training', function () {
    try {
        (new DecisionTreeRegressor())->predict([[1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }
});

test('RandomForestClassifier nails separable blobs and matches its seed', function () {
    // Two jittered 2D blobs, generated with a fixed seed so the data
    // itself is reproducible.
    mt_srand(7);
    $samples = [];
    $targets = [];
    for ($i = 0; $i < 20; $i++) {
        $samples[] = [1.0 + mt_rand(0, 100) / 100, 1.0 + mt_rand(0, 100) / 100];
        $targets[] = 'a';
        $samples[] = [6.0 + mt_rand(0, 100) / 100, 6.0 + mt_rand(0, 100) / 100];
        $targets[] = 'b';
    }

    $forest = new RandomForestClassifier(nEstimators: 10, seed: 42);
    $forest->train($samples, $targets);

    $accuracy = trees_accuracy($forest->predict($samples), $targets);
    assertTrue($accuracy >= 0.9, "forest accuracy {$accuracy} should be at least 0.9");

    // Same seed -> the same row/feature lotteries -> same forest.
    $twin = new RandomForestClassifier(nEstimators: 10, seed: 42);
    $twin->train($samples, $targets);
    assertEqual($forest->predict($samples), $twin->predict($samples));
});

test('RandomForestClassifier featureImportance sums to 1 and finds the informative feature', function () {
    // Only feature 0 separates the classes; feature 1 is pure noise.
    mt_srand(3);
    $samples = [];
    $targets = [];
    for ($i = 0; $i < 15; $i++) {
        $samples[] = [mt_rand(0, 20) / 10, mt_rand(0, 100) / 100];
        $targets[] = 'lo';
        $samples[] = [5.0 + mt_rand(0, 20) / 10, mt_rand(0, 100) / 100];
        $targets[] = 'hi';
    }

    $forest = new RandomForestClassifier(nEstimators: 10, seed: 42);
    $forest->train($samples, $targets);

    $importance = $forest->featureImportance();
    assertEqual(2, count($importance));
    assertClose(1.0, array_sum($importance), 1e-9, 'importances must sum to 1');
    assertTrue(
        $importance[0] > $importance[1],
        'the informative feature should outrank the noise feature'
    );
});

test('RandomForestClassifier rejects invalid constructor arguments', function () {
    try {
        new RandomForestClassifier(nEstimators: 0);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'nEstimators'));
    }
});

test('RandomForestClassifier refuses to predict before training', function () {
    try {
        (new RandomForestClassifier())->predict([[1.0, 2.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }
});

test('RandomForestRegressor smooths the single tree staircase on holdout data', function () {
    // y = x^2 on a coarse grid; holdout rows sit BETWEEN grid rows,
    // exactly where a single tree's staircase is at its worst.
    $trainSamples = [];
    $trainTargets = [];
    $holdoutSamples = [];
    $holdoutTargets = [];
    for ($i = 0; $i < 14; $i++) {
        $x = -3.0 + $i * (6.0 / 13.0);
        $trainSamples[] = [$x];
        $trainTargets[] = $x * $x;
    }
    for ($i = 0; $i < 13; $i++) {
        $x = -3.0 + ($i + 0.5) * (6.0 / 13.0);
        $holdoutSamples[] = [$x];
        $holdoutTargets[] = $x * $x;
    }

    $single = new DecisionTreeRegressor(maxDepth: 12);
    $single->train($trainSamples, $trainTargets);

    $forest = new RandomForestRegressor(nEstimators: 25, maxDepth: 12, seed: 42);
    $forest->train($trainSamples, $trainTargets);

    $singleError = trees_mse($single->predict($holdoutSamples), $holdoutTargets);
    $forestError = trees_mse($forest->predict($holdoutSamples), $holdoutTargets);

    assertTrue(
        $forestError <= $singleError,
        "forest holdout MSE {$forestError} should not exceed single tree's {$singleError}"
    );

    // Importance machinery works here too: one feature, so it must be
    // the whole story (whenever the forest split at all).
    $importance = $forest->featureImportance();
    assertClose(1.0, array_sum($importance), 1e-9);
});

test('RandomForestRegressor is deterministic with the same seed', function () {
    $samples = [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]];
    $targets = [1.0, 4.0, 9.0, 16.0, 25.0, 36.0];

    $first = new RandomForestRegressor(nEstimators: 10, seed: 42);
    $first->train($samples, $targets);

    $second = new RandomForestRegressor(nEstimators: 10, seed: 42);
    $second->train($samples, $targets);

    assertEqual($first->predict($samples), $second->predict($samples));
});

test('RandomForestRegressor refuses to predict before training', function () {
    try {
        (new RandomForestRegressor())->predict([[1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }
});
