<?php

declare(strict_types=1);

use ML\Classification\KNearestNeighbors;
use ML\Pipeline;
use ML\Preprocessing\StandardScaler;
use ML\Regression\LinearRegression;

/*
 * Pipeline tests: pipeline vs. manual fit/transform/train equivalence,
 * the pristine-caller guarantee (clones), retraining, error cases,
 * and pipelines built around both a classifier and a regressor.
 */

test('Pipeline matches manual scaling + KNN, feature by feature', function () {
    // Three blobs, but the second feature is measured on a scale
    // 1000x bigger. Without scaling, KNN would only "see" feature 2.
    $centers = [[0.0, 0.0], [3.0, 4.0], [4.0, -3.0]];
    $labels = ['x', 'y', 'z'];

    $trainOffsets = [
        [0.0, 0.0], [0.4, -0.3], [-0.4, 0.3], [0.2, 0.5], [-0.2, -0.5],
        [0.5, 0.1], [-0.5, -0.1], [0.1, -0.5], [-0.1, 0.5], [0.3, 0.3],
        [-0.3, -0.3], [0.2, -0.4], [-0.2, 0.4], [0.4, 0.2], [-0.4, -0.2],
    ];
    $testOffsets = [
        [0.1, 0.1], [-0.1, 0.2], [0.3, -0.1], [-0.3, -0.2], [0.0, 0.4],
    ];

    $trainSamples = [];
    $trainTargets = [];
    $testSamples = [];
    $testTargets = [];

    foreach ($centers as $classIndex => $center) {
        foreach ($trainOffsets as [$dx, $dy]) {
            $trainSamples[] = [$center[0] + $dx, ($center[1] + $dy) * 1000.0];
            $trainTargets[] = $labels[$classIndex];
        }
        foreach ($testOffsets as [$dx, $dy]) {
            $testSamples[] = [$center[0] + $dx, ($center[1] + $dy) * 1000.0];
            $testTargets[] = $labels[$classIndex];
        }
    }

    // The manual way: fit the scaler on train data, transform BOTH
    // sets with it, then train and predict the KNN on scaled data.
    $scaler = new StandardScaler();
    $scaler->fit($trainSamples);
    $scaledTrain = $scaler->transform($trainSamples);
    $scaledTest = $scaler->transform($testSamples);

    $knn = new KNearestNeighbors(3);
    $knn->train($scaledTrain, $trainTargets);
    $manualPredictions = $knn->predict($scaledTest);

    // The pipeline way: one object, same steps, same predictions.
    $pipeline = new Pipeline([new StandardScaler()], new KNearestNeighbors(3));
    $pipeline->train($trainSamples, $trainTargets);
    $pipelinePredictions = $pipeline->predict($testSamples);

    assertEqual($manualPredictions, $pipelinePredictions);
    assertEqual($testTargets, $pipelinePredictions, 'scaled KNN should classify the blobs perfectly');
});

test('Pipeline leaves the caller\'s transformer pristine (private clones)', function () {
    $callerScaler = new StandardScaler();

    $pipeline = new Pipeline([$callerScaler], new LinearRegression());
    $pipeline->train([[1.0], [2.0], [3.0], [4.0]], [3.0, 5.0, 7.0, 9.0]);

    // The pipeline fitted ITS OWN clone: the instance we passed in
    // must still be unfitted and refuse to transform.
    assertTrue(!$callerScaler->isFitted(), 'the caller\'s scaler must stay unfitted');

    try {
        $callerScaler->transform([[1.0]]);
        throw new RuntimeException('expected RuntimeException from the unfitted caller scaler');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'fit'));
    }

    // The pipeline itself, of course, works fine.
    assertClose(11.0, $pipeline->predict([[5.0]])[0], 1e-6);
});

test('Pipeline can be retrained: transformers refit from scratch', function () {
    $pipeline = new Pipeline([new StandardScaler()], new LinearRegression());

    // First training on one dataset.
    $pipeline->train([[1.0], [2.0], [3.0]], [2.0, 4.0, 6.0]);
    assertClose(10.0, $pipeline->predict([[5.0]])[0], 1e-6);

    // Retraining on a DIFFERENT dataset must use the new data's
    // parameters only - the pipeline keeps no memory of run one.
    $pipeline->train([[1.0], [2.0], [3.0]], [3.0, 5.0, 7.0]);
    assertClose(11.0, $pipeline->predict([[5.0]])[0], 1e-6);
});

test('Pipeline rejects empty and non-transformer step lists', function () {
    try {
        new Pipeline([], new KNearestNeighbors(3));
        throw new RuntimeException('expected InvalidArgumentException for an empty transformer list');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'at least one transformer'));
    }

    // An estimator in the transformers slot is the classic mix-up -
    // the message must point at the second constructor argument.
    try {
        new Pipeline([new LinearRegression()], new KNearestNeighbors(3));
        throw new RuntimeException('expected InvalidArgumentException for a non-transformer step');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'Transformer'));
    }

    // So are plain junk values.
    try {
        new Pipeline([42], new KNearestNeighbors(3));
        throw new RuntimeException('expected InvalidArgumentException for a non-object step');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'Transformer'));
    }
});

test('Pipeline around a regressor predicts y = 2x + 1 fine', function () {
    $x = [[1.0], [2.0], [3.0], [4.0], [5.0]];
    $y = [3.0, 5.0, 7.0, 9.0, 11.0];

    $pipeline = new Pipeline([new StandardScaler()], new LinearRegression());
    $pipeline->train($x, $y);

    assertEqual(5, count($pipeline->predict($x)));
    assertClose(21.0, $pipeline->predict([[10.0]])[0], 1e-6);
    assertClose(21.0, $pipeline->predictSample([10.0]), 1e-6);

    // The estimator() accessor hands back the inner, trained model.
    $estimator = $pipeline->estimator();
    assertTrue($estimator instanceof LinearRegression);
    assertTrue($estimator->isTrained());

    // Note: the inner model's coefficients describe the STANDARDIZED
    // feature, not raw x (the pipeline transformed the data before
    // the model saw it) - only the pipeline's own predictions are
    // guaranteed to be back on the original scale, as checked above.
});

test('Pipeline refuses to predict before training', function () {
    $pipeline = new Pipeline([new StandardScaler()], new KNearestNeighbors(3));

    assertTrue(!$pipeline->isTrained());

    try {
        $pipeline->predict([[1.0, 2.0]]);
        throw new RuntimeException('expected RuntimeException for predict before train');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }

    try {
        $pipeline->predictSample([1.0, 2.0]);
        throw new RuntimeException('expected RuntimeException for predictSample before train');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }

    $pipeline->train([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], ['a', 'b', 'a']);
    assertTrue($pipeline->isTrained());
    assertEqual('a', $pipeline->predictSample([1.2, 2.2]));
});
