<?php

/**
 * Example 09 - The full professional workflow: Pipeline + TrainTestSplit +
 * CrossValidator + ClassificationReport.
 *
 * Run: php examples/09_pipeline_and_cross_validation.php
 *
 * The idea: real ML code is not "train and pray". It is:
 *   1. keep some data aside for honest evaluation,
 *   2. bundle preprocessing + model into ONE pipeline object,
 *   3. cross-validate to see how stable the score is,
 *   4. only then look at the detailed report.
 */

declare(strict_types=1);

require __DIR__ . '/../autoload.php';

use ML\Classification\KNearestNeighbors;
use ML\Metrics\ClassificationReport;
use ML\Metrics\ConfusionMatrix;
use ML\ModelSelection\CrossValidator;
use ML\ModelSelection\TrainTestSplit;
use ML\Pipeline;
use ML\Preprocessing\StandardScaler;

// --- 1. Two patient groups: healthy vs sick (3 measurements, very different scales) ---
$healthy = [
    [70, 1.2, 35], [72, 1.1, 36], [68, 1.3, 34], [71, 1.0, 38], [73, 1.4, 33],
    [69, 1.15, 37], [74, 1.25, 36], [70, 1.35, 35], [72, 1.05, 34], [67, 1.2, 39],
    [71, 1.1, 36], [73, 1.3, 35], [68, 1.25, 37], [70, 1.15, 36], [72, 1.2, 34],
];
$sick = [
    [95, 3.8, 22], [98, 4.1, 21], [92, 3.5, 24], [96, 3.9, 20], [100, 4.3, 23],
    [94, 3.6, 22], [97, 4.0, 25], [99, 3.7, 21], [93, 3.4, 23], [101, 4.2, 20],
    [95, 3.75, 22], [97, 3.95, 24], [96, 3.65, 21], [98, 4.05, 23], [94, 3.85, 22],
];

$samples = array_merge($healthy, $sick);
$labels = array_merge(
    array_fill(0, count($healthy), 'healthy'),
    array_fill(0, count($sick), 'sick')
);

// --- 2. The pipeline: scaling + model in ONE object -------------------------------
// No way to accidentally scale the test set with the wrong statistics.
$prototype = new Pipeline(
    [new StandardScaler()],
    new KNearestNeighbors(k: 5)
);

// --- 3. Honest evaluation: hold out a test set --------------------------------------
$split = TrainTestSplit::split($samples, $labels, testSize: 0.3, seed: 42);

$pipeline = clone $prototype;
$pipeline->train($split['train_samples'], $split['train_targets']);

$testPredictions = $pipeline->predict($split['test_samples']);
$report = ClassificationReport::generate($split['test_targets'], $testPredictions);

printf("Test accuracy : %.0f%%\n", $report['accuracy'] * 100);
printf("Precision     : %.2f (flagged as sick, how many really are)\n", $report['macro_precision']);
printf("Recall        : %.2f (of the truly sick, how many we caught)\n", $report['macro_recall']);
printf("F1            : %.2f\n", $report['macro_f1']);

echo "\nConfusion matrix (rows = truth, cols = prediction):\n";
echo ConfusionMatrix::prettyPrint(ConfusionMatrix::compute($split['test_targets'], $testPredictions));

// --- 4. Cross-validation: how stable is that score? -----------------------------------
// Note: CrossValidator clones the pipeline for every fold, so the
// same fresh prototype can be passed again.
$result = CrossValidator::validate(
    $prototype,
    $samples,
    $labels,
    folds: 5,
    seed: 42
);

printf("\n5-fold CV scores : %s\n", implode(', ', array_map(
    static fn ($s) => sprintf('%.0f%%', $s * 100),
    $result['scores']
)));
printf("Mean %.0f%% +- %.0f%% -> the model is reliable, not a lucky split.\n", $result['mean'] * 100, $result['std'] * 100);
