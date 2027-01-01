<?php

/**
 * Project: House Price Predictor
 * ---------------------------------
 * A complete CLI application: loads a dataset from CSV, splits it into
 * train/test, trains a linear model inside a pipeline, reports honest
 * test metrics, and then answers price questions from the command line.
 *
 * Usage:
 *   php predict.php                    -> train + show evaluation report
 *   php predict.php 120 3 5 10         -> also estimate a specific house
 *                                         (size m2, rooms, age, distance km)
 */

declare(strict_types=1);

require __DIR__ . '/../../autoload.php';

use ML\Metrics\RegressionMetrics;
use ML\ModelSelection\TrainTestSplit;
use ML\Pipeline;
use ML\Preprocessing\StandardScaler;
use ML\Regression\LinearRegression;
use ML\Support\Dataset;

// --- 1. Load the dataset ----------------------------------------------------
$dataset = Dataset::fromCsv(__DIR__ . '/data/houses.csv', true, 'price');

$samples = $dataset->samples();
$targets = $dataset->targets();

echo "Loaded {$dataset->count()} houses.\n";

// --- 2. Honest split: never judge a model on data it studied ------------------
$split = TrainTestSplit::split($samples, $targets, testSize: 0.25, seed: 42);

// --- 3. Pipeline: scaling + model, one object -----------------------------------
$pipeline = new Pipeline(
    [new StandardScaler()],
    new LinearRegression()   // exact solver: no learning-rate guesswork
);
$pipeline->train($split['train_samples'], $split['train_targets']);

// --- 4. Evaluation on the held-out test set ---------------------------------------
$predicted = $pipeline->predict($split['test_samples']);
$actual = $split['test_targets'];

printf("\n--- Evaluation on %d unseen houses ---\n", count($actual));
printf("R2   : %.3f   (1.0 = perfect)\n", RegressionMetrics::r2Score($actual, $predicted));
printf("RMSE : $%.0f  (typical error in $)\n", RegressionMetrics::rmse($actual, $predicted));
printf("MAPE : %.1f%%  (typical error in %%)\n", RegressionMetrics::mape($actual, $predicted));

// --- 5. What the model believes about each feature ----------------------------------
// The pipeline standardizes features before the linear model sees them, so
// the model's coefficients live in "per 1 standard deviation" space. To read
// them in real units ($ per m2, $ per room, ...) we translate them back using
// the scaler's statistics - a nice example of why pipelines expose their parts.
$names = ['size (m2)', 'rooms', 'age (years)', 'distance (km)'];
$scaler = $pipeline->transformers()[0];
$linear = $pipeline->estimator();

echo "\n--- What drives the price? ---\n";
$rawIntercept = $linear->intercept();
foreach ($linear->coefficients() as $i => $weight) {
    $std = $scaler->stddevs()[$i];
    $mean = $scaler->means()[$i];
    $rawWeight = $std > 1e-12 ? $weight / $std : 0.0;
    $rawIntercept -= $rawWeight * $mean;

    printf("%-16s %+.0f $ per unit\n", $names[$i], $rawWeight);
}
printf("%-16s %+.0f $\n", 'base price', $rawIntercept);

// --- 6. Optional: price one specific house ---------------------------------------------
if ($argc >= 5) {
    $house = [[(float) $argv[1], (float) $argv[2], (float) $argv[3], (float) $argv[4]]];
    $price = $pipeline->predict($house)[0];

    printf(
        "\nEstimate for %d m2, %d rooms, %d years old, %d km from center:\n",
        $house[0][0],
        $house[0][1],
        $house[0][2],
        $house[0][3]
    );
    printf("  ~ $%.0f\n", $price);
} else {
    echo "\nTip: php predict.php <size> <rooms> <age> <distance> to estimate a house.\n";
}
