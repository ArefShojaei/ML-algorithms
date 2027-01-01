<?php

/**
 * Example 08 - Multilayer Perceptron: learning XOR, the problem that
 * broke single neurons in the 1960s.
 *
 * Run: php examples/08_mlp.php
 *
 * The idea: XOR cannot be separated by ONE straight line, so a single
 * perceptron can never learn it. A small network of neurons can,
 * because hidden neurons each learn a different simple trick and
 * combine their answers.
 */

declare(strict_types=1);

require __DIR__ . '/../autoload.php';

use ML\Metrics\Accuracy;
use ML\NeuralNetwork\MultilayerPerceptron;

// --- 1. The XOR truth table ------------------------------------------------------
$samples = [[0, 0], [0, 1], [1, 0], [1, 1]];
$labels  = [0, 1, 1, 0];

// --- 2. Train a small network ------------------------------------------------------
$mlp = new MultilayerPerceptron(
    hiddenLayers: [8],
    learningRate: 0.5,
    epochs: 2000,
    seed: 42
);
$mlp->train($samples, $labels);

// --- 3. Check every row of the truth table ------------------------------------------
$predictions = $mlp->predict($samples);
$probabilities = $mlp->predictProbability($samples);

foreach ($samples as $i => $input) {
    // Each probability row is aligned with classes(): [P(class 0), P(class 1)].
    $confidence = max($probabilities[$i]) * 100;

    printf(
        "XOR(%d, %d) = %d  (network says %d with %.0f%% confidence)\n",
        $input[0],
        $input[1],
        $labels[$i],
        $predictions[$i],
        $confidence
    );
}

// --- 4. Learning curve: the loss must go DOWN -----------------------------------------
$history = $mlp->lossHistory();
printf("\nLoss at start : %.4f\n", $history[0]);
printf("Loss at end   : %.4f\n", end($history));
printf("Accuracy      : %.0f%%\n", Accuracy::score($labels, $predictions) * 100);
