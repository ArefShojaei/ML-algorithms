<?php

/**
 * Example 02 - Logistic Regression: will the student pass the exam?
 *
 * Run: php examples/02_logistic_regression.php
 *
 * The idea: logistic regression turns "study hours" into a PROBABILITY
 * between 0 and 1, then draws a decision line at 50%.
 */

declare(strict_types=1);

require __DIR__ . '/../autoload.php';

use ML\Classification\LogisticRegression;
use ML\Metrics\Accuracy;

// --- 1. The data: [hours studied, hours slept] -> pass(1) / fail(0) -------
$samples = [
    [1.0, 5.0], [1.5, 6.0], [2.0, 5.5], [2.5, 7.0], [3.0, 6.0],
    [5.0, 7.5], [6.0, 8.0], [6.5, 7.0], [7.0, 8.5], [8.0, 7.5],
];
$labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];

// --- 2. Train ---------------------------------------------------------------
$model = new LogisticRegression();
$model->train($samples, $labels);

// --- 3. Predict some new students -------------------------------------------
$newStudents = [
    [2.0, 6.0],   // barely studied -> should FAIL
    [7.5, 8.0],   // studied a lot   -> should PASS
    [4.0, 6.5],   // borderline
];
$probabilities = $model->predictProbability($newStudents);
$predictions = $model->predict($newStudents);

foreach ($newStudents as $i => $student) {
    // predictProbability() returns P(pass) for binary problems;
    // show the confidence of whichever side won.
    $pPass = $probabilities[$i];
    $confidence = $predictions[$i] === 1 ? $pPass : 1.0 - $pPass;

    printf(
        "studied %.1fh, slept %.1fh -> %s (%.0f%% confident)\n",
        $student[0],
        $student[1],
        $predictions[$i] === 1 ? 'PASS' : 'FAIL',
        $confidence * 100
    );
}

// --- 4. Accuracy on the training data ----------------------------------------
printf("\nTraining accuracy: %.0f%%\n", Accuracy::score($labels, $model->predict($samples)) * 100);
