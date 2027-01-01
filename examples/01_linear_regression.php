<?php

/**
 * Example 01 - Linear Regression: predicting a house price from its size.
 *
 * Run: php examples/01_linear_regression.php
 *
 * The idea: prices usually grow in a straight-line relationship with
 * size. Linear regression finds that line and lets us read prices
 * for sizes it has never seen.
 */

declare(strict_types=1);

require __DIR__ . '/../autoload.php';

use ML\Metrics\RegressionMetrics;
use ML\Regression\LinearRegression;

// --- 1. The data: [size in m2] -> [price in $1000] -----------------------
$samples = [
    [50], [65], [80], [95], [110], [125], [140], [155], [170], [185],
];
$prices = [
    150, 190, 230, 275, 310, 355, 390, 430, 470, 510,
];

// --- 2. Train the model --------------------------------------------------
$model = new LinearRegression();
$model->train($samples, $prices);

// --- 3. Look at what it learned ------------------------------------------
// The weight answers: "how much does each extra m2 cost?"
// The bias answers: "what is the base price of any house here?"
printf("Learned rule: price = %.2f * size + %.2f\n", $model->coefficients()[0], $model->intercept());

// --- 4. Predict on new sizes ----------------------------------------------
$newSizes = [[72], [100], [130]];
$predictions = $model->predict($newSizes);

foreach ($newSizes as $i => $size) {
    printf("A %d m2 house is predicted to cost ~$%.0fk\n", (int) $size[0], $predictions[$i]);
}

// --- 5. Measure how good the fit is ----------------------------------------
$predicted = $model->predict($samples);
printf("\nR2 score : %.3f  (1.0 = perfect fit)\n", RegressionMetrics::r2Score($prices, $predicted));
printf("RMSE     : %.2f  (average error is about $%.1fk)\n", RegressionMetrics::rmse($prices, $predicted), RegressionMetrics::rmse($prices, $predicted));

// --- 6. Same thing, trained with gradient descent --------------------------
// The iterative alternative: same answer, different learning route.
$gd = new LinearRegression(learningRate: 0.1, maxIterations: 5000, solver: 'gradient-descent');
$gd->train($samples, $prices);
printf("\nGradient descent found:  price = %.2f * size + %.2f\n", $gd->coefficients()[0], $gd->intercept());
