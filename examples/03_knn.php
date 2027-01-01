<?php

/**
 * Example 03 - K-Nearest Neighbors: classifying fruits by weight and color.
 *
 * Run: php examples/03_knn.php
 *
 * The idea: "show me your friends and I'll tell you who you are."
 * A new fruit gets the label of the k closest known fruits.
 * NOTE: features must be on a comparable scale - see how the scaler
 * changes the result.
 */

declare(strict_types=1);

require __DIR__ . '/../autoload.php';

use ML\Classification\KNearestNeighbors;
use ML\Metrics\Accuracy;
use ML\Preprocessing\StandardScaler;

// --- 1. The data: [weight in grams, redness 0..1] -> fruit ----------------
$samples = [
    [150, 0.1], [160, 0.2], [170, 0.1],           // oranges
    [155, 0.15], [165, 0.1],
    [500, 0.9], [550, 0.85], [600, 1.0],          // watermelons
    [520, 0.95], [580, 0.9],
    [15, 0.6], [18, 0.5], [14, 0.7], [16, 0.65],  // cherries
    [17, 0.6],
];
$labels = [
    'orange', 'orange', 'orange', 'orange', 'orange',
    'watermelon', 'watermelon', 'watermelon', 'watermelon', 'watermelon',
    'cherry', 'cherry', 'cherry', 'cherry', 'cherry',
];

// --- 2. WITHOUT scaling: grams dominate the distance ------------------------
$rawKnn = new KNearestNeighbors(k: 3);
$rawKnn->train($samples, $labels);
printf("Unscaled training accuracy : %.0f%%\n", Accuracy::score($labels, $rawKnn->predict($samples)) * 100);

// --- 3. WITH scaling: both features contribute equally -----------------------
$scaler = new StandardScaler();
$scaled = $scaler->fit($samples)->transform($samples);

$knN = new KNearestNeighbors(k: 3);
$knN->train($scaled, $labels);
printf("Scaled training accuracy   : %.0f%%\n", Accuracy::score($labels, $knN->predict($scaled)) * 100);

// --- 4. Classify a new fruit (remember: scale it with the SAME scaler) -------
$newFruit = [[300, 0.2]];
$newFruitScaled = $scaler->transform($newFruit);
printf("\nA 300g, green-ish fruit is a... %s!\n", $knN->predict($newFruitScaled)[0]);

// --- 5. Weighted voting: closer neighbors count more --------------------------
$weighted = new KNearestNeighbors(k: 5, weights: 'distance');
$weighted->train($scaled, $labels);
printf("With distance weighting    : %s\n", $weighted->predict($newFruitScaled)[0]);
