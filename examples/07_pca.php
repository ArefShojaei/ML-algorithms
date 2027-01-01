<?php

/**
 * Example 07 - PCA: squeezing 4 dimensions into 2 without losing the story.
 *
 * Run: php examples/07_pca.php
 *
 * The idea: our flowers are described by 4 numbers, but the numbers
 * are partly redundant (long petals also tend to be wide). PCA finds
 * the 2 most informative "viewing angles" - perfect for plotting
 * 4-D data on a 2-D chart.
 */

declare(strict_types=1);

require __DIR__ . '/../autoload.php';

use ML\DimensionReduction\PCA;
use ML\Preprocessing\StandardScaler;

// --- 1. Iris-like data: [sepal length, sepal width, petal length, petal width] -
$samples = [
    // setosa-like: small petals
    [5.1, 3.5, 1.4, 0.2], [4.9, 3.0, 1.4, 0.2], [5.0, 3.4, 1.5, 0.4], [5.2, 3.5, 1.5, 0.2],
    // versicolor-like: medium petals
    [6.0, 2.9, 4.5, 1.5], [6.1, 3.0, 4.6, 1.4], [5.8, 2.7, 4.1, 1.0], [6.2, 2.8, 4.8, 1.8],
    // virginica-like: large petals
    [6.9, 3.2, 5.7, 2.3], [6.5, 3.0, 5.2, 2.0], [7.2, 3.6, 6.1, 2.5], [6.8, 3.0, 5.5, 2.1],
];

// --- 2. The standard pairing: scale first, then PCA -------------------------------
$scaler = new StandardScaler();
$scaled = $scaler->fit($samples)->transform($samples);

$pca = new PCA(nComponents: 2);
$reduced = $pca->fit($scaled)->transform($scaled);

// --- 3. How much information did we keep? ------------------------------------------
$ratio = $pca->explainedVarianceRatio();
printf(
    "Component 1 keeps %.0f%%, component 2 keeps %.0f%% -> together %.0f%%\n\n",
    $ratio[0] * 100,
    $ratio[1] * 100,
    array_sum($ratio) * 100
);

// --- 4. The 2-D "photo" of each 4-D flower --------------------------------------------
foreach ($reduced as $i => $point) {
    $species = $i < 4 ? 'setosa' : ($i < 8 ? 'versicolor' : 'virginica');
    $barX = str_repeat('#', (int) round(abs($point[0]) * 5) + 1);
    printf("%-11s  x=%6.2f  y=%6.2f  %s\n", $species, $point[0], $point[1], $barX);
}

echo "\nNotice: the three species land in clearly separate regions of just 2 numbers.\n";
