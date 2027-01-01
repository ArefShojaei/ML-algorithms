<?php

/**
 * Example 06 - K-Means: customer segmentation without any labels.
 *
 * Run: php examples/06_kmeans.php
 *
 * The idea: we have customers but NO idea how to group them.
 * K-Means finds k natural groups so marketing can treat each
 * group differently. Always standardize first: K-Means measures
 * straight-line distance, and raw money units would dominate.
 */

declare(strict_types=1);

require __DIR__ . '/../autoload.php';

use ML\Clustering\KMeans;
use ML\Preprocessing\StandardScaler;

// --- 1. The data: [monthly spend ($), visits per month] ----------------------
$customers = [
    [150, 2], [180, 3], [130, 2], [170, 4],           // careful spenders
    [900, 8], [1100, 10], [850, 8], [1000, 9],        // big spenders
    [400, 20], [450, 22], [380, 25], [500, 20],       // frequent visitors
    [950, 9], [140, 2], [460, 21],
];

// --- 2. Standardize, then cluster ------------------------------------------------
$scaler = new StandardScaler();
$scaled = $scaler->fit($customers)->transform($customers);

$kmeans = new KMeans(k: 3, seed: 42);
$kmeans->train($scaled);

// --- 3. See the discovered groups in ORIGINAL units -----------------------------
echo "Discovered " . count($kmeans->centroids()) . " customer groups:\n";
foreach ($kmeans->centroids() as $i => $centroid) {
    // Translate the scaled centroid back to real units:
    $realSpend = $centroid[0] * $scaler->stddevs()[0] + $scaler->means()[0];
    $realVisits = $centroid[1] * $scaler->stddevs()[1] + $scaler->means()[1];
    printf(
        "  group %d: spends ~$%.0f/month, visits ~%.0f times  (%d customers)\n",
        $i,
        $realSpend,
        $realVisits,
        $kmeans->clusterSizes()[$i]
    );
}
