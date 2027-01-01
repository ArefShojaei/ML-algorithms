<?php

/**
 * Project: Customer Segmentation
 * -------------------------------
 * A complete unsupervised workflow: load customers from CSV (no labels!
 * nobody labeled them - that is the point), standardize, let K-Means
 * discover the groups, and print a business-friendly report that turns
 * raw cluster numbers into decisions ("run a loyalty program for group 2").
 *
 * Usage:
 *   php segment.php              -> full report with 4 segments
 *   php segment.php 60 50        -> also locate one customer
 *                                    (income k$, spending score 0-100)
 */

declare(strict_types=1);

require __DIR__ . '/../../autoload.php';

use ML\Clustering\KMeans;
use ML\Preprocessing\StandardScaler;
use ML\Support\Dataset;

// --- 1. Load customers (no target column - this is unsupervised) ----------------
$dataset = Dataset::fromCsv(__DIR__ . '/data/customers.csv', true);
$samples = $dataset->samples();

echo "Loaded {$dataset->count()} customers (2 features: income, spending score).\n";

// --- 2. Standardize: income (k$) and score (0-100) live on different scales ------
$scaler = new StandardScaler();
$scaled = $scaler->fit($samples)->transform($samples);

// --- 3. K-Means with several restarts (nInit): bad random starts happen ----------
$k = 4;
$kmeans = new KMeans(k: $k, nInit: 10, seed: 42);
$kmeans->train($scaled);

printf("Found %d groups (inertia %.2f - lower means tighter groups).\n", $k, $kmeans->inertia());

// --- 4. Translate clusters back to human language ----------------------------------
$incomes = $dataset->column(0);
$spendings = $dataset->column(1);
$meanIncome = array_sum($incomes) / count($incomes);
$meanSpending = array_sum($spendings) / count($spendings);

$assignments = $kmeans->predict($scaled);

// Per-cluster real-world averages
$clusterSums = array_fill(0, $k, ['income' => 0.0, 'spending' => 0.0, 'count' => 0]);
foreach ($samples as $i => $customer) {
    $clusterSums[$assignments[$i]]['income'] += $customer[0];
    $clusterSums[$assignments[$i]]['spending'] += $customer[1];
    $clusterSums[$assignments[$i]]['count']++;
}

echo "\n--- Segmentation report ---\n";
foreach ($clusterSums as $id => $sums) {
    $avgIncome = $sums['income'] / $sums['count'];
    $avgSpending = $sums['spending'] / $sums['count'];

    printf(
        "Group %d: %2d customers | income %5.1fk$ | spending %5.1f | %s\n",
        $id,
        $sums['count'],
        $avgIncome,
        $avgSpending,
        describe($avgIncome, $avgSpending, $meanIncome, $meanSpending)
    );
}

// --- 5. Optional: locate one specific customer ---------------------------------------
if ($argc >= 3) {
    $customer = [[(float) $argv[1], (float) $argv[2]]];
    $cluster = $kmeans->predict($scaler->transform($customer))[0];

    printf(
        "\nA customer earning %sk$ with spending score %s belongs to group %d (%s).\n",
        $argv[1],
        $argv[2],
        $cluster,
        describe((float) $argv[1], (float) $argv[2], $meanIncome, $meanSpending)
    );
} else {
    echo "\nTip: php segment.php <income_k> <spending_score> to locate a customer.\n";
}

/**
 * Tiny rule-based "business interpretation" of a position relative to
 * the dataset averages - the step where human insight meets the algorithm.
 */
function describe(float $income, float $spending, float $meanIncome, float $meanSpending): string
{
    $highIncome = $income >= $meanIncome;
    $highSpending = $spending >= $meanSpending;

    if ($highIncome && $highSpending) {
        return 'VIP - keep them happy, they pay and they spend';
    }
    if ($highIncome && !$highSpending) {
        return 'Saver - has money, spends little. Try premium offers';
    }
    if (!$highIncome && $highSpending) {
        return 'Enthusiast - loves spending on a budget. Push affordable deals';
    }

    return 'Careful - low income, low spending. Do not burn ad budget here';
}
