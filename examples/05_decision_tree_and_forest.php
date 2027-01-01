<?php

/**
 * Example 05 - Decision Tree & Random Forest: should the loan be approved?
 *
 * Run: php examples/05_decision_tree_and_forest.php
 *
 * The idea: a decision tree plays 20-questions with the data
 * ("income > 40k? no -> deny"). A single tree overfits easily;
 * a whole forest of slightly-different trees voting together
 * is far more robust.
 */

declare(strict_types=1);

require __DIR__ . '/../autoload.php';

use ML\Classification\DecisionTreeClassifier;
use ML\Ensemble\RandomForestClassifier;
use ML\Metrics\Accuracy;
use ML\ModelSelection\TrainTestSplit;

// --- 1. The data: [income ($k), debt ($k), age] -> approve / deny ----------
$samples = [
    [20, 15, 22], [25, 10, 25], [22, 12, 23],      // low income  -> deny
    [28, 14, 27], [24, 8, 26],
    [80, 5, 40], [90, 8, 45], [75, 3, 38],         // high income -> approve
    [85, 10, 50], [70, 6, 42],
    [45, 20, 30], [48, 18, 35], [50, 25, 28],      // medium income + high debt -> deny
    [52, 22, 33], [47, 19, 31],
    [55, 4, 55], [58, 6, 60], [60, 3, 58],         // medium income + low debt -> approve
    [53, 5, 57], [62, 7, 62],
];
$labels = [
    'deny', 'deny', 'deny', 'deny', 'deny',
    'approve', 'approve', 'approve', 'approve', 'approve',
    'deny', 'deny', 'deny', 'deny', 'deny',
    'approve', 'approve', 'approve', 'approve', 'approve',
];

// --- 2. Honest evaluation: split into train and test -------------------------
$split = TrainTestSplit::split($samples, $labels, testSize: 0.3, seed: 42);

// --- 3. One deep tree: interpretable, but memorizes ---------------------------
$tree = new DecisionTreeClassifier(maxDepth: 10);
$tree->train($split['train_samples'], $split['train_targets']);
printf(
    "Single tree : train %.0f%% | test %.0f%%\n",
    Accuracy::score($split['train_targets'], $tree->predict($split['train_samples'])) * 100,
    Accuracy::score($split['test_targets'], $tree->predict($split['test_samples'])) * 100
);

// The tree can explain itself in plain words:
echo "\nHow the tree decides:\n";
foreach (array_slice($tree->rules(), 0, 5) as $rule) {
    echo '  ' . $rule . "\n";
}

// --- 4. A forest: many trees voting ---------------------------------------------
$forest = new RandomForestClassifier(nEstimators: 25, maxDepth: 10, seed: 42);
$forest->train($split['train_samples'], $split['train_targets']);
printf(
    "\nForest      : train %.0f%% | test %.0f%%\n",
    Accuracy::score($split['train_targets'], $forest->predict($split['train_samples'])) * 100,
    Accuracy::score($split['test_targets'], $forest->predict($split['test_samples'])) * 100
);

// --- 5. Which features mattered? ---------------------------------------------------
echo "\nFeature importance (income, debt, age):\n";
foreach ($forest->featureImportance() as $feature => $score) {
    printf("  feature_%d : %.2f\n", $feature, $score);
}
