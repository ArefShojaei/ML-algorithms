<?php

/**
 * Example 04 - Multinomial Naive Bayes: the classic spam filter.
 *
 * Run: php examples/04_naive_bayes_spam.php
 *
 * The idea: spam and ham use words with different frequencies.
 * "Buy cheap pills now" looks statistically like spam emails;
 * "please review the meeting report" looks like ham.
 * We turn each message into WORD COUNTS and let Bayes do the rest.
 */

declare(strict_types=1);

require __DIR__ . '/../autoload.php';

use ML\Classification\MultinomialNaiveBayes;
use ML\Metrics\ClassificationReport;

// --- 1. The data: word-count vectors + labels -------------------------------
// Vocabulary:  0=buy  1=cheap  2=pills  3=meeting  4=report  5=friend
$messages = [
    [3, 2, 1, 0, 0, 0],   // "buy buy buy cheap cheap pills"
    [2, 3, 2, 0, 0, 0],
    [4, 1, 0, 0, 1, 0],
    [0, 0, 0, 2, 1, 2],
    [0, 0, 0, 3, 2, 1],
    [1, 0, 0, 2, 3, 3],
    [0, 1, 1, 0, 0, 1],
];
$labels = ['spam', 'spam', 'spam', 'ham', 'ham', 'ham', 'ham'];

// --- 2. Train ------------------------------------------------------------------
$model = new MultinomialNaiveBayes();
$model->train($messages, $labels);

// --- 3. Classify new messages -----------------------------------------------------
$newMessages = [
    [2, 2, 1, 0, 0, 0],   // very "spammy" word counts
    [0, 0, 0, 1, 2, 2],   // very "hammy" word counts
];
$probabilities = $model->predictProbability($newMessages);
$predictions = $model->predict($newMessages);

foreach ($newMessages as $i => $message) {
    printf(
        "Message %d -> %s (%.1f%% spam probability)\n",
        $i + 1,
        $predictions[$i],
        $probabilities[$i]['spam'] * 100
    );
}

// --- 4. Full quality report -------------------------------------------------------
// (Demo of ClassificationReport on the training messages themselves - in
// real projects, always evaluate on a held-out test set: see example 09.)
$predicted = $model->predict($messages);
print_r(ClassificationReport::generate($labels, $predicted));
