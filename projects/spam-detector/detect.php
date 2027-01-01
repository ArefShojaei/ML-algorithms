<?php

/**
 * Project: Spam Detector
 * ------------------------
 * A complete text-classification CLI: reads labeled messages from CSV,
 * converts text into word-count vectors (bag of words - the classic
 * feature-engineering step), trains Multinomial Naive Bayes, reports
 * precision/recall (the metrics that matter for spam), and finally
 * judges messages typed on the command line.
 *
 * Usage:
 *   php detect.php                          -> train + show evaluation report
 *   php detect.php "win a free prize now"   -> also judge a specific message
 */

declare(strict_types=1);

require __DIR__ . '/../../autoload.php';

use ML\Classification\MultinomialNaiveBayes;
use ML\Metrics\ClassificationReport;
use ML\Metrics\ConfusionMatrix;
use ML\ModelSelection\TrainTestSplit;
use ML\Support\Dataset;

// --- 1. Load messages ---------------------------------------------------------
$dataset = Dataset::fromCsv(__DIR__ . '/data/messages.csv', true, 'label');
$messages = $dataset->samples();
$labels = $dataset->targets();

echo 'Loaded ' . $dataset->count() . " messages (" . count(array_keys($labels, 'spam')) . " spam, " . count(array_keys($labels, 'ham')) . " ham).\n";

// --- 2. Feature engineering: text -> word counts -------------------------------
// A model cannot read words; it can only count. The vocabulary is built
// from TRAINING messages only (see the split below) - exactly like fitting
// a scaler, building the vocabulary on test data would leak information.
// (Dataset rows are arrays: a message row is [0 => 'text'].)
$split = TrainTestSplit::split($messages, $labels, testSize: 0.25, seed: 42);

$textOf = static fn (array $row): string => (string) $row[0];

$vocabulary = [];
foreach ($split['train_samples'] as $row) {
    foreach (tokenize($textOf($row)) as $word) {
        $vocabulary[$word] = true;
    }
}
$vocabulary = array_keys($vocabulary);
$vocabularyIndex = array_flip($vocabulary);

printf("Vocabulary built from training messages: %d words.\n", count($vocabulary));

// --- 3. Convert every message to a count vector -----------------------------------
$count = static function (array $messageSet) use ($vocabularyIndex, $textOf): array {
    return array_map(
        static fn (array $row): array => toWordCounts($textOf($row), $vocabularyIndex),
        $messageSet
    );
};

$trainFeatures = $count($split['train_samples']);
$testFeatures = $count($split['test_samples']);

// --- 4. Train -----------------------------------------------------------------------
$model = new MultinomialNaiveBayes();
$model->train($trainFeatures, $split['train_targets']);

// --- 5. Evaluate with the metrics spam filters actually need -------------------------
$predicted = $model->predict($testFeatures);
$report = ClassificationReport::generate($split['test_targets'], $predicted);

echo "\n--- Evaluation on unseen messages ---\n";
printf("Accuracy : %.0f%%\n", $report['accuracy'] * 100);
printf("Spam precision : %.2f  (of flagged, how many really spam)\n", $report['per_class']['spam']['precision'] ?? 0);
printf("Spam recall    : %.2f  (of true spam, how much we caught)\n", $report['per_class']['spam']['recall'] ?? 0);

echo "\nConfusion matrix (rows = truth, cols = prediction):\n";
echo ConfusionMatrix::prettyPrint(ConfusionMatrix::compute($split['test_targets'], $predicted));

// --- 6. Judge a message from the command line -------------------------------------------
if ($argc >= 2) {
    $text = implode(' ', array_slice($argv, 1));
    $features = [toWordCounts($text, $vocabularyIndex)];
    $probabilities = $model->predictProbability($features)[0];

    printf("\n\"%s\"\n  -> %s (%.1f%% spam probability)\n", $text, $model->predict($features)[0], $probabilities['spam'] * 100);
} else {
    echo "\nTip: php detect.php \"your message here\" to test a message.\n";
}

// ---------------------------------------------------------------------------
// Small text helpers
// ---------------------------------------------------------------------------

/** Split a text into lowercase words (letters + digits only). */
function tokenize(string $text): array
{
    preg_match_all('/[a-z0-9]+/', strtolower($text), $matches);

    return $matches[0];
}

/** Turn one message into a word-count row aligned with the vocabulary. */
function toWordCounts(string $text, array $vocabularyIndex): array
{
    $row = array_fill(0, count($vocabularyIndex), 0);

    foreach (tokenize($text) as $word) {
        if (isset($vocabularyIndex[$word])) {
            $row[$vocabularyIndex[$word]]++;
        }
        // Unknown words are ignored: the vocabulary is fixed after training.
    }

    return $row;
}
