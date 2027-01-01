<?php

declare(strict_types=1);

use ML\Classification\GaussianNaiveBayes;
use ML\Classification\KNearestNeighbors;
use ML\Classification\LinearSVC;
use ML\Classification\LogisticRegression;
use ML\Classification\MultinomialNaiveBayes;
use ML\Classification\Perceptron;

/*
 * Tests for the classifiers: logistic regression, KNN, both naive
 * Bayes flavors, the perceptron and the linear SVM.
 */

/** Helper: fraction of predictions that match the targets. */
function classif_accuracy(array $predictions, array $targets): float
{
    $correct = 0;
    foreach ($predictions as $i => $prediction) {
        if ($prediction === $targets[$i]) {
            $correct++;
        }
    }

    return $correct / count($targets);
}

/** Two well-separated 2D blobs (cluster 'a' vs cluster 'b'). */
function classif_two_blobs(): array
{
    $samples = [
        [0.0, 0.0], [0.5, 0.2], [0.2, 0.7], [0.3, 0.1],
        [0.6, 0.5], [0.1, 0.4], [0.4, 0.3], [0.2, 0.2],
        [4.0, 4.0], [4.5, 4.2], [4.2, 4.7], [4.3, 4.1],
        [4.6, 4.5], [4.1, 4.4], [4.4, 4.3], [4.2, 4.2],
    ];
    $targets = array_merge(
        array_fill(0, 8, 'a'),
        array_fill(0, 8, 'b')
    );

    return [$samples, $targets];
}

/** Three well-separated 2D clusters: 'a', 'b' and 'c'. */
function classif_three_blobs(): array
{
    $samples = [
        [0.0, 0.0], [0.4, 0.2], [0.2, 0.5], [0.5, 0.4], [0.1, 0.1],
        [5.0, 0.0], [5.4, 0.2], [5.2, 0.5], [5.5, 0.4], [5.1, 0.1],
        [2.5, 5.0], [2.9, 5.2], [2.7, 5.5], [3.0, 5.4], [2.6, 5.1],
    ];
    $targets = array_merge(
        array_fill(0, 5, 'a'),
        array_fill(0, 5, 'b'),
        array_fill(0, 5, 'c')
    );

    return [$samples, $targets];
}

/*
 * ---------------------------------------------------------------------------
 * LogisticRegression
 * ---------------------------------------------------------------------------
 */

test('LogisticRegression separates two blobs perfectly', function () {
    [$samples, $targets] = classif_two_blobs();

    $model = new LogisticRegression();
    $model->train($samples, $targets);

    assertEqual(1.0, classif_accuracy($model->predict($samples), $targets));

    // New points clearly inside each cluster.
    assertEqual(['a', 'b'], $model->predict([[0.1, 0.1], [4.4, 4.4]]));
});

test('LogisticRegression probabilities are sane and class order documented', function () {
    [$samples, $targets] = classif_two_blobs();

    $model = new LogisticRegression();
    $model->train($samples, $targets);

    // Classes keep first-seen order; the SECOND one is positive.
    assertEqual(['a', 'b'], $model->classes());

    $probabilities = $model->predictProbability([[0.1, 0.1], [4.4, 4.4]]);

    foreach ($probabilities as $p) {
        assertTrue($p > 0.0 && $p < 1.0, "probability {$p} must be in (0, 1)");
    }
    assertTrue($probabilities[0] < 0.5, "cluster 'a' must be below 0.5 for positive 'b'");
    assertTrue($probabilities[1] > 0.5, "cluster 'b' must be above 0.5 for positive 'b'");
});

test('LogisticRegression handles three classes via one-vs-rest', function () {
    [$samples, $targets] = classif_three_blobs();

    $model = new LogisticRegression();
    $model->train($samples, $targets);

    assertEqual(['a', 'b', 'c'], $model->classes());
    assertEqual(1.0, classif_accuracy($model->predict($samples), $targets));

    // Multiclass predictProbability: probability of the winning class.
    foreach ($model->predictProbability($samples) as $p) {
        assertTrue($p > 0.0 && $p < 1.0, "winning probability {$p} must be in (0, 1)");
        assertTrue($p > 1.0 / 3.0, 'the winning class should hold most of the mass');
    }
});

test('LogisticRegression refuses to predict before training', function () {
    try {
        (new LogisticRegression())->predict([[1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }
});

/*
 * ---------------------------------------------------------------------------
 * KNearestNeighbors
 * ---------------------------------------------------------------------------
 */

test('KNN with k = 1 memorizes every distinct training point', function () {
    $samples = [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]];
    $targets = ['a', 'b', 'c', 'd'];

    $model = new KNearestNeighbors(k: 1);
    $model->train($samples, $targets);

    assertEqual($targets, $model->predict($samples));
    assertEqual(['a', 'b', 'c', 'd'], $model->classes());
});

test('KNN distance weighting can overrule a uniform majority', function () {
    // Query [0.4]: neighbors are 'a' at 0.4, 'b' at 0.6, 'b' at 1.7.
    // Uniform k=3: 'b' wins the 2-vs-1 vote.
    // Distance-weighted: 'a' gets 1/0.4 = 2.5 vote power while both
    // 'b' neighbors together only get ~2.25 - so 'a' wins.
    $samples = [[0.0], [1.0], [2.1]];
    $targets = ['a', 'b', 'b'];

    $uniform = new KNearestNeighbors(k: 3, weights: 'uniform');
    $uniform->train($samples, $targets);
    assertEqual(['b'], $uniform->predict([[0.4]]));

    $distance = new KNearestNeighbors(k: 3, weights: 'distance');
    $distance->train($samples, $targets);
    assertEqual(['a'], $distance->predict([[0.4]]));
});

test('KNN supports manhattan distance and matches euclidean on axis data', function () {
    // The point [0, 0] is unambiguous under both metrics.
    $samples = [[0.0, 0.0], [5.0, 5.0], [0.2, 0.1], [4.8, 5.2]];
    $targets = ['near', 'far', 'near', 'far'];

    foreach (['euclidean', 'manhattan'] as $distance) {
        $model = new KNearestNeighbors(k: 3, distance: $distance);
        $model->train($samples, $targets);
        assertEqual(['near', 'far'], $model->predict([[0.1, 0.1], [5.0, 5.0]]));
    }
});

test('KNN rejects invalid constructor arguments', function () {
    foreach ([
        [0, 'euclidean', 'uniform'],
        [-3, 'euclidean', 'uniform'],
        [3, 'chebyshev', 'uniform'],
        [3, 'euclidean', 'rank'],
    ] as [$k, $distance, $weights]) {
        try {
            new KNearestNeighbors(k: $k, distance: $distance, weights: $weights);
            throw new RuntimeException('expected InvalidArgumentException');
        } catch (InvalidArgumentException $e) {
            assertTrue(true);
        }
    }
});

test('KNN refuses to predict before training', function () {
    try {
        (new KNearestNeighbors())->predict([[1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }
});

/*
 * ---------------------------------------------------------------------------
 * GaussianNaiveBayes
 * ---------------------------------------------------------------------------
 */

test('GaussianNaiveBayes separates two 1D clusters perfectly', function () {
    $samples = [[-1.0], [-0.5], [0.0], [0.5], [-0.8], [9.5], [10.0], [10.5], [9.0], [10.2]];
    $targets = ['low', 'low', 'low', 'low', 'low', 'high', 'high', 'high', 'high', 'high'];

    $model = new GaussianNaiveBayes();
    $model->train($samples, $targets);

    assertEqual(1.0, classif_accuracy($model->predict($samples), $targets));
    assertEqual(['low', 'high'], $model->predict([[-0.2], [10.1]]));
});

test('GaussianNaiveBayes probabilities are normalized per sample', function () {
    $samples = [[-1.0], [-0.5], [0.0], [0.5], [-0.8], [9.5], [10.0], [10.5], [9.0], [10.2]];
    $targets = array_merge(array_fill(0, 5, 'low'), array_fill(0, 5, 'high'));

    $model = new GaussianNaiveBayes();
    $model->train($samples, $targets);

    $probabilities = $model->predictProbability([[0.0], [10.0]]);

    foreach ($probabilities as $perClass) {
        assertClose(1.0, array_sum($perClass), 1e-9, 'probabilities must sum to 1');
    }
    assertClose(1.0, $probabilities[0]['low'], 0.01, 'the low cluster must be near-certain');
    assertClose(1.0, $probabilities[1]['high'], 0.01, 'the high cluster must be near-certain');
});

test('GaussianNaiveBayes refuses to predict before training', function () {
    try {
        (new GaussianNaiveBayes())->predict([[1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }
});

/*
 * ---------------------------------------------------------------------------
 * MultinomialNaiveBayes
 * ---------------------------------------------------------------------------
 */

/** Spam-vs-ham counts over the vocabulary ['buy', 'cheap', 'meeting', 'report']. */
function classif_spam_corpus(): array
{
    $samples = [
        [3.0, 2.0, 0.0, 0.0],   // spam
        [5.0, 3.0, 0.0, 0.0],   // spam
        [0.0, 0.0, 4.0, 2.0],   // ham
        [0.0, 0.0, 3.0, 5.0],   // ham
    ];
    $targets = ['spam', 'spam', 'ham', 'ham'];

    return [$samples, $targets];
}

test('MultinomialNaiveBayes classifies a hand-built spam vocabulary', function () {
    [$samples, $targets] = classif_spam_corpus();

    $model = new MultinomialNaiveBayes();
    $model->train($samples, $targets);

    assertEqual(['spam', 'ham'], $model->classes());

    // "buy cheap buy buy" is spam; "meeting report meeting" is ham.
    assertEqual(['spam', 'ham'], $model->predict([[4.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 1.0]]));

    // Training corpus itself is classified perfectly.
    assertEqual($targets, $model->predict($samples));
});

test('MultinomialNaiveBayes smoothing survives words never seen in a class', function () {
    [$samples, $targets] = classif_spam_corpus();

    $model = new MultinomialNaiveBayes(alpha: 1.0);
    $model->train($samples, $targets);

    // 'report' (feature 3) NEVER appeared in spam. Without smoothing
    // its probability would be 0 and the whole product would collapse;
    // with alpha = 1 the model calmly still says 'ham'.
    $predictions = $model->predict([[0.0, 0.0, 1.0, 2.0]]);
    assertEqual(['ham'], $predictions);

    // Probabilities still behave: they sum to ~1 per sample.
    $probabilities = $model->predictProbability([[0.0, 0.0, 1.0, 2.0]]);
    assertClose(1.0, array_sum($probabilities[0]), 1e-9);
    assertTrue($probabilities[0]['ham'] > $probabilities[0]['spam']);
});

test('MultinomialNaiveBayes rejects alpha <= 0', function () {
    foreach ([0.0, -1.0] as $alpha) {
        try {
            new MultinomialNaiveBayes(alpha: $alpha);
            throw new RuntimeException('expected InvalidArgumentException');
        } catch (InvalidArgumentException $e) {
            assertTrue(str_contains($e->getMessage(), 'alpha'));
        }
    }
});

/*
 * ---------------------------------------------------------------------------
 * Perceptron
 * ---------------------------------------------------------------------------
 */

test('Perceptron learns the AND function (linearly separable)', function () {
    $samples = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
    $targets = ['no', 'yes', 'yes', 'yes'];

    $model = new Perceptron();
    $model->train($samples, $targets);

    assertEqual(1.0, classif_accuracy($model->predict($samples), $targets));
    assertEqual(['no', 'yes'], $model->classes());
});

test('Perceptron separates two blobs and stays reproducible', function () {
    [$samples, $targets] = classif_two_blobs();

    $first = new Perceptron();
    $first->train($samples, $targets);
    $predictions = $first->predict($samples);

    assertEqual(1.0, classif_accuracy($predictions, $targets));

    // Same seed -> identical model -> identical predictions.
    $second = new Perceptron(seed: 42);
    $second->train($samples, $targets);
    assertEqual($predictions, $second->predict($samples));
});

test('Perceptron rejects more than two classes and points at LogisticRegression', function () {
    $samples = [[0.0], [5.0], [10.0]];
    $targets = ['a', 'b', 'c'];

    try {
        (new Perceptron())->train($samples, $targets);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'LogisticRegression'));
    }
});

test('Perceptron refuses to predict before training', function () {
    try {
        (new Perceptron())->predict([[1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }
});

/*
 * ---------------------------------------------------------------------------
 * LinearSVC
 * ---------------------------------------------------------------------------
 */

test('LinearSVC separates two blobs with a wide margin', function () {
    [$samples, $targets] = classif_two_blobs();

    $model = new LinearSVC();
    $model->train($samples, $targets);

    assertEqual(1.0, classif_accuracy($model->predict($samples), $targets));
    assertEqual(['a', 'b'], $model->classes());

    // Fresh points on either side of the street.
    assertEqual(['a', 'b'], $model->predict([[0.0, 0.5], [4.5, 4.5]]));
});

test('LinearSVC handles three classes via one-vs-rest', function () {
    [$samples, $targets] = classif_three_blobs();

    $model = new LinearSVC();
    $model->train($samples, $targets);

    assertEqual(['a', 'b', 'c'], $model->classes());
    assertEqual(1.0, classif_accuracy($model->predict($samples), $targets));
});

test('LinearSVC rejects bad constructor arguments and untrained predict', function () {
    foreach ([[0.0, 1.0], [-1.0, 1.0]] as [$learningRate, $cost]) {
        try {
            new LinearSVC(learningRate: $learningRate, cost: $cost);
            throw new RuntimeException('expected InvalidArgumentException');
        } catch (InvalidArgumentException) {
            assertTrue(true);
        }
    }

    try {
        (new LinearSVC())->predict([[1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }
});
