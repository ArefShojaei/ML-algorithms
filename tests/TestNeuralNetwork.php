<?php

declare(strict_types=1);

use ML\NeuralNetwork\MultilayerPerceptron;

/*
 * MultilayerPerceptron tests: the classic XOR problem (which no
 * linear model can solve), a 3-class blob dataset, probability
 * outputs, the loss history, and the error cases.
 */

test('MLP solves the XOR problem', function () {
    // XOR: the four corners of a square, labeled by "inputs differ?".
    // A straight line cannot separate these - the hidden layer must
    // bend the boundary. Fixed seed => deterministic result.
    $samples = [[0, 0], [0, 1], [1, 0], [1, 1]];
    $targets = [0, 1, 1, 0];

    $mlp = new MultilayerPerceptron(
        hiddenLayers: [8],
        learningRate: 0.5,
        epochs: 4000,
        seed: 42
    );
    $mlp->train($samples, $targets);

    assertEqual([0, 1, 1, 0], $mlp->predict($samples));
});

test('MLP loss history visibly decreases on easy data', function () {
    $samples = [[0, 0], [0, 1], [1, 0], [1, 1]];
    $targets = [0, 1, 1, 0];

    $mlp = new MultilayerPerceptron(hiddenLayers: [16], learningRate: 0.5, epochs: 2000, seed: 42);
    $mlp->train($samples, $targets);

    $history = $mlp->lossHistory();
    assertEqual(2000, count($history));
    assertTrue($history[0] > end($history), 'the first loss must be bigger than the last');
    assertTrue(end($history) < 0.1, 'the final loss on solvable data should be tiny');
});

test('MLP classifies three well-separated blobs', function () {
    // Three little point clouds around distant centers; the offsets
    // make the blobs fuzzy but still clearly separated. String labels
    // prove the classifier is not limited to integers.
    $offsets = [[0.0, 0.0], [0.3, -0.2], [-0.3, 0.2], [0.1, 0.4], [-0.1, -0.4]];

    $samples = [];
    $targets = [];
    $centers = [[0.0, 0.0], [6.0, 6.0], [6.0, -6.0]];
    foreach (['a', 'b', 'c'] as $classIndex => $label) {
        foreach ($offsets as [$dx, $dy]) {
            $samples[] = [$centers[$classIndex][0] + $dx, $centers[$classIndex][1] + $dy];
            $targets[] = $label;
        }
    }

    $mlp = new MultilayerPerceptron(hiddenLayers: [10], learningRate: 0.3, epochs: 600, seed: 42);
    $mlp->train($samples, $targets);

    assertEqual($targets, $mlp->predict($samples));
    assertEqual(['a', 'b', 'c'], $mlp->classes());
});

test('MLP predictProbability rows sum to one and align with classes', function () {
    $samples = [
        [0.0, 0.0], [0.2, 0.1], [-0.1, 0.2],
        [5.0, 5.0], [5.2, 4.9], [4.8, 5.1],
        [5.0, -5.0], [5.1, -5.2], [4.9, -4.8],
    ];
    $targets = ['a', 'a', 'a', 'b', 'b', 'b', 'c', 'c', 'c'];

    $mlp = new MultilayerPerceptron(hiddenLayers: [10], learningRate: 0.3, epochs: 600, seed: 42);
    $mlp->train($samples, $targets);

    $probabilities = $mlp->predictProbability($samples);
    assertEqual(9, count($probabilities));

    foreach ($probabilities as $i => $row) {
        assertEqual(3, count($row), "row {$i} must have one probability per class");
        assertClose(1.0, array_sum($row), 1e-6, "probabilities must sum to 1");
    }

    // The class the network is most confident about must match predict().
    foreach ($probabilities as $i => $row) {
        $best = array_keys($row, max($row))[0];
        assertEqual($mlp->classes()[$best], $mlp->predict([$samples[$i]])[0]);
    }
});

test('MLP binary problems expose a probability for each of the two classes', function () {
    $samples = [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]];
    $targets = ['low', 'low', 'low', 'high', 'high', 'high'];

    $mlp = new MultilayerPerceptron(hiddenLayers: [4], learningRate: 0.3, epochs: 400, seed: 42);
    $mlp->train($samples, $targets);

    $probabilities = $mlp->predictProbability([[1.5], [5.5]]);
    assertEqual(2, count($probabilities[0]));
    assertClose(1.0, array_sum($probabilities[0]), 1e-6);
    assertClose(1.0, array_sum($probabilities[1]), 1e-6);

    // Near the training data the network should lean the right way.
    assertTrue($probabilities[0][0] > $probabilities[0][1], 'x=1.5 should lean towards "low"');
    assertTrue($probabilities[1][1] > $probabilities[1][0], 'x=5.5 should lean towards "high"');
});

test('MLP refuses to answer before training', function () {
    $mlp = new MultilayerPerceptron();

    try {
        $mlp->predict([[1.0, 2.0]]);
        throw new RuntimeException('expected RuntimeException for predict before train');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }

    try {
        $mlp->predictProbability([[1.0, 2.0]]);
        throw new RuntimeException('expected RuntimeException for predictProbability before train');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }

    try {
        $mlp->lossHistory();
        throw new RuntimeException('expected RuntimeException for lossHistory before train');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }

    try {
        $mlp->classes();
        throw new RuntimeException('expected RuntimeException for classes before train');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }
});

test('MLP rejects invalid constructor arguments and bad data', function () {
    foreach ([[0], [-3], [2.5], ['big'], []] as $badLayers) {
        try {
            new MultilayerPerceptron(hiddenLayers: $badLayers);
            throw new RuntimeException('expected InvalidArgumentException for hiddenLayers ' . json_encode($badLayers));
        } catch (InvalidArgumentException $e) {
            assertTrue(str_contains($e->getMessage(), 'hidden'));
        }
    }

    try {
        new MultilayerPerceptron(learningRate: 0.0);
        throw new RuntimeException('expected InvalidArgumentException for learningRate = 0');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'learningRate'));
    }

    $mlp = new MultilayerPerceptron();

    // Empty samples / mismatched targets.
    try {
        $mlp->train([], []);
        throw new RuntimeException('expected InvalidArgumentException for empty data');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'non-zero'));
    }

    // Non-numeric feature values.
    try {
        $mlp->train([[1.0, 'oops']], ['a']);
        throw new RuntimeException('expected InvalidArgumentException for non-numeric sample');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'numbers'));
    }
});

test('MLP training is deterministic thanks to the seed', function () {
    $samples = [[0, 0], [0, 1], [1, 0], [1, 1]];
    $targets = [0, 1, 1, 0];

    $first = new MultilayerPerceptron(hiddenLayers: [8], learningRate: 0.5, epochs: 500, seed: 7);
    $first->train($samples, $targets);

    $second = new MultilayerPerceptron(hiddenLayers: [8], learningRate: 0.5, epochs: 500, seed: 7);
    $second->train($samples, $targets);

    assertEqual($first->lossHistory(), $second->lossHistory(), 'same seed must give the same losses');
});
