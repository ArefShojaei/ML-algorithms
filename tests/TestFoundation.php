<?php

declare(strict_types=1);

use ML\Regression\LinearRegression;
use ML\Support\Dataset;
use ML\Support\Math;
use ML\Support\Matrix;

/*
 * Foundation tests: math helpers, matrix operations, dataset
 * handling and the reference LinearRegression implementation.
 */

test('Math::mean and Math::sum', function () {
    assertClose(6.0, Math::sum([1, 2, 3]));
    assertClose(4.0, Math::mean([2, 4, 6]));
    assertClose(3.0, Math::median([1, 3, 10]));
    assertClose(6.5, Math::median([1, 3, 10, 20]));
});

test('Math::variance and stddev', function () {
    // variance([2, 4, 6]) = mean of [(2-4)^2, (4-4)^2, (6-4)^2] = 8/3
    assertClose(8.0 / 3.0, Math::variance([2, 4, 6]));
    assertClose(0.0, Math::stddev([1.0]), 1e-9, 'stddev of a single value is 0');
});

test('Math::distance, dot, argmax, sigmoid', function () {
    assertClose(5.0, Math::euclideanDistance([0, 0], [3, 4]));
    // Manhattan: 3 blocks east + 4 blocks north = 7.
    assertClose(7.0, Math::manhattanDistance([0, 0], [3, 4]));
    assertClose(32.0, Math::dot([1, 2, 3], [4, 5, 6]));
    assertEqual(1, Math::argmax([3, 9, 5]));
    assertClose(0.5, Math::sigmoid(0.0));
    assertEqual(['a', 'b', 'c'], Math::unique(['a', 'b', 'a', 'c']));
});

test('Matrix operations', function () {
    $m = [[1.0, 2.0], [3.0, 4.0]];

    assertEqual(['rows' => 2, 'cols' => 2], Matrix::shape($m));
    assertEqual([[1.0, 3.0], [2.0, 4.0]], Matrix::transpose($m));
    assertEqual([[7.0, 10.0], [15.0, 22.0]], Matrix::multiply($m, $m));
    assertEqual([[2.0, 4.0], [6.0, 8.0]], Matrix::add($m, $m));
    assertEqual([[2.0, 4.0], [6.0, 8.0]], Matrix::scale($m, 2.0));

    $inv = Matrix::inverse($m);
    // m * m^-1 must be the identity matrix.
    $product = Matrix::multiply($m, $inv);
    assertClose(1.0, $product[0][0]);
    assertClose(0.0, $product[0][1]);
    assertClose(0.0, $product[1][0]);
    assertClose(1.0, $product[1][1]);
});

test('Matrix::inverse rejects singular matrices', function () {
    try {
        Matrix::inverse([[1.0, 2.0], [2.0, 4.0]]);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'singular'));
    }
});

test('Dataset keeps samples and targets in sync', function () {
    $dataset = Dataset::fromArray([[1, 2], [3, 4], [5, 6]], [10, 20, 30]);
    assertEqual(3, $dataset->count());
    assertEqual([1, 3, 5], $dataset->column(0));

    $shuffled = $dataset->shuffle(seed: 42);
    assertEqual(3, $shuffled->count());

    // Shuffle must keep pairs together: target = 5 * second feature.
    foreach ($shuffled->samples() as $i => $sample) {
        assertEqual($sample[1] * 5, $shuffled->targets()[$i]);
    }
});

test('Dataset::fromCsv loads rows and targets', function () {
    $path = tempnam(sys_get_temp_dir(), 'csv');
    file_put_contents($path, "size,rooms,price\n120,3,245000\n80,2,180000\n");

    $dataset = Dataset::fromCsv($path, true, 'price');
    assertEqual(2, $dataset->count());
    assertEqual([[120.0, 3.0], [80.0, 2.0]], $dataset->samples());
    assertEqual([245000.0, 180000.0], $dataset->targets());
    unlink($path);
});

test('LinearRegression normal equation fits y = 2x + 1 exactly', function () {
    $x = [[1.0], [2.0], [3.0], [4.0], [5.0]];
    $y = [3.0, 5.0, 7.0, 9.0, 11.0];

    $model = new LinearRegression();
    $model->train($x, $y);

    assertClose(2.0, $model->coefficients()[0], 1e-9);
    assertClose(1.0, $model->intercept(), 1e-9);
    assertClose(21.0, $model->predict([[10.0]])[0], 1e-6);
});

test('LinearRegression gradient descent fits the same line', function () {
    $x = [[1.0], [2.0], [3.0], [4.0], [5.0]];
    $y = [3.0, 5.0, 7.0, 9.0, 11.0];

    $model = new LinearRegression(learningRate: 0.1, maxIterations: 5000, solver: 'gradient-descent');
    $model->train($x, $y);

    assertClose(2.0, $model->coefficients()[0], 0.01);
    assertClose(1.0, $model->intercept(), 0.05);
    assertClose(21.0, $model->predict([[10.0]])[0], 0.1);
});

test('LinearRegression multi-feature fit', function () {
    // price = 10 * size + 50 * rooms + 100
    $x = [[100, 3], [80, 2], [120, 4], [60, 2], [150, 5]];
    $y = [1250, 1000, 1500, 800, 1850];

    $model = new LinearRegression();
    $model->train($x, $y);

    $prediction = $model->predict([[130, 4]])[0];
    assertClose(10 * 130 + 50 * 4 + 100, $prediction, 1e-6);
});

test('LinearRegression refuses to predict before training', function () {
    try {
        (new LinearRegression())->predict([[1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }
});
