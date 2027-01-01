<?php

declare(strict_types=1);

use ML\Regression\LinearRegression;
use ML\Regression\PolynomialRegression;
use ML\Regression\RidgeRegression;

/*
 * Tests for the regressors beyond the plain linear one:
 * RidgeRegression (shrinkage) and PolynomialRegression (curves).
 */

test('Ridge with alpha = 0 matches LinearRegression exactly', function () {
    $x = [[1.0, 2.0], [2.0, 1.0], [3.0, 3.0], [4.0, 2.0], [5.0, 4.0]];
    $y = [7.0, 8.0, 14.0, 15.0, 21.0];

    $plain = new LinearRegression();
    $plain->train($x, $y);

    $ridge = new RidgeRegression(alpha: 0.0);
    $ridge->train($x, $y);

    foreach ($plain->coefficients() as $j => $coefficient) {
        assertClose($coefficient, $ridge->coefficients()[$j], 1e-9, "coefficient {$j}");
    }
    assertClose($plain->intercept(), $ridge->intercept(), 1e-9, 'intercept');

    // Same weights must give the same predictions.
    foreach ($x as $i => $row) {
        assertClose($plain->predict([$row])[0], $ridge->predict([$row])[0], 1e-9);
    }
});

/** Near-duplicate features + noise in y: plain regression blows up here. */
function regression_collinear_data(): array
{
    $wiggle = [0.001, -0.001, 0.002, -0.002, 0.0015, -0.0015, 0.001, -0.001, 0.002, -0.002];
    $noise = [0.5, -0.3, 0.2, -0.4, 0.3, -0.5, 0.4, -0.2, 0.1, -0.1];

    $x = [];
    $y = [];
    for ($i = 0; $i < 10; $i++) {
        $x1 = $i + 1.0;
        // x2 is x1 plus a whisper of wiggle: heavily correlated.
        $x[] = [$x1, $x1 + $wiggle[$i]];
        $y[] = 2.0 * $x1 + $noise[$i];
    }

    return [$x, $y];
}

test('Ridge shrinks weights below plain LinearRegression on correlated features', function () {
    [$x, $y] = regression_collinear_data();

    $plain = new LinearRegression();
    $plain->train($x, $y);

    $ridge = new RidgeRegression(alpha: 1.0);
    $ridge->train($x, $y);

    $plainMagnitude = array_sum(array_map('abs', $plain->coefficients()));
    $ridgeMagnitude = array_sum(array_map('abs', $ridge->coefficients()));

    // Plain regression grows two huge canceling weights (~ +/- 170
    // here) to chase the noise; ridge keeps them tiny.
    assertTrue(
        $ridgeMagnitude < $plainMagnitude,
        "ridge weights ({$ridgeMagnitude}) should be smaller than plain ({$plainMagnitude})"
    );
});

test('Ridge: higher alpha shrinks the weights monotonically', function () {
    [$x, $y] = regression_collinear_data();

    $magnitudes = [];
    foreach ([0.1, 1.0, 10.0] as $alpha) {
        $ridge = new RidgeRegression(alpha: $alpha);
        $ridge->train($x, $y);
        $magnitudes[] = array_sum(array_map('abs', $ridge->coefficients()));
    }

    assertTrue(
        $magnitudes[1] < $magnitudes[0],
        'alpha = 1 should shrink harder than alpha = 0.1'
    );
    assertTrue(
        $magnitudes[2] < $magnitudes[1],
        'alpha = 10 should shrink harder than alpha = 1'
    );
});

test('Ridge solves the problem that kills plain regression: duplicated feature', function () {
    // x2 is EXACTLY x1: the plain normal equation is singular and
    // throws, ridge's diagonal penalty keeps it invertible.
    $x = [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]];
    $y = [2.0, 4.0, 6.0, 8.0];

    try {
        (new LinearRegression())->train($x, $y);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'singular'));
    }

    $ridge = new RidgeRegression(alpha: 1.0);
    $ridge->train($x, $y);

    // With twin features the penalty splits the work evenly between
    // them - no reason to prefer one twin over the other.
    [$w1, $w2] = $ridge->coefficients();
    assertClose($w1, $w2, 1e-9, 'twin features should share the weight equally');
    assertTrue($w1 > 0.5 && $w1 < 1.5, "each twin weight should stay near 1, got {$w1}");

    // And the model still fits y = 2x closely despite the penalty.
    $errors = array_map(
        static fn (float $p, float $t): float => abs($p - $t),
        $ridge->predict($x),
        $y
    );
    assertTrue(max($errors) < 0.5, 'ridge should still track y = 2x on the training data');
});

test('Ridge rejects negative alpha and predicts only after training', function () {
    try {
        new RidgeRegression(alpha: -0.5);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'alpha'));
    }

    try {
        (new RidgeRegression())->predict([[1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }
});

test('PolynomialRegression fits y = x^2 almost perfectly', function () {
    $x = [[1.0], [2.0], [3.0], [4.0]];
    $y = [1.0, 4.0, 9.0, 16.0];

    $model = new PolynomialRegression(degree: 2);
    $model->train($x, $y);

    $predictions = $model->predict($x);

    foreach ($y as $i => $target) {
        assertClose($target, $predictions[$i], 1e-6, "training point {$i}");
    }

    // The learned curve generalizes: 5^2 = 25.
    assertClose(25.0, $model->predict([[5.0]])[0], 1e-4);
});

test('A straight line cannot fit y = x^2 as well as the polynomial', function () {
    $x = [[1.0], [2.0], [3.0], [4.0]];
    $y = [1.0, 4.0, 9.0, 16.0];

    $line = new LinearRegression();
    $line->train($x, $y);

    $errors = array_map(
        static fn (float $p, float $t): float => abs($p - $t),
        $line->predict($x),
        $y
    );

    // Best possible line still misses by more than 1 unit somewhere.
    assertTrue(max($errors) > 1.0, 'linear model should visibly miss the parabola');
});

test('PolynomialRegression degree 1 behaves like plain linear regression', function () {
    // y = 2x + 1: no curve needed, degree 1 must find it exactly.
    $x = [[1.0], [2.0], [3.0], [4.0], [5.0]];
    $y = [3.0, 5.0, 7.0, 9.0, 11.0];

    $model = new PolynomialRegression(degree: 1);
    $model->train($x, $y);

    assertClose(2.0, $model->coefficients()[0], 1e-9);
    assertClose(1.0, $model->intercept(), 1e-9);
});

test('PolynomialRegression expands two features into cross terms', function () {
    // z = x1^2 + x1*x2: only a polynomial with the cross term can
    // fit this exactly. Eight rows, because the degree-2 expansion
    // of two features has 6 columns and the matrix needs more rows
    // than columns to be invertible.
    $x = [
        [1.0, 2.0], [2.0, 1.0], [3.0, 3.0], [2.0, 4.0],
        [4.0, 2.0], [5.0, 1.0], [1.0, 5.0], [3.0, 5.0],
    ];
    $z = [];
    foreach ($x as $row) {
        $z[] = $row[0] * $row[0] + $row[0] * $row[1];
    }

    $model = new PolynomialRegression(degree: 2);
    $model->train($x, $z);

    foreach ($x as $i => $row) {
        assertClose($z[$i], $model->predict([$row])[0], 1e-6, "row {$i}");
    }

    // Expansion order for [x1, x2], degree 2: x1, x2, x1^2, x1*x2, x2^2.
    assertEqual(
        [[1, 0], [0, 1], [2, 0], [1, 1], [0, 2]],
        $model->monomials()
    );
});

test('PolynomialRegression rejects degree < 1 and untrained predict', function () {
    try {
        new PolynomialRegression(degree: 0);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'degree'));
    }

    try {
        (new PolynomialRegression())->predict([[1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }
});
