<?php

declare(strict_types=1);

use ML\Preprocessing\Imputer;
use ML\Preprocessing\LabelEncoder;
use ML\Preprocessing\MinMaxScaler;
use ML\Preprocessing\Normalizer;
use ML\Preprocessing\OneHotEncoder;
use ML\Preprocessing\StandardScaler;
use ML\Support\Math;

/*
 * Tests for the six preprocessing transformers.
 */

test('StandardScaler centers [1, 2, 3] to mean 0 and std 1', function () {
    $scaler = new StandardScaler();
    $scaled = $scaler->fit([[1.0], [2.0], [3.0]])->transform([[1.0], [2.0], [3.0]]);

    // Known values: mean is 2, std is sqrt(2/3) ~ 0.8165.
    assertClose(-1.2247448714, $scaled[0][0], 1e-9);
    assertClose(0.0, $scaled[1][0], 1e-9);
    assertClose(1.2247448714, $scaled[2][0], 1e-9);

    // The transformed column itself has mean 0 and std 1.
    $column = array_map(static fn (array $row): float => $row[0], $scaled);
    assertClose(0.0, Math::mean($column), 1e-9);
    assertClose(1.0, Math::stddev($column), 1e-9);
});

test('StandardScaler exposes the fitted means and stddevs', function () {
    $scaler = new StandardScaler();
    $scaler->fit([[1.0], [2.0], [3.0]]);

    assertEqual([2.0], $scaler->means());
    assertClose(sqrt(2.0 / 3.0), $scaler->stddevs()[0], 1e-9);
});

test('StandardScaler maps constant columns to 0 and handles multiple features', function () {
    $scaler = new StandardScaler();
    $scaled = $scaler->fit([[1.0, 10.0], [3.0, 10.0]])->transform([[1.0, 10.0], [3.0, 10.0]]);

    // Column 0: mean 2, std 1. Column 1: constant, so it becomes 0.
    assertClose(-1.0, $scaled[0][0], 1e-9);
    assertClose(1.0, $scaled[1][0], 1e-9);
    assertEqual(0.0, $scaled[0][1]);
    assertEqual(0.0, $scaled[1][1]);
});

test('StandardScaler refuses to transform before fit', function () {
    try {
        (new StandardScaler())->transform([[1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'fit'));
    }
});

test('StandardScaler::means() refuses to run before fit', function () {
    try {
        (new StandardScaler())->means();
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'fit'));
    }
});

test('MinMaxScaler squeezes a column into [0, 1]', function () {
    $scaler = new MinMaxScaler();
    $scaled = $scaler->fit([[10.0], [20.0], [40.0]])->transform([[10.0], [20.0], [40.0]]);

    assertClose(0.0, $scaled[0][0], 1e-9);
    assertClose(1.0 / 3.0, $scaled[1][0], 1e-9);
    assertClose(1.0, $scaled[2][0], 1e-9);
});

test('MinMaxScaler supports a custom range', function () {
    $scaler = new MinMaxScaler(-1.0, 1.0);
    $scaled = $scaler->fit([[10.0], [20.0], [40.0]])->transform([[10.0], [20.0], [40.0]]);

    assertClose(-1.0, $scaled[0][0], 1e-9);
    assertClose(-1.0 / 3.0, $scaled[1][0], 1e-9);
    assertClose(1.0, $scaled[2][0], 1e-9);
});

test('MinMaxScaler maps constant columns to the range minimum', function () {
    $scaler = new MinMaxScaler();
    $scaled = $scaler->fit([[5.0], [5.0]])->transform([[5.0], [5.0]]);

    assertEqual([[0.0], [0.0]], $scaled);
});

test('MinMaxScaler rejects an empty range in the constructor', function () {
    try {
        new MinMaxScaler(1.0, 1.0);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'min'));
    }
});

test('MinMaxScaler refuses to transform before fit', function () {
    try {
        (new MinMaxScaler())->transform([[1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'fit'));
    }
});

test('Normalizer scales each row to unit length', function () {
    $normalizer = new Normalizer();
    $normalized = $normalizer->fit([[3.0, 4.0]])->transform([[3.0, 4.0], [0.0, 0.0]]);

    // [3, 4] has length 5, so it becomes [0.6, 0.8].
    assertClose(0.6, $normalized[0][0], 1e-9);
    assertClose(0.8, $normalized[0][1], 1e-9);
    // A zero row has no direction to keep: it stays zero.
    assertEqual([0.0, 0.0], $normalized[1]);
});

test('Normalizer normalizes rows independently', function () {
    $normalizer = new Normalizer();
    $normalized = $normalizer->fit([])->transform([[1.0, 0.0], [0.0, 2.0]]);

    assertEqual([[1.0, 0.0], [0.0, 1.0]], $normalized);
});

test('Normalizer refuses to transform before fit', function () {
    try {
        (new Normalizer())->transform([[1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'fit'));
    }
});

test('Imputer fills null holes with the column mean', function () {
    $imputer = new Imputer();
    $imputer->fit([[1.0], [null], [3.0]]);

    $filled = $imputer->transform([[null], [7]]);
    assertEqual([[2.0], [7.0]], $filled);
});

test('Imputer treats NAN as missing too', function () {
    $imputer = new Imputer();
    $imputer->fit([[1.0], [NAN], [3.0]]);

    $filled = $imputer->transform([[NAN]]);
    assertEqual([[2.0]], $filled);
});

test('Imputer median strategy uses the middle value of present data', function () {
    // Present values are [1, 10] -> median 5.5.
    $imputer = new Imputer('median');
    $imputer->fit([[1.0], [NAN], [10.0], [null]]);

    $filled = $imputer->transform([[null]]);
    assertEqual([[5.5]], $filled);

    // Present values are [1, 3, 10] -> median 3.
    $odd = new Imputer(strategy: 'median');
    $odd->fit([[1.0], [3.0], [10.0], [null]]);

    assertEqual([[3.0]], $odd->transform([[null]]));
});

test('Imputer falls back to 0 for an entirely missing column', function () {
    $imputer = new Imputer();
    $imputer->fit([[null], [null]]);

    assertEqual([[0.0], [0.0]], $imputer->transform([[null], [null]]));
});

test('Imputer rejects an unknown strategy', function () {
    try {
        new Imputer('mode');
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'mode'));
    }
});

test('Imputer refuses to transform before fit', function () {
    try {
        (new Imputer())->transform([[1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'fit'));
    }
});

test('LabelEncoder assigns integers in first-seen order', function () {
    $encoder = new LabelEncoder();
    $encoder->fit(['cat', 'dog', 'cat', 'bird']);

    assertEqual(['cat', 'dog', 'bird'], $encoder->classes());
    assertEqual([1, 0, 2], $encoder->transform(['dog', 'cat', 'bird']));
    assertEqual(['bird', 'cat'], $encoder->inverseTransform([2, 0]));
});

test('LabelEncoder round-trips labels back to themselves', function () {
    $labels = ['bird', 'cat', 'dog', 'cat'];

    $encoder = new LabelEncoder();
    $encoder->fit($labels);

    assertEqual($labels, $encoder->inverseTransform($encoder->transform($labels)));
});

test('LabelEncoder throws on an unknown label', function () {
    $encoder = new LabelEncoder();
    $encoder->fit(['cat', 'dog']);

    try {
        $encoder->transform(['fish']);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'fish'));
    }
});

test('LabelEncoder refuses to transform before fit', function () {
    try {
        (new LabelEncoder())->transform(['cat']);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'fit'));
    }
});

test('OneHotEncoder builds one binary column per category', function () {
    $encoder = new OneHotEncoder();
    $encoder->fit(['red', 'green', 'blue']);

    assertEqual(['red', 'green', 'blue'], $encoder->categories());
    assertEqual(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        $encoder->transform(['green', 'red'])
    );
});

test('OneHotEncoder round-trips rows back to categories', function () {
    $values = ['blue', 'red', 'green', 'red'];

    $encoder = new OneHotEncoder();
    $encoder->fit($values);

    assertEqual($values, $encoder->inverseTransform($encoder->transform($values)));
});

test('OneHotEncoder throws on an unknown category', function () {
    $encoder = new OneHotEncoder();
    $encoder->fit(['red', 'green']);

    try {
        $encoder->transform(['fish']);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'fish'));
    }
});

test('OneHotEncoder refuses to transform before fit', function () {
    try {
        (new OneHotEncoder())->transform(['red']);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'fit'));
    }
});
