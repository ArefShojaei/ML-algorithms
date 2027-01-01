<?php

declare(strict_types=1);

use ML\DimensionReduction\PCA;

/*
 * PCA tests: near-linear 2-D data, planar 3-D data, an iris-like
 * 4-feature set, diagonal-covariance (Jacobi sanity), determinism,
 * and the error cases.
 */

test('PCA keeps almost all variance of near-linear 2-D data', function () {
    // Points along the direction [3, 1] plus a tiny deterministic
    // jitter - the data is basically a line, so ONE component is
    // enough and the first explainedVarianceRatio must be ~1.
    $jitters = [0.01, -0.005, 0.0, 0.005, -0.01];
    $samples = [];
    foreach (range(-5, 5) as $i => $t) {
        $jitter = $jitters[$i % 5];
        $samples[] = [3.0 * $t + $jitter, 1.0 * $t - $jitter];
    }

    $pca = new PCA(nComponents: 1);
    $pca->fit($samples);

    $ratios = $pca->explainedVarianceRatio();
    assertEqual(1, count($ratios));
    assertClose(1.0, $ratios[0], 0.001, 'a line needs only one component');

    // The kept direction must be the [3, 1] direction (up to sign and
    // normalization, so compare the ratio of the two loadings).
    $component = $pca->components()[0];
    assertClose(3.0, abs($component[0] / $component[1]), 0.05, 'component should point along [3, 1]');

    // Transformed data has one column per component.
    $transformed = $pca->transform($samples);
    assertEqual(11, count($transformed));
    assertEqual(1, count($transformed[0]));
});

test('PCA transform is deterministic and does not mutate fitted state', function () {
    $samples = [[1.0, 2.0], [3.0, 4.0], [5.0, 0.5], [2.5, 3.5]];

    $pca = new PCA(nComponents: 2);
    $pca->fit($samples);

    $first = $pca->transform($samples);
    $second = $pca->transform($samples);

    assertEqual($first, $second, 'transforming the same rows twice must give identical output');
});

test('PCA reduces planar 3-D data to 2 components keeping nearly all variance', function () {
    // z is a fixed combination of x and y plus tiny jitter, so the
    // cloud lies in a plane: two components capture ~everything.
    $jitters = [0.01, -0.01, 0.0];
    $samples = [];
    foreach (range(-4, 4) as $i => $x) {
        foreach ([-2.0, 2.0, 0.5] as $j => $y) {
            $jitter = $jitters[$j];
            $samples[] = [$x, $y, 0.5 * $x + 0.3 * $y + $jitter];
        }
    }

    $pca = new PCA(nComponents: 2);
    $pca->fit($samples);

    $transformed = $pca->transform($samples);
    assertEqual(27, count($transformed));
    assertEqual(2, count($transformed[0]));

    $ratioSum = array_sum($pca->explainedVarianceRatio());
    assertClose(1.0, $ratioSum, 0.01, 'two components should keep nearly all variance of planar data');
});

test('PCA on iris-like 4-feature data keeps 90-100% in 2 components', function () {
    // Four features, but features 3 and 4 are near-duplicates of
    // combinations of 1 and 2 - like iris, where measurements are
    // heavily correlated, so 2 components summarize the data.
    $samples = [];
    foreach (range(1, 40) as $i) {
        $a = (($i * 7) % 11 - 5) * 0.6;   // deterministic spread
        $b = (($i * 5) % 9 - 4) * 0.5;
        $samples[] = [
            $a,
            $b,
            0.9 * $a + 0.1 * $b + ((($i * 3) % 5 - 2) * 0.02),
            0.2 * $a + 0.8 * $b + ((($i * 2) % 5 - 2) * 0.02),
        ];
    }

    $pca = new PCA(nComponents: 2);
    $pca->fit($samples);

    $ratioSum = array_sum($pca->explainedVarianceRatio());
    assertTrue($ratioSum >= 0.9 && $ratioSum <= 1.0 + 1e-9, "ratios sum should be 0.9..1.0, got {$ratioSum}");
});

test('PCA components align with the axes for diagonal covariance', function () {
    // Symmetric sign combinations of the base points give zero means
    // and zero cross-moments, so the covariance matrix is exactly
    // diagonal. The Jacobi rotations then have nothing to rotate:
    // components must come out aligned with the x and y axes.
    $samples = [];
    foreach ([[4.0, 0.3], [3.0, -0.2], [2.0, 0.25]] as [$x, $y]) {
        foreach ([[1, 1], [1, -1], [-1, 1], [-1, -1]] as [$sx, $sy]) {
            $samples[] = [$sx * $x, $sy * $y];
        }
    }

    $pca = new PCA(nComponents: 2);
    $pca->fit($samples);

    $components = $pca->components();

    // x spreads far more than y, so component 1 is the x axis.
    assertClose(1.0, abs($components[0][0]), 0.01, 'first component should be the x axis');
    assertClose(0.0, abs($components[0][1]), 0.01, 'first component should have no y share');
    assertClose(1.0, abs($components[1][1]), 0.01, 'second component should be the y axis');
    assertClose(0.0, abs($components[1][0]), 0.01, 'second component should have no x share');

    // Eigenvalues match the column sample variances (PCA divides by
    // n - 1, the "sample" convention).
    $variances = [];
    for ($j = 0; $j < 2; $j++) {
        $column = array_map(static fn (array $row): float => $row[$j], $samples);
        $variances[] = ML\Support\Math::variance($column, sample: true);
    }
    $eigenvalues = $pca->eigenvalues();
    assertClose(max($variances), $eigenvalues[0], 1e-9);
    assertClose(min($variances), $eigenvalues[1], 1e-9);
});

test('PCA recovers exact eigenvalues of a known covariance', function () {
    // Sign-symmetric points with population variances var(x) = 2 and
    // var(y) = 5 and zero cross-moments, so the covariance is
    // exactly diag(2 * 24/23, 5 * 24/23) under PCA's sample (n - 1)
    // convention. The eigenvalues and ratios must match to ~1e-9.
    $samples = [];
    foreach ([sqrt(2.0), -sqrt(2.0), 2.0, -2.0, 3.0, -3.0] as $y) {
        $samples[] = [sqrt(2.0), $y];
        $samples[] = [-sqrt(2.0), $y];
        $samples[] = [sqrt(2.0), -$y];
        $samples[] = [-sqrt(2.0), -$y];
    }

    $pca = new PCA(nComponents: 2);
    $pca->fit($samples);

    $eigenvalues = $pca->eigenvalues();
    $expectedBig = 5.0 * 24.0 / 23.0;
    $expectedSmall = 2.0 * 24.0 / 23.0;
    assertClose($expectedBig, $eigenvalues[0], 1e-9);
    assertClose($expectedSmall, $eigenvalues[1], 1e-9);

    $ratios = $pca->explainedVarianceRatio();
    assertClose($expectedBig / ($expectedBig + $expectedSmall), $ratios[0], 1e-9);
    assertClose($expectedSmall / ($expectedBig + $expectedSmall), $ratios[1], 1e-9);
});

test('PCA rejects invalid nComponents', function () {
    try {
        new PCA(nComponents: 0);
        throw new RuntimeException('expected InvalidArgumentException for nComponents = 0');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'nComponents'));
    }

    // More components than features is also refused (2 features only).
    try {
        (new PCA(nComponents: 3))->fit([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);
        throw new RuntimeException('expected InvalidArgumentException for nComponents > features');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'nComponents'));
    }
});

test('PCA transform refuses bad input and unfitted use', function () {
    $pca = new PCA(nComponents: 1);

    try {
        $pca->transform([[1.0, 2.0]]);
        throw new RuntimeException('expected RuntimeException before fit()');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'fit'));
    }

    $pca->fit([[1.0, 2.0], [3.0, 4.0], [5.0, 0.5]]);

    // Wrong feature count must be rejected.
    try {
        $pca->transform([[1.0, 2.0, 3.0]]);
        throw new RuntimeException('expected InvalidArgumentException for wrong feature count');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'features'));
    }

    // Non-numeric values must be rejected.
    try {
        $pca->transform([[1.0, 'oops']]);
        throw new RuntimeException('expected InvalidArgumentException for non-numeric sample');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'numbers'));
    }
});
