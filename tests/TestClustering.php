<?php

declare(strict_types=1);

use ML\Clustering\DBSCAN;
use ML\Clustering\KMeans;

/*
 * Unsupervised clustering: KMeans and DBSCAN.
 */

/**
 * Fifteen points forming three well-separated 2D blobs.
 * Returns [samples, blobId per sample].
 */
function clustering_three_blobs(): array
{
    $samples = [];
    $blobOf = [];

    for ($i = 0; $i < 5; $i++) {
        $samples[] = [$i * 0.1, $i * 0.1];
        $blobOf[] = 0;
        $samples[] = [10.0 + $i * 0.1, 10.0 - $i * 0.1];
        $blobOf[] = 1;
        $samples[] = [$i * 0.1, 10.0 + $i * 0.1];
        $blobOf[] = 2;
    }

    return [$samples, $blobOf];
}

test('KMeans groups three well-separated blobs into three clusters', function () {
    [$samples, $blobOf] = clustering_three_blobs();

    $model = new KMeans(k: 3, seed: 42);
    $model->train($samples);

    $labels = $model->predict($samples);

    // Cluster ids are arbitrary, so compare "up to permutation":
    // every blob must have ONE consistent label, and the three blobs
    // must use three DIFFERENT labels.
    for ($blob = 0; $blob < 3; $blob++) {
        $blobLabels = [];
        foreach ($labels as $i => $label) {
            if ($blobOf[$i] === $blob) {
                $blobLabels[] = $label;
            }
        }
        assertEqual(1, count(array_unique($blobLabels)), "blob {$blob} should get one consistent label");
    }

    assertEqual(3, count(array_unique($labels)), 'the three blobs need three distinct labels');
});

test('KMeans centroids, cluster sizes and inertia are sane', function () {
    [$samples, $blobOf] = clustering_three_blobs();

    $model = new KMeans(k: 3, seed: 42);
    $model->train($samples);

    $centroids = $model->centroids();
    assertEqual(3, count($centroids));
    assertEqual(2, count($centroids[0]));

    $sizes = $model->clusterSizes();
    assertEqual(3, count($sizes));
    assertEqual(count($samples), array_sum($sizes), 'every row lands in exactly one cluster');
    assertEqual([5, 5, 5], $sizes);

    assertTrue($model->inertia() > 0.0);
});

test('KMeans is deterministic given the same seed', function () {
    [$samples] = clustering_three_blobs();

    $first = new KMeans(k: 3, seed: 42);
    $first->train($samples);

    $second = new KMeans(k: 3, seed: 42);
    $second->train($samples);

    assertEqual($first->centroids(), $second->centroids());
    assertEqual($first->predict($samples), $second->predict($samples));
});

test('KMeans rejects k = 0 and k larger than the number of rows', function () {
    try {
        new KMeans(k: 0);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'k'));
    }

    try {
        (new KMeans(k: 5))->train([[1.0, 1.0], [2.0, 2.0]]);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'k'));
    }
});

test('KMeans refuses to predict before training', function () {
    try {
        (new KMeans(k: 2))->predict([[1.0, 1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }
});

test('DBSCAN finds two line clusters and flags the far outlier as noise', function () {
    // Two parallel dense lines plus one lonely point far away.
    $samples = [];
    for ($i = 0; $i < 7; $i++) {
        $samples[] = [(float) $i, 0.0];
        $samples[] = [(float) $i, 10.0];
    }
    $samples[] = [100.0, 100.0];

    $model = new DBSCAN(epsilon: 1.5, minSamples: 2);
    $model->train($samples);

    assertEqual(2, $model->clusterCount());
    assertTrue($model->corePointCount() >= 14, 'every line point should be core');

    $labels = $model->predict($samples);

    // The lonely point is unreachable from any core point: noise.
    assertEqual(-1, $labels[14]);

    // Each line must carry one consistent label, and the two lines
    // must sit in different clusters.
    $lineA = [];
    $lineB = [];
    foreach ($labels as $i => $label) {
        if ($i < 14) {
            if ($i % 2 === 0) {
                $lineA[] = $label;
            } else {
                $lineB[] = $label;
            }
        }
    }
    assertEqual(1, count(array_unique($lineA)));
    assertEqual(1, count(array_unique($lineB)));
    assertTrue($lineA[0] !== $lineB[0], 'the two lines are separate clusters');
    assertTrue($lineA[0] >= 0 && $lineB[0] >= 0, 'line points are clustered, not noise');
});

test('DBSCAN with a huge minSamples declares everything noise', function () {
    $samples = [];
    for ($i = 0; $i < 7; $i++) {
        $samples[] = [(float) $i, 0.0];
        $samples[] = [(float) $i, 10.0];
    }

    $model = new DBSCAN(epsilon: 1.5, minSamples: 50);
    $model->train($samples);

    assertEqual(0, $model->clusterCount());
    assertEqual(0, $model->corePointCount());

    foreach ($model->predict($samples) as $label) {
        assertEqual(-1, $label);
    }
});

test('DBSCAN rejects invalid constructor arguments', function () {
    try {
        new DBSCAN(epsilon: 0.0);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'epsilon'));
    }

    try {
        new DBSCAN(minSamples: 0);
        throw new RuntimeException('expected InvalidArgumentException');
    } catch (InvalidArgumentException $e) {
        assertTrue(str_contains($e->getMessage(), 'minSamples'));
    }
});

test('DBSCAN refuses to predict before training', function () {
    try {
        (new DBSCAN())->predict([[1.0, 1.0]]);
        throw new RuntimeException('expected RuntimeException');
    } catch (RuntimeException $e) {
        assertTrue(str_contains($e->getMessage(), 'train'));
    }
});
