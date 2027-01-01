<?php

declare(strict_types=1);

namespace ML\Clustering;

use ML\Contracts\Clusterer;
use ML\Support\Math;
use RuntimeException;

/**
 * KMeans - split data into k groups by repeatedly telling every
 * group center: "move to the middle of your crowd".
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * k-means is the classic "find the natural groups" algorithm. Imagine
 * plotting customers on a map by income and spending: k-means drops k
 * pins at random, assigns every customer to the nearest pin, then
 * slides each pin to the center of the crowd that gathered around it.
 * Customers change pins, pins move again... until nobody switches and
 * the pins settle. Each settled pin is a CENTROID - the center of one
 * cluster. Real uses:
 *
 *   - Customer segmentation: "cluster 0 = young big spenders,
 *     cluster 1 = careful savers, ..." and then market to each group.
 *   - Image color reduction: treat every pixel's RGB as a 3-number
 *     row, cluster into k colors, and repaint the image with only
 *     those k palette entries.
 *   - Grouping documents, songs, stores, sensor readings...
 *
 * ---------------------------------------------------------------------------
 * HOW IT WORKS (Lloyd's algorithm)
 * ---------------------------------------------------------------------------
 *   1. START: pick k DIFFERENT rows at random as the first centroids.
 *   2. ASSIGN: give every row to its nearest centroid (straight-line
 *      euclidean distance).
 *   3. MOVE: slide each centroid to the average position of the rows
 *      assigned to it (the center of mass).
 *   4. Repeat 2-3 until no row changes hands, or maxIterations.
 *
 * A bad start can park a centroid between two real clusters - and
 * k-means never undoes an unlucky start. That is why the WHOLE
 * procedure runs nInit times with different random starts, and the
 * run with the lowest INERTIA is kept. Inertia is the sum of squared
 * distances from every row to its centroid - plain words: "how tight
 * are the clusters?" Lower is better.
 *
 * CHOOSING k: the algorithm cannot tell you how many groups exist;
 * you must supply k. The classic trick is the ELBOW METHOD: train
 * with k = 1, 2, 3, ..., plot inertia against k, and pick the k where
 * the curve stops dropping sharply (the "elbow") - beyond that point
 * each extra cluster buys you almost nothing.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - A quick, scalable first look at any numeric data
 *   - Customer segmentation, palette reduction, grouping anything
 *     where "nearby = similar" makes sense
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - You have no idea how many clusters exist (try DBSCAN, or run
 *     the elbow method first)
 *   - Clusters are stretched, nested, crescent-shaped... (k-means
 *     assumes roundish, similar-size blobs; see DBSCAN)
 *   - Data contains strong outliers - they drag centroids around
 *   - Non-numeric data
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Fast - scales to big data      | - You must choose k yourself
 * + Simple to understand & explain | - Assumes roundish, similar-size
 * + nInit restarts dodge bad starts  clusters; hates odd shapes
 * + Seeded: reproducible results   | - Sensitive to outliers and to
 *                                     feature SCALE: STANDARDIZE
 *                                     FIRST (a feature measured in
 *                                     thousands would dominate the
 *                                     distances and own the result)
 *                                   | - Numeric features only
 */
final class KMeans implements Clusterer
{
    /**
     * The final positions of the k centroids, one row each.
     *
     * @var array<int, array<int, float>>
     */
    private array $centroids = [];

    /**
     * The cluster id of every training row.
     *
     * @var array<int, int>
     */
    private array $labels = [];

    /**
     * Inertia of the kept run (see class docblock).
     */
    private float $inertiaValue = 0.0;

    /**
     * Feature count of the training data.
     */
    private int $featureCount = 0;

    private bool $trained = false;

    /**
     * @param int $k             How many clusters to find. Must be at
     *                           least 1 and at most the number of
     *                           training rows.
     * @param int $maxIterations Safety cap on assign/move rounds per
     *                           run (converged runs stop earlier).
     * @param int $nInit         How many independent runs with
     *                           different random starts; the run with
     *                           the tightest clusters (lowest inertia)
     *                           wins. More = safer, slower.
     * @param int $seed          Seed for the random starts; same seed
     *                           = same clusters, every time.
     */
    public function __construct(
        private readonly int $k,
        private readonly int $maxIterations = 100,
        private readonly int $nInit = 5,
        private readonly int $seed = 42
    ) {
        if ($this->k < 1) {
            throw new \InvalidArgumentException('k must be at least 1.');
        }
        if ($this->maxIterations < 1) {
            throw new \InvalidArgumentException('maxIterations must be at least 1.');
        }
        if ($this->nInit < 1) {
            throw new \InvalidArgumentException('nInit must be at least 1.');
        }
    }

    public function train(array $samples): static
    {
        $rows = $this->validateAndNormalize($samples);

        $n = count($rows);
        if ($this->k > $n) {
            throw new \InvalidArgumentException(
                "k ({$this->k}) cannot exceed the number of samples ({$n})."
            );
        }

        // Seed the generator once so every random start replays
        // identically for a given seed.
        mt_srand($this->seed);

        $best = null;
        for ($run = 0; $run < $this->nInit; $run++) {
            $candidate = $this->lloyd($rows, $n);

            if ($best === null || $candidate['inertia'] < $best['inertia']) {
                $best = $candidate;
            }
        }

        $this->centroids = $best['centroids'];
        $this->labels = $best['labels'];
        $this->inertiaValue = $best['inertia'];
        $this->trained = true;

        return $this;
    }

    public function predict(array $samples): array
    {
        $this->assertTrained();

        $predictions = [];
        foreach ($samples as $row) {
            $predictions[] = $this->nearestCentroid($row, $this->centroids);
        }

        return $predictions;
    }

    public function isTrained(): bool
    {
        return $this->trained;
    }

    /**
     * The final positions of the k cluster centers, one row each.
     *
     * @return array<int, array<int, float>>
     */
    public function centroids(): array
    {
        $this->assertTrained();

        return $this->centroids;
    }

    /**
     * How many training rows ended up in each cluster (index = cluster
     * id). The sizes always sum to the number of training rows.
     *
     * @return array<int, int>
     */
    public function clusterSizes(): array
    {
        $this->assertTrained();

        $sizes = array_fill(0, $this->k, 0);
        foreach ($this->labels as $label) {
            $sizes[$label]++;
        }

        return $sizes;
    }

    /**
     * The inertia of the kept run: the sum of SQUARED distances from
     * every training row to its centroid. Lower = tighter clusters.
     * Compare inertias across different k to use the elbow method.
     */
    public function inertia(): float
    {
        $this->assertTrained();

        return $this->inertiaValue;
    }

    /**
     * One full Lloyd's run with a random start: assign, move, repeat
     * until the assignments settle.
     *
     * @return array{centroids: array<int, array<int, float>>, labels: array<int, int>, inertia: float}
     */
    private function lloyd(array $rows, int $n): array
    {
        $centroids = $this->randomCentroids($rows, $n);
        $labels = array_fill(0, $n, -1);

        for ($iteration = 0; $iteration < $this->maxIterations; $iteration++) {
            // ASSIGN every row to its nearest centroid.
            $newLabels = [];
            foreach ($rows as $row) {
                $newLabels[] = $this->nearestCentroid($row, $centroids);
            }

            // MOVE every centroid to the middle of its members.
            $centroids = $this->moveCentroids($rows, $newLabels, $centroids);

            // Nobody switched centroid -> this run has settled.
            if ($newLabels === $labels) {
                break;
            }
            $labels = $newLabels;
        }

        // How tight did this run end up? (Sum of squared distances.)
        $inertia = 0.0;
        foreach ($rows as $i => $row) {
            $inertia += Math::euclideanDistance($row, $centroids[$labels[$i]]) ** 2;
        }

        return ['centroids' => $centroids, 'labels' => $labels, 'inertia' => $inertia];
    }

    /**
     * Pick k DIFFERENT rows at random as the starting centroids.
     *
     * @param array<int, array<int, float>> $rows
     *
     * @return array<int, array<int, float>>
     */
    private function randomCentroids(array $rows, int $n): array
    {
        $indices = range(0, $n - 1);

        // Fisher-Yates shuffle driven by the seeded generator.
        for ($i = $n - 1; $i > 0; $i--) {
            $j = mt_rand(0, $i);
            [$indices[$i], $indices[$j]] = [$indices[$j], $indices[$i]];
        }

        $centroids = [];
        foreach (array_slice($indices, 0, $this->k) as $index) {
            $centroids[] = $rows[$index];
        }

        return $centroids;
    }

    /**
     * Index of the centroid closest to the row. Ties go to the
     * smallest index so results are deterministic.
     */
    private function nearestCentroid(array $row, array $centroids): int
    {
        $bestIndex = 0;
        $bestDistance = PHP_FLOAT_MAX;

        foreach ($centroids as $index => $centroid) {
            $distance = Math::euclideanDistance($row, $centroid);
            if ($distance < $bestDistance) {
                $bestDistance = $distance;
                $bestIndex = (int) $index;
            }
        }

        return $bestIndex;
    }

    /**
     * Slide every centroid to the average position of its members. A
     * cluster that lost all its members keeps its old position (the
     * classic "empty cluster" edge case).
     *
     * @param array<int, array<int, float>> $rows
     * @param array<int, int>               $labels
     * @param array<int, array<int, float>> $centroids
     *
     * @return array<int, array<int, float>>
     */
    private function moveCentroids(array $rows, array $labels, array $centroids): array
    {
        $moved = [];

        for ($cluster = 0; $cluster < $this->k; $cluster++) {
            $members = array_keys($labels, $cluster, true);

            if ($members === []) {
                $moved[$cluster] = $centroids[$cluster];
                continue;
            }

            $means = [];
            for ($feature = 0; $feature < $this->featureCount; $feature++) {
                $column = [];
                foreach ($members as $i) {
                    $column[] = $rows[$i][$feature];
                }
                $means[] = Math::mean($column);
            }

            $moved[$cluster] = $means;
        }

        return $moved;
    }

    /**
     * Check the input and convert it to a clean list of float rows.
     *
     * @return array<int, array<int, float>>
     */
    private function validateAndNormalize(array $samples): array
    {
        if ($samples === []) {
            throw new \InvalidArgumentException('train() needs at least one sample.');
        }

        $featureCount = null;
        $rows = [];

        foreach (array_values($samples) as $i => $row) {
            if (!is_array($row) || $row === []) {
                throw new \InvalidArgumentException(
                    "Sample at index {$i} must be a non-empty array of numbers."
                );
            }

            if ($featureCount === null) {
                $featureCount = count($row);
            } elseif (count($row) !== $featureCount) {
                throw new \InvalidArgumentException(
                    'All samples must have the same number of features.'
                );
            }

            $rows[] = array_map(floatval(...), array_values($row));
        }

        $this->featureCount = $featureCount;

        return $rows;
    }

    private function assertTrained(): void
    {
        if (!$this->trained) {
            throw new RuntimeException('The model must be trained before predicting. Call train() first.');
        }
    }
}
