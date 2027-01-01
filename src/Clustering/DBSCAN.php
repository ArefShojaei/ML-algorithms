<?php

declare(strict_types=1);

namespace ML\Clustering;

use ML\Contracts\Clusterer;
use ML\Support\Math;
use RuntimeException;

/**
 * DBSCAN - clustering by CROWD DENSITY: a cluster is wherever life
 * is crowded, and loners are noise.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * k-means needs you to pick the number of clusters in advance and
 * prefers round, similar-size blobs. DBSCAN (Density-Based Spatial
 * Clustering of Applications with Noise) needs neither: it finds
 * clusters of ANY shape - crescents, spirals, long snake lines - and
 * automatically flags points too lonely to belong anywhere as NOISE
 * (label -1). That built-in outlier detector makes it a natural fit
 * for FRAUD DETECTION: legitimate purchases form dense neighborhoods;
 * a fraudulent transaction often sits far from every crowd.
 *
 * A VILLAGE METAPHOR for the two knobs:
 *   - epsilon is how far a villager is willing to walk to visit a
 *     neighbor: the neighborhood radius.
 *   - a spot with at least minSamples villagers (including oneself)
 *     within walking distance is a "core" point - the village square.
 * Villages (clusters) form wherever squares are within walking
 * distance of one another: core points chain together, no matter what
 * shape the village has. Houses on the edge that reach a square but
 * host none themselves are "border" points - they belong to the
 * village but do not extend it. A lone farmhouse with no square in
 * walking distance is NOISE.
 *
 * ---------------------------------------------------------------------------
 * HOW IT WORKS
 * ---------------------------------------------------------------------------
 *   1. NEIGHBORS: for every point, list all points within epsilon of
 *      it (a point's own neighborhood always includes itself).
 *   2. CORE: a point with at least minSamples neighbors is CORE.
 *   3. GROW: walk the points in order; take the first unvisited core
 *      point, give it a fresh cluster id, and spread that id to
 *      everything reachable by chaining core points together (flood
 *      fill). Border points join the cluster but do not spread it
 *      further.
 *   4. NOISE: whatever no cluster ever reached gets label -1.
 *
 * There is no randomness at all - the same data always produces the
 * same clusters (no seed needed, unlike KMeans).
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - You do not know how many clusters exist
 *   - Clusters have weird shapes: moons, rings, geographic trails
 *   - Outlier detection: fraud, sensor faults, data cleaning
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - Clusters have very different densities: one epsilon cannot
 *     serve both a dense village and a sparse homestead (libraries
 *     offer OPTICS/HDBSCAN for that)
 *   - You need centroids or a fixed number of clusters
 *   - Unstandardized features (like all distance-based methods)
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + No k to guess - finds the      | - Choosing epsilon is an art;
 *   number itself                    a common trick is to plot each
 * + Clusters of ANY shape             point's distance to its
 * + Built-in outlier detection       k-th nearest neighbor and
 *   (noise = -1, great for fraud)    look for the bend - or simply
 * + Deterministic: no seed            try a few values
 *   needed (same data = same       | - Struggles when clusters have
 *   clusters every time)             very different densities
 * + Just two intuitive knobs        | - Distance-based: STANDARDIZE
 *                                     FIRST or one feature owns the
 *                                     result
 *                                   | - Numeric features only
 */
final class DBSCAN implements Clusterer
{
    /**
     * The core points, remembered with their cluster ids so predict()
     * can assign new samples later.
     *
     * @var array<int, array{point: array<int, float>, cluster: int}>
     */
    private array $corePoints = [];

    /**
     * How many clusters (villages) were discovered.
     */
    private int $clusterCountValue = 0;

    private bool $trained = false;

    /**
     * @param float $epsilon    The neighborhood radius: how far "within
     *                          walking distance" is. Small values find
     *                          only very dense clusters; large values
     *                          glue everything together.
     * @param int   $minSamples How many neighbors (the point included)
     *                          a point needs to count as CORE. Raise it
     *                          to demand denser villages and flag more
     *                          points as noise.
     */
    public function __construct(
        private readonly float $epsilon = 0.5,
        private readonly int $minSamples = 5
    ) {
        if ($this->epsilon <= 0) {
            throw new \InvalidArgumentException('epsilon must be greater than 0.');
        }
        if ($this->minSamples < 1) {
            throw new \InvalidArgumentException('minSamples must be at least 1.');
        }
    }

    public function train(array $samples): static
    {
        $rows = $this->validateAndNormalize($samples);
        $n = count($rows);

        // Step 1: who lives within epsilon of whom? A point's own
        // neighborhood always includes itself (distance 0).
        $neighbors = [];
        for ($i = 0; $i < $n; $i++) {
            $neighbors[$i] = [];
            for ($j = 0; $j < $n; $j++) {
                if (Math::euclideanDistance($rows[$i], $rows[$j]) <= $this->epsilon) {
                    $neighbors[$i][] = $j;
                }
            }
        }

        // Step 2: which points are CORE (have enough neighbors)?
        $isCore = [];
        for ($i = 0; $i < $n; $i++) {
            $isCore[$i] = count($neighbors[$i]) >= $this->minSamples;
        }

        // Step 3: grow clusters by chaining core points together.
        $labels = array_fill(0, $n, -1);
        $nextClusterId = 0;

        for ($i = 0; $i < $n; $i++) {
            // Skip non-cores, and cores a previous cluster already
            // swallowed.
            if (!$isCore[$i] || $labels[$i] !== -1) {
                continue;
            }

            // Flood fill: everything reachable through core points
            // belongs to one cluster.
            $queue = [$i];
            $labels[$i] = $nextClusterId;

            while ($queue !== []) {
                $current = array_shift($queue);

                foreach ($neighbors[$current] as $neighbor) {
                    if ($labels[$neighbor] === -1) {
                        $labels[$neighbor] = $nextClusterId;

                        // Only cores keep the chain going; border
                        // points join but do not spread.
                        if ($isCore[$neighbor]) {
                            $queue[] = $neighbor;
                        }
                    }
                }
            }

            $nextClusterId++;
        }

        // Step 4: remember the core points (with their cluster ids)
        // so predict() can place new samples later. Whatever never
        // got a label stays -1: noise.
        $this->corePoints = [];
        for ($i = 0; $i < $n; $i++) {
            if ($isCore[$i]) {
                $this->corePoints[] = ['point' => $rows[$i], 'cluster' => $labels[$i]];
            }
        }

        $this->clusterCountValue = $nextClusterId;
        $this->trained = true;

        return $this;
    }

    public function predict(array $samples): array
    {
        $this->assertTrained();

        return array_map(
            fn (array $row): int => $this->predictRow($row),
            $samples
        );
    }

    public function isTrained(): bool
    {
        return $this->trained;
    }

    /**
     * How many clusters (villages) were discovered. Noise does not
     * count as a cluster.
     */
    public function clusterCount(): int
    {
        $this->assertTrained();

        return $this->clusterCountValue;
    }

    /**
     * How many core points (village squares) the data contained.
     */
    public function corePointCount(): int
    {
        $this->assertTrained();

        return count($this->corePoints);
    }

    /**
     * Place a new sample: it joins the cluster of its NEAREST core
     * point - but only if that core point actually lives within
     * epsilon. Otherwise the sample is too lonely to classify and
     * is declared noise (-1).
     */
    private function predictRow(array $row): int
    {
        $row = array_map(floatval(...), array_values($row));

        $bestCluster = -1;
        $bestDistance = PHP_FLOAT_MAX;

        foreach ($this->corePoints as ['point' => $point, 'cluster' => $cluster]) {
            $distance = Math::euclideanDistance($row, $point);

            if ($distance <= $this->epsilon && $distance < $bestDistance) {
                $bestDistance = $distance;
                $bestCluster = $cluster;
            }
        }

        return $bestCluster;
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

        return $rows;
    }

    private function assertTrained(): void
    {
        if (!$this->trained) {
            throw new RuntimeException('The model must be trained before predicting. Call train() first.');
        }
    }
}
