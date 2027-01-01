<?php

declare(strict_types=1);

namespace ML\Ensemble;

use ML\Contracts\Regressor;
use ML\Regression\DecisionTreeRegressor;
use RuntimeException;

/**
 * Random Forest Regressor - a committee of regression trees whose
 * AVERAGED answer is the prediction.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * A single regression tree predicts a staircase: flat steps carved
 * around its particular training data, with jagged edges exactly
 * where that tree's splits happened to fall. Plant many trees, each
 * on different data and with different feature menus, and AVERAGE
 * their step functions: the jagged steps land in different places in
 * every tree, so their edges smear into a smooth, gentle slope. That
 * is the WISDOM OF THE CROWD for numbers - the average of many
 * slightly-wrong-but-different guesses is closer to the truth than
 * almost any single guess. Where the classifier's trees VOTE, the
 * regressor's trees take the average.
 *
 * ---------------------------------------------------------------------------
 * HOW IT WORKS (bagging, exactly like the classification forest)
 * ---------------------------------------------------------------------------
 *   1. PLANT nEstimators regression trees (DecisionTreeRegressor).
 *      Each tree trains on its own BOOTSTRAP sample: n rows drawn
 *      WITH replacement, like refilling a lottery bowl after every
 *      draw - some rows repeat, roughly a third are left out.
 *      -> Randomness source #1: every tree sees a different menu of
 *         ROWS, so each staircase hugs a slightly different view of
 *         the data.
 *
 *   2. LIMIT THE MENU: each tree may only split on a random subset of
 *      maxFeatures = ceil(sqrt(total features)) columns - the classic
 *      default carried over from classification forests.
 *      -> Randomness source #2: every tree sees a different menu of
 *         FEATURES.
 *
 *   3. AVERAGE: to predict, every tree gives its number and the
 *      forest returns their mean.
 *
 * WHY TWO RANDOMNESS SOURCES? Averaging only cancels the errors the
 * trees do NOT share. Row sampling alone leaves near-clones when a
 * few strong features dominate - every tree would build the same
 * staircase. The feature lottery forces the trees apart
 * ("decorrelates" them), which is what makes the average so much
 * smoother than any single tree.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Non-linear regression on tabular data (prices, demand, wait
 *     times) as the strong default model
 *   - When a single tree's step-like output is too coarse: the forest
 *     averages the steps into a smooth curve
 *   - Ranking which features drive the target (featureImportance())
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - When you must extrapolate beyond the training target range -
 *     the average of staircases is still made of training targets
 *   - When you need a single readable formula or rule set
 *   - Sparse high-dimensional data (raw text, images)
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Smoother than any single tree  | - No single readable rule set
 * + Far more accurate than one tree| - Slower and heavier: every
 * + Robust to noise & overfitting    prediction runs through ALL
 * + No feature scaling needed      |   the trees
 * + featureImportance() ranks      | - Still cannot extrapolate
 *   features                       |   beyond the training targets
 * + Hard to misconfigure           | - Importance shifts slightly
 *                                     between runs; fix the seed for
 *                                       reproducible reports
 */
final class RandomForestRegressor implements Regressor
{
    /**
     * The planted trees, each remembering which feature columns it
     * was allowed to look at.
     *
     * @var array<int, array{tree: DecisionTreeRegressor, features: array<int, int>}>
     */
    private array $trees = [];

    /**
     * Feature count of the training data (for featureImportance()).
     */
    private int $featureCount = 0;

    private bool $trained = false;

    /**
     * @param int $nEstimators      How many trees to plant. More =
     *                              smoother, stabler, slower.
     * @param int $maxDepth         Per-tree depth limit. Deeper trees
     *                              make sharper staircases; the
     *                              averaging forgives a lot.
     * @param int $minSamplesSplit  Per-tree minimum group size for a
     *                              split, see DecisionTreeRegressor.
     * @param int $seed             Seed for the row/feature lotteries.
     *                              Same seed = identical forest, every
     *                              time.
     */
    public function __construct(
        private readonly int $nEstimators = 10,
        private readonly int $maxDepth = 10,
        private readonly int $minSamplesSplit = 2,
        private readonly int $seed = 42
    ) {
        if ($this->nEstimators < 1) {
            throw new \InvalidArgumentException('nEstimators must be at least 1.');
        }
        if ($this->maxDepth < 1) {
            throw new \InvalidArgumentException('maxDepth must be at least 1.');
        }
        if ($this->minSamplesSplit < 2) {
            throw new \InvalidArgumentException('minSamplesSplit must be at least 2.');
        }
    }

    public function train(array $samples, array $targets): static
    {
        if ($samples === [] || count($samples) !== count($targets)) {
            throw new \InvalidArgumentException(
                'train() needs the same, non-zero number of samples and targets.'
            );
        }

        // Seed the generator once: the row and feature lotteries then
        // replay identically on every train() call with this seed.
        mt_srand($this->seed);

        $this->featureCount = $this->validateRows($samples);

        $n = count($samples);
        $this->trees = [];

        for ($treeIndex = 0; $treeIndex < $this->nEstimators; $treeIndex++) {
            // Randomness #1: which ROWS this tree sees (bootstrap).
            $rowIndices = [];
            for ($i = 0; $i < $n; $i++) {
                $rowIndices[] = mt_rand(0, $n - 1);
            }

            // Randomness #2: which FEATURES this tree may ask about.
            $features = $this->randomFeatureSubset();

            $treeSamples = [];
            $treeTargets = [];
            foreach ($rowIndices as $i) {
                $treeSamples[] = $this->projectRow($samples[$i], $features);
                $treeTargets[] = $targets[$i];
            }

            $tree = new DecisionTreeRegressor($this->maxDepth, $this->minSamplesSplit);
            $tree->train($treeSamples, $treeTargets);

            $this->trees[] = ['tree' => $tree, 'features' => $features];
        }

        $this->trained = true;

        return $this;
    }

    public function predict(array $samples): array
    {
        $this->assertTrained();

        return array_map(
            fn (array $row): float => $this->averageRow($row),
            $samples
        );
    }

    public function isTrained(): bool
    {
        return $this->trained;
    }

    /**
     * How important each feature is, on a 0..1 scale (the values sum
     * to 1). Simple and honest: it counts how often the forest's
     * trees chose each feature for a split, then normalizes the
     * counts. Features the trees keep splitting on are important;
     * features they never use are not. (Fancier libraries weight each
     * split by how much variance it removed - same idea, extra
     * bookkeeping.)
     *
     * @return array<int, float> One importance per feature column.
     */
    public function featureImportance(): array
    {
        $this->assertTrained();

        $counts = array_fill(0, $this->featureCount, 0.0);

        foreach ($this->trees as ['tree' => $tree, 'features' => $features]) {
            foreach ($tree->featureSplitCounts() as $localIndex => $splits) {
                // Translate "column 0 of the tree's menu" back into
                // the original feature index.
                $counts[$features[$localIndex]] += $splits;
            }
        }

        $total = array_sum($counts);
        if ($total > 0) {
            $counts = array_map(
                static fn (float $count): float => $count / $total,
                $counts
            );
        }

        return $counts;
    }

    /**
     * Ask every tree for its number and return the mean of all the
     * answers - the step edges land in different places in each tree,
     * so the average comes out smooth.
     */
    private function averageRow(array $row): float
    {
        $sum = 0.0;

        foreach ($this->trees as ['tree' => $tree, 'features' => $features]) {
            $sum += $tree->predict([$this->projectRow($row, $features)])[0];
        }

        return $sum / count($this->trees);
    }

    /**
     * Keep only the columns this tree is allowed to look at, so a
     * tree with a restricted menu can still be asked about full rows.
     *
     * @param array<int, int> $features
     */
    private function projectRow(array $row, array $features): array
    {
        $projected = [];
        foreach ($features as $feature) {
            $projected[] = $row[$feature];
        }

        return $projected;
    }

    /**
     * Draw the tree's feature menu: maxFeatures random columns out of
     * all features, where maxFeatures = ceil(sqrt(feature count)), the
     * classic default carried over from classification forests.
     *
     * @return array<int, int> Sorted feature indices.
     */
    private function randomFeatureSubset(): array
    {
        $indices = range(0, $this->featureCount - 1);

        // Fisher-Yates shuffle driven by the seeded generator.
        for ($i = count($indices) - 1; $i > 0; $i--) {
            $j = mt_rand(0, $i);
            [$indices[$i], $indices[$j]] = [$indices[$j], $indices[$i]];
        }

        $subset = array_slice($indices, 0, $this->maxFeatures());
        sort($subset);

        return $subset;
    }

    private function maxFeatures(): int
    {
        return max(1, (int) ceil(sqrt($this->featureCount)));
    }

    /**
     * Check every row and return the feature count.
     */
    private function validateRows(array $samples): int
    {
        $featureCount = null;

        foreach ($samples as $i => $row) {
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
        }

        return $featureCount;
    }

    private function assertTrained(): void
    {
        if (!$this->trained) {
            throw new RuntimeException('The model must be trained before predicting. Call train() first.');
        }
    }
}
