<?php

declare(strict_types=1);

namespace ML\Ensemble;

use ML\Classification\DecisionTreeClassifier;
use ML\Contracts\Classifier;
use RuntimeException;

/**
 * Random Forest Classifier - a committee of decision trees that votes.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * A single decision tree can be brilliantly wrong: it memorizes its
 * particular training data and trips over its noise. A random forest
 * fixes this with the WISDOM OF THE CROWD. Ask a hundred slightly
 * different people the same question and take the most common answer,
 * and the crowd is usually more right than almost any individual -
 * PROVIDED the individuals are both COMPETENT and DIFFERENT. A forest
 * keeps every member competent (each is a full decision tree) and
 * makes the members different with two doses of randomness, explained
 * below. Its final answer is a majority vote across all trees.
 *
 * ---------------------------------------------------------------------------
 * HOW IT WORKS (bagging = bootstrap aggregating)
 * ---------------------------------------------------------------------------
 *   1. PLANT nEstimators trees. Each tree trains on its own BOOTSTRAP
 *      sample: draw n rows from the training set WITH replacement,
 *      like refilling a lottery bowl after every draw, so some rows
 *      appear twice and roughly a third are left out entirely.
 *      -> Randomness source #1: every tree sees a different menu of
 *         ROWS.
 *
 *   2. LIMIT THE MENU: each tree may only ask about a random subset of
 *      the features, of size maxFeatures = ceil(sqrt(total features))
 *      - the classic default for classification forests (for 100
 *      features each tree sees 10, for 4 it sees 2). One dominant
 *      feature can no longer be the star of EVERY tree, so trees are
 *      forced to explore the other features too.
 *      -> Randomness source #2: every tree sees a different menu of
 *         FEATURES.
 *
 *   3. VOTE: to classify a new sample, every tree answers and the
 *      most popular answer wins.
 *
 * WHY TWO RANDOMNESS SOURCES? Row sampling alone would still produce
 * near-identical trees whenever a few strong features dominate - all
 * trees would ask about them first. The feature lottery pushes the
 * trees APART (decorrelates them), and decorrelation is the whole
 * point: averaging removes each tree's individual errors, but only
 * the errors the trees do NOT share. The more different the trees,
 * the more errors cancel out. One overfit tree's weird quirk gets
 * outvoted by the crowd.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - The go-to first model for tabular data (competitions, business
 *     ML): strong accuracy with almost no tuning
 *   - Ranking which features matter at all (featureImportance())
 *   - When you suspect non-linear, threshold-heavy patterns
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - When every single prediction must be explainable as one clear
 *     rule path - 100 trees are a crowd, not a sentence (use a single
 *     tree and accept its lower accuracy)
 *   - Sparse high-dimensional data like raw text or images
 *   - Tiny datasets or strict latency/memory budgets (you pay for
 *     nEstimators trees)
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Far more accurate than one tree | - No longer one readable rule
 * + Robust to noise & overfitting     set: explanations get fuzzy
 * + No feature scaling needed       | - Slower and heavier: every
 * + featureImportance() ranks        |   prediction runs through ALL
 *   features                          the trees
 * + Hard to misconfigure             | - Importance shifts slightly
 *                                     between runs; fix the seed for
 *                                       reproducible reports
 */
final class RandomForestClassifier implements Classifier
{
    /**
     * The planted trees, each remembering which feature columns it
     * was allowed to look at.
     *
     * @var array<int, array{tree: DecisionTreeClassifier, features: array<int, int>}>
     */
    private array $trees = [];

    /**
     * Feature count of the training data (for featureImportance()).
     */
    private int $featureCount = 0;

    private bool $trained = false;

    /**
     * @param int $nEstimators      How many trees to plant (the crowd
     *                              size). More = stabler and slower;
     *                              10-100 is the usual range.
     * @param int $maxDepth         Per-tree depth limit. Forests
     *                              tolerate deep trees better than a
     *                              single tree does, but very deep
     *                              trees still overfit.
     * @param int $minSamplesSplit  Per-tree minimum group size for a
     *                              split, see DecisionTreeClassifier.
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

            $tree = new DecisionTreeClassifier($this->maxDepth, $this->minSamplesSplit);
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
            fn (array $row): mixed => $this->voteRow($row),
            $samples
        );
    }

    public function isTrained(): bool
    {
        return $this->trained;
    }

    /**
     * How important each feature is, on a 0..1 scale (the values sum
     * to 1). This is a simple, honest measure: it counts how often
     * the forest's trees chose each feature for a split, then
     * normalizes the counts. Features the trees keep asking about are
     * important; features they never mention are not. (Fancier
     * libraries weight each split by how much impurity it removed -
     * same idea, extra bookkeeping.)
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
     * Every tree gets a vote; the most popular answer wins. Ties go
     * to the answer that appeared first in the voting order, which
     * keeps results deterministic.
     */
    private function voteRow(array $row): mixed
    {
        $tallies = [];

        foreach ($this->trees as ['tree' => $tree, 'features' => $features]) {
            $answer = $tree->predict([$this->projectRow($row, $features)])[0];

            $key = (is_int($answer) || is_string($answer)) ? $answer : (string) $answer;
            if (isset($tallies[$key])) {
                $tallies[$key]['count']++;
            } else {
                $tallies[$key] = ['answer' => $answer, 'count' => 1];
            }
        }

        $bestAnswer = null;
        $bestCount = 0;
        foreach ($tallies as ['answer' => $answer, 'count' => $count]) {
            if ($count > $bestCount) {
                $bestCount = $count;
                $bestAnswer = $answer;
            }
        }

        return $bestAnswer;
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
     * classic default for classification forests.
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
