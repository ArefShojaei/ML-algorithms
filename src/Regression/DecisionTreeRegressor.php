<?php

declare(strict_types=1);

namespace ML\Regression;

use ML\Contracts\Regressor;
use ML\Support\Math;
use RuntimeException;

/**
 * Decision Tree Regressor - predict a NUMBER with a staircase.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * A regression tree asks yes/no questions about the features, exactly
 * like its sibling DecisionTreeClassifier - the only difference is the
 * ANSWER it stores in each leaf: instead of a majority label it stores
 * the AVERAGE of the targets that landed there. The result is a
 * piecewise-constant prediction: the input space is carved into
 * rectangles, and inside each rectangle the model always predicts one
 * fixed number. Plot the predictions along one feature and you see a
 * STAIRCASE.
 *
 * This is the model to reach for when a straight line (or plane) is
 * too STIFF for your data: house price that jumps once the apartment
 * crosses a subway line, delivery time that only depends on how many
 * items fit in one van - relationships with thresholds, jumps and
 * pockets that no straight line can follow.
 *
 * ---------------------------------------------------------------------------
 * HOW IT WORKS (CART with variance reduction)
 * ---------------------------------------------------------------------------
 *   1. Start with all training samples in one group.
 *   2. Try every possible question "feature f <= t?" (t = midpoint
 *      between neighboring distinct values, same as the classifier).
 *   3. Score each question by the VARIANCE of the targets - variance
 *      is the mean squared distance of the targets from their own
 *      average, i.e. "how much would we miss if we always predicted
 *      the average here?". The best question is the one whose YES/NO
 *      groups have the lowest size-weighted average variance: after
 *      the split, each side's average describes its own members much
 *      better than the old single average did.
 *   4. Split, then recurse inside each group.
 *   5. A group becomes a LEAF when its targets are all (almost) equal,
 *      the depth limit is hit, it holds fewer than minSamplesSplit
 *      samples, or no question separates it. The leaf predicts the
 *      MEAN target of its samples.
 *
 * WARNING about the staircase: predictions move in flat steps, so
 * they never slope smoothly. Between two training points the model
 * holds the last step's value, which can look odd next to the true
 * curve. If you need smooth output, average many trees
 * (ML\Ensemble\RandomForestRegressor) or fit a curve
 * (PolynomialRegression) instead.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Target driven by thresholds and jumps ("under 2 km = fast,
 *     above = slow")
 *   - When a linear model's residuals look structured - a staircase
 *     bends wherever the data bends
 *   - When you want the prediction logic readable as rules
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - Genuinely smooth relationships (a line or polynomial is simpler
 *     and interpolates better)
 *   - Extrapolation: a tree can never predict outside the range of
 *     its training targets - it has no slope, only steps
 *   - Very noisy data: a deep tree happily carves steps around noise
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + Follows any non-linear pattern  | - Overfits without depth limits
 * + No feature scaling needed       | - Output is step-like, never
 * + Human-readable split logic        smooth between training points
 * + Trains fast, zero config        | - Cannot extrapolate beyond the
 *                                      training target range
 *                                   | - Unstable: a tiny data change
 *                                     can grow a different tree
 *                                   | - Greedy splits, not globally
 *                                     optimal (same as all CART trees)
 */
final class DecisionTreeRegressor implements Regressor
{
    /**
     * The root of the learned tree: null before training.
     *
     * A LEAF is ['leaf' => true, 'value' => <mean target>, 'n' => ...]
     * and a SPLIT is ['leaf' => false, 'feature' => 0,
     * 'threshold' => 2.5, 'left' => <node>, 'right' => <node>],
     * where 'left' holds the samples answering YES.
     */
    private ?array $root = null;

    /**
     * How many features the training data had (one entry per column
     * for featureSplitCounts()).
     */
    private int $featureCount = 0;

    private bool $trained = false;

    /**
     * @param int $maxDepth         Maximum number of questions per
 *                              prediction. Fewer steps = smoother,
 *                              more biased model; more steps =
 *                              tighter fit, more overfitting.
     * @param int $minSamplesSplit  Minimum samples a group needs before
 *                              it may be split. Raise it to keep
 *                              steps from forming around noise.
     */
    public function __construct(
        private readonly int $maxDepth = 10,
        private readonly int $minSamplesSplit = 2
    ) {
        if ($this->maxDepth < 1) {
            throw new \InvalidArgumentException('maxDepth must be at least 1.');
        }
        if ($this->minSamplesSplit < 2) {
            throw new \InvalidArgumentException('minSamplesSplit must be at least 2.');
        }
    }

    public function train(array $samples, array $targets): static
    {
        $this->featureCount = $this->validateTrainingData($samples, $targets);

        $targets = array_map(floatval(...), $targets);

        $this->root = $this->buildNode($samples, $targets, 0);
        $this->trained = true;

        return $this;
    }

    public function predict(array $samples): array
    {
        $this->assertTrained();

        return array_map(
            fn (array $row): float => $this->predictRow($row),
            $samples
        );
    }

    public function isTrained(): bool
    {
        return $this->trained;
    }

    /**
     * How many times each feature is used for a split in this tree -
     * the simple importance measure the random forests add up across
     * their trees to build featureImportance().
     *
     * @return array<int, int> One split count per feature column.
     */
    public function featureSplitCounts(): array
    {
        $this->assertTrained();

        $counts = array_fill(0, $this->featureCount, 0);
        $this->countSplits($this->root, $counts);

        return $counts;
    }

    /**
     * Drop one row at the top of the tree and follow the answers down
     * to a leaf, which answers with its mean target.
     */
    private function predictRow(array $row): float
    {
        $node = $this->root;

        while (!$node['leaf']) {
            $node = (float) $row[$node['feature']] <= $node['threshold']
                ? $node['left']
                : $node['right'];
        }

        return $node['value'];
    }

    /**
     * Turn a group of samples into a node: a leaf (an average), or a
     * split (a question) whose children are built one level deeper.
     *
     * @param array $rows    Input rows reaching this node.
     * @param array $targets Their numeric targets, same keys as $rows.
     * @param int   $depth   Questions already asked above this node.
     */
    private function buildNode(array $rows, array $targets, int $depth): array
    {
        // Stop when the answer is already decided:
        if (Math::variance($targets) < 1e-12            // all targets equal
            || $depth >= $this->maxDepth                // out of questions
            || count($rows) < $this->minSamplesSplit    // too few samples
        ) {
            return $this->makeLeaf($targets);
        }

        $split = $this->findBestSplit($rows, $targets);

        // No question separates this group any further.
        if ($split === null) {
            return $this->makeLeaf($targets);
        }

        [$leftRows, $leftTargets, $rightRows, $rightTargets] =
            $this->partition($rows, $targets, $split['feature'], $split['threshold']);

        return [
            'leaf' => false,
            'feature' => $split['feature'],
            'threshold' => $split['threshold'],
            'left' => $this->buildNode($leftRows, $leftTargets, $depth + 1),
            'right' => $this->buildNode($rightRows, $rightTargets, $depth + 1),
        ];
    }

    /**
     * Find the question that shrinks the targets' spread the most.
     *
     * Every candidate "feature f <= t?" (t = midpoint between
     * neighboring distinct values) is scored by the size-weighted
     * average VARIANCE of the targets in its YES/NO groups; the lower,
     * the better each side's mean describes its own members.
     *
     * @return array|null ['feature' => int, 'threshold' => float],
     *                    or null when no feature has two distinct values.
     */
    private function findBestSplit(array $rows, array $targets): ?array
    {
        $n = count($rows);
        $bestSplit = null;
        $bestScore = PHP_FLOAT_MAX;

        for ($feature = 0; $feature < $this->featureCount; $feature++) {
            $values = [];
            foreach ($rows as $index => $row) {
                $values[$index] = (float) $row[$feature];
            }

            $distinct = Math::unique($values);
            sort($distinct);

            if (count($distinct) < 2) {
                continue; // this feature asks no useful question
            }

            for ($i = 0; $i < count($distinct) - 1; $i++) {
                $threshold = ($distinct[$i] + $distinct[$i + 1]) / 2.0;

                $leftTargets = [];
                $rightTargets = [];
                foreach ($values as $index => $value) {
                    if ($value <= $threshold) {
                        $leftTargets[] = $targets[$index];
                    } else {
                        $rightTargets[] = $targets[$index];
                    }
                }

                // A question everybody answers the same way is useless.
                if ($leftTargets === [] || $rightTargets === []) {
                    continue;
                }

                $weighted = (
                    count($leftTargets) * Math::variance($leftTargets)
                    + count($rightTargets) * Math::variance($rightTargets)
                ) / $n;

                // Strict "<" keeps the FIRST winner on ties, which is
                // what makes the tree fully deterministic.
                if ($weighted < $bestScore) {
                    $bestScore = $weighted;
                    $bestSplit = ['feature' => $feature, 'threshold' => $threshold];
                }
            }
        }

        return $bestSplit;
    }

    /**
     * Ask one question and split the samples into the YES group and
     * the NO group.
     *
     * @return array [yesRows, yesTargets, noRows, noTargets]
     */
    private function partition(array $rows, array $targets, int $feature, float $threshold): array
    {
        $leftRows = [];
        $leftTargets = [];
        $rightRows = [];
        $rightTargets = [];

        foreach ($rows as $index => $row) {
            if ((float) $row[$feature] <= $threshold) {
                $leftRows[] = $row;
                $leftTargets[] = $targets[$index];
            } else {
                $rightRows[] = $row;
                $rightTargets[] = $targets[$index];
            }
        }

        return [$leftRows, $leftTargets, $rightRows, $rightTargets];
    }

    /**
     * Build a leaf: it predicts the MEAN target of its samples.
     */
    private function makeLeaf(array $targets): array
    {
        return [
            'leaf' => true,
            'value' => Math::mean($targets),
            'n' => count($targets),
        ];
    }

    /**
     * Recursively count which features the tree asks about.
     *
     * @param array<int, int> $counts
     */
    private function countSplits(array $node, array &$counts): void
    {
        if ($node['leaf']) {
            return;
        }

        $counts[$node['feature']]++;
        $this->countSplits($node['left'], $counts);
        $this->countSplits($node['right'], $counts);
    }

    /**
     * Check the training data and return its feature count.
     */
    private function validateTrainingData(array $samples, array $targets): int
    {
        if ($samples === [] || count($samples) !== count($targets)) {
            throw new \InvalidArgumentException(
                'train() needs the same, non-zero number of samples and targets.'
            );
        }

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
