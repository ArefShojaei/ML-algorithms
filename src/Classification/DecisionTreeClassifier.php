<?php

declare(strict_types=1);

namespace ML\Classification;

use ML\Contracts\Classifier;
use ML\Support\Math;
use RuntimeException;

/**
 * Decision Tree Classifier - predict a CATEGORY by playing
 * "20 questions" with your data.
 *
 * ---------------------------------------------------------------------------
 * WHAT IT IS
 * ---------------------------------------------------------------------------
 * Think of the game "20 questions": to guess what a person is thinking
 * you ask yes/no questions one at a time - "is it bigger than a
 * breadbox?" - and every answer narrows the possibilities until only
 * one answer remains. A decision tree does exactly that with data.
 * It learns a sequence of questions of the form "is feature X at most
 * value T?" and stores them as a tree. Classifying a new sample means
 * dropping it at the top of the tree and following its answers down
 * to a leaf, which holds the final answer (a category). Unlike most
 * models, you can read the whole model aloud as a list of rules -
 * call rules() to see it. That interpretability is the tree's
 * superpower.
 *
 * ---------------------------------------------------------------------------
 * HOW IT WORKS (the CART algorithm with GINI impurity)
 * ---------------------------------------------------------------------------
 * Training is nothing more than deciding which questions to ask:
 *
 *   1. Start with all training samples in one group.
 *   2. Try EVERY possible question: for every feature, sort its
 *      distinct values and try the midpoint between each neighboring
 *      pair as a threshold. Values [1.9, 2, 5] produce the candidate
 *      questions "feature <= 1.95?" and "feature <= 3.5?".
 *   3. Score each question with GINI impurity - a number between 0
 *      and 1 that means "how mixed up are the labels in this group?".
 *      0 = everybody shares one label (pure), high = labels are
 *      scrambled. Example: labels [spam, spam, ham] give
 *      1 - (2/3)^2 - (1/3)^2 = 0.444. A good question splits the
 *      group into two sub-groups whose size-weighted average impurity
 *      is as low as possible - both sides become purer.
 *   4. Keep the best question, split the samples into a YES group
 *      (value <= threshold) and a NO group, and repeat the whole
 *      process inside each group (recursion).
 *   5. Stop inside a group when it is PURE (one label left), when the
 *      tree reaches maxDepth, when it holds fewer than
 *      minSamplesSplit samples, or when no question separates
 *      anything (e.g. two identical rows with different labels).
 *      The group then becomes a LEAF that predicts its majority
 *      label.
 *
 * ---------------------------------------------------------------------------
 * WHEN TO USE IT
 * ---------------------------------------------------------------------------
 *   - Tabular business rules: "approve this loan?" - and you must
 *     justify every decision to a human
 *   - Boundaries that are clearly not straight lines (a tree draws
 *     staircase-shaped borders)
 *   - Quick, strong baseline: no scaling, no tuning, trains instantly
 *
 * WHEN NOT TO USE IT
 * ---------------------------------------------------------------------------
 *   - Raw images / text / very high-dimensional data (deep nets win)
 *   - When you need stable models or probabilities: see
 *     ML\Ensemble\RandomForestClassifier, which averages many trees
 *   - Tiny noisy datasets: pruning here is only maxDepth/minSamplesSplit
 *
 * ---------------------------------------------------------------------------
 * PROS                              | CONS
 * ---------------------------------------------------------------------------
 * + No feature scaling needed      | - Overfits quickly without depth
 * + Captures non-linear patterns     limits (memorizes noise)
 * + Human-readable rules (rules())  | - Unstable: a tiny data change
 * + Trains fast, zero config          can grow a completely different
 *                                      tree
 *                                   | - Greedy: every question is only
 *                                     locally best, so the tree is not
 *                                     guaranteed to be the best possible
 */
final class DecisionTreeClassifier implements Classifier
{
    /**
     * The root of the learned tree: null before training.
     *
     * A node is a plain array. A LEAF is
     *   ['leaf' => true, 'prediction' => <label>, 'counts' => ..., 'n' => ...]
     * and a SPLIT (a question) is
     *   ['leaf' => false, 'feature' => 0, 'threshold' => 2.5,
     *    'left' => <node>, 'right' => <node>, 'counts' => ..., 'n' => ...]
     * where 'left' holds the samples answering YES ("value <= threshold").
     */
    private ?array $root = null;

    /**
     * How many features the training data had (so featureSplitCounts()
     * can return one entry per column even if some are never used).
     */
    private int $featureCount = 0;

    private bool $trained = false;

    /**
     * @param int $maxDepth         The maximum number of questions a
     *                              prediction may ask (the tree's height
     *                              limit). Small values keep the model
     *                              simple and readable; large values let
     *                              it memorize - the main overfit knob.
     * @param int $minSamplesSplit  A group needs at least this many
     *                              samples before it may be split. Raise
     *                              it to stop the tree from chopping
     *                              tiny groups into single samples.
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

        $this->root = $this->buildNode($samples, $targets, 0);
        $this->trained = true;

        return $this;
    }

    public function predict(array $samples): array
    {
        $this->assertTrained();

        return array_map(
            fn (array $row): mixed => $this->predictRow($row),
            $samples
        );
    }

    public function isTrained(): bool
    {
        return $this->trained;
    }

    /**
     * The tree as human-readable rules - the whole reason trees are
     * loved: you can EXPLAIN any prediction by reading its path out
     * loud. One line per node, indented by depth. Example:
     *
     *     feature_0 <= 3.5 -> yes: [a: 2] no: [b: 2]
     *       -> predict a (2 samples)
     *       -> predict b (2 samples)
     *
     * "yes" lists the labels of the samples that satisfy the question
     * (go left), "no" the ones that do not (go right).
     *
     * @return array<int, string> One readable line per node.
     */
    public function rules(): array
    {
        $this->assertTrained();

        $lines = [];
        $this->collectRules($this->root, 0, $lines);

        return $lines;
    }

    /**
     * How many times each feature is used for a split in this tree.
     * A feature asked about at every level clearly matters; a feature
     * never asked about does not. The random forests add these counts
     * across their trees to build featureImportance().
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
     * Drop one row at the top of the tree and follow the answers:
     * "yes" (value <= threshold) goes left, "no" goes right, until a
     * leaf answers with its label.
     */
    private function predictRow(array $row): mixed
    {
        $node = $this->root;

        while (!$node['leaf']) {
            $node = (float) $row[$node['feature']] <= $node['threshold']
                ? $node['left']
                : $node['right'];
        }

        return $node['prediction'];
    }

    /**
     * The heart of training: turn a group of samples into a node -
     * either a leaf (an answer) or a split (a question) whose two
     * children are built the same way, one level deeper.
     *
     * @param array $rows   Input rows reaching this node.
     * @param array $labels Their labels, same keys as $rows.
     * @param int   $depth  How many questions were already asked above
     *                      this node (the root has depth 0).
     */
    private function buildNode(array $rows, array $labels, int $depth): array
    {
        $counts = $this->labelCounts($labels);

        // Stop asking questions when the answer is already decided:
        if (count($counts) === 1                     // pure: everyone agrees
            || $depth >= $this->maxDepth             // out of questions
            || count($rows) < $this->minSamplesSplit // too few samples to split
        ) {
            return $this->makeLeaf($labels, $counts);
        }

        $split = $this->findBestSplit($rows, $labels);

        // No question separates this group any further.
        if ($split === null) {
            return $this->makeLeaf($labels, $counts);
        }

        [$leftRows, $leftLabels, $rightRows, $rightLabels] =
            $this->partition($rows, $labels, $split['feature'], $split['threshold']);

        return [
            'leaf' => false,
            'feature' => $split['feature'],
            'threshold' => $split['threshold'],
            'counts' => $counts,
            'n' => count($rows),
            'left' => $this->buildNode($leftRows, $leftLabels, $depth + 1),
            'right' => $this->buildNode($rightRows, $rightLabels, $depth + 1),
        ];
    }

    /**
     * Find the question that purifies the group the most.
     *
     * Every candidate question has the form "feature f <= t?" where t
     * is the midpoint between two neighboring distinct values of f.
     * The winner is the candidate whose YES/NO groups have the lowest
     * size-weighted average GINI impurity.
     *
     * @return array|null ['feature' => int, 'threshold' => float],
     *                    or null when no feature has two distinct values.
     */
    private function findBestSplit(array $rows, array $labels): ?array
    {
        $n = count($rows);
        $bestSplit = null;
        $bestImpurity = PHP_FLOAT_MAX;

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

                $leftLabels = [];
                $rightLabels = [];
                foreach ($values as $index => $value) {
                    if ($value <= $threshold) {
                        $leftLabels[] = $labels[$index];
                    } else {
                        $rightLabels[] = $labels[$index];
                    }
                }

                // A question everybody answers the same way is useless.
                if ($leftLabels === [] || $rightLabels === []) {
                    continue;
                }

                $weighted = (
                    count($leftLabels) * $this->gini($leftLabels)
                    + count($rightLabels) * $this->gini($rightLabels)
                ) / $n;

                // Strict "<" keeps the FIRST winner on ties, which is
                // what makes the tree fully deterministic.
                if ($weighted < $bestImpurity) {
                    $bestImpurity = $weighted;
                    $bestSplit = ['feature' => $feature, 'threshold' => $threshold];
                }
            }
        }

        return $bestSplit;
    }

    /**
     * Ask one question ("is feature $feature at most $threshold?") and
     * split the samples into the YES group and the NO group.
     *
     * @return array [yesRows, yesLabels, noRows, noLabels]
     */
    private function partition(array $rows, array $labels, int $feature, float $threshold): array
    {
        $leftRows = [];
        $leftLabels = [];
        $rightRows = [];
        $rightLabels = [];

        foreach ($rows as $index => $row) {
            if ((float) $row[$feature] <= $threshold) {
                $leftRows[] = $row;
                $leftLabels[] = $labels[$index];
            } else {
                $rightRows[] = $row;
                $rightLabels[] = $labels[$index];
            }
        }

        return [$leftRows, $leftLabels, $rightRows, $rightLabels];
    }

    /**
     * GINI impurity: how mixed up are these labels? 0 = pure (a single
     * label), heading to 1 = maximally scrambled. In words: take every
     * label's share of the group, square it, add the squares up, and
     * subtract that sum from 1.
     */
    private function gini(array $labels): float
    {
        $n = count($labels);
        if ($n === 0) {
            return 0.0;
        }

        $impurity = 1.0;
        foreach ($this->labelCounts($labels) as ['count' => $count]) {
            $share = $count / $n;
            $impurity -= $share * $share;
        }

        return $impurity;
    }

    /**
     * Count how often each label appears, remembering the order of
     * first appearance (used for stable, deterministic tie-breaking).
     *
     * @return array<string, array{label: mixed, count: int}>
     */
    private function labelCounts(array $labels): array
    {
        $counts = [];
        foreach ($labels as $label) {
            $key = (is_int($label) || is_string($label)) ? $label : (string) $label;

            if (isset($counts[$key])) {
                $counts[$key]['count']++;
            } else {
                $counts[$key] = ['label' => $label, 'count' => 1];
            }
        }

        return $counts;
    }

    /**
     * Build a leaf node: it stores the majority label (the answer) and
     * how many samples of each label landed here.
     *
     * @param array $labels The leaf's samples.
     * @param array $counts Pre-computed labelCounts() of $labels.
     */
    private function makeLeaf(array $labels, array $counts): array
    {
        $bestLabel = null;
        $bestCount = -1;

        // Ties go to the label that appeared first - deterministic.
        foreach ($counts as ['label' => $label, 'count' => $count]) {
            if ($count > $bestCount) {
                $bestCount = $count;
                $bestLabel = $label;
            }
        }

        return [
            'leaf' => true,
            'prediction' => $bestLabel,
            'counts' => $counts,
            'n' => count($labels),
        ];
    }

    /**
     * Walk the tree and emit one line per node.
     *
     * @param array<int, string> $lines
     */
    private function collectRules(array $node, int $depth, array &$lines): void
    {
        $indent = str_repeat('  ', $depth);

        if ($node['leaf']) {
            $lines[] = sprintf(
                '%s-> predict %s (%d samples)',
                $indent,
                (string) $node['prediction'],
                $node['n']
            );

            return;
        }

        $lines[] = sprintf(
            '%sfeature_%d <= %s -> yes: %s no: %s',
            $indent,
            $node['feature'],
            self::formatNumber($node['threshold']),
            $this->formatCounts($node['left']),
            $this->formatCounts($node['right'])
        );

        $this->collectRules($node['left'], $depth + 1, $lines);
        $this->collectRules($node['right'], $depth + 1, $lines);
    }

    /**
     * A node's label distribution rendered as "[a: 2, b: 1]".
     */
    private function formatCounts(array $node): string
    {
        $parts = [];
        foreach ($node['counts'] as ['label' => $label, 'count' => $count]) {
            $parts[] = (string) $label . ': ' . $count;
        }

        return '[' . implode(', ', $parts) . ']';
    }

    /**
     * Trim trailing zeros so 3.5 stays "3.5" and 3.0 becomes "3".
     */
    private static function formatNumber(float $value): string
    {
        $formatted = rtrim(rtrim(sprintf('%.4f', $value), '0'), '.');

        return $formatted === '-0' ? '0' : $formatted;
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
