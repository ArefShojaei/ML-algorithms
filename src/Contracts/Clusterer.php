<?php

declare(strict_types=1);

namespace ML\Contracts;

/**
 * Contract for clustering models - they group data WITHOUT labels.
 *
 * Classification and clustering sound similar but are fundamentally
 * different:
 *
 *   - Classification: you HAVE labeled examples (spam / not spam)
 *                     and you learn from them.  (supervised)
 *   - Clustering:     you only have raw samples, no answers at all.
 *                     The model discovers natural groups on its own.
 *                     (unsupervised)
 *
 * Because there are no targets, train() only receives samples.
 * The discovered groups get arbitrary ids (0, 1, 2, ...) - the
 * meaning of each group is interpreted by a human afterwards,
 * e.g. "cluster 0 = high income, low spending".
 */
interface Clusterer
{
    /**
     * Discover groups in unlabeled data.
     *
     * @param array $samples Input rows (numbers only), no targets.
     *
     * @return static The fitted model, so calls can be chained.
     */
    public function train(array $samples): static;

    /**
     * Assign each sample to the group it belongs to.
     *
     * @return array One cluster id (int) per sample.
     *               Convention: -1 means "noise / no cluster".
     */
    public function predict(array $samples): array;

    /**
     * Whether train() has been called at least once.
     */
    public function isTrained(): bool;
}
