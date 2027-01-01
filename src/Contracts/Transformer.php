<?php

declare(strict_types=1);

namespace ML\Contracts;

/**
 * Contract for data transformers - they reshape data, they do not learn answers.
 *
 * Most real-world ML pipelines look like this:
 *
 *   raw data -> [transform] -> [transform] -> model -> prediction
 *
 * Transformers are the "prepare the data" steps. Typical jobs:
 *   - scaling:   put every feature into a comparable range (0..1)
 *   - encoding:  turn text labels ("yes"/"no") into numbers (1/0)
 *   - cleaning:  fill missing values
 *
 * Two phases, mirroring train/predict of models:
 *
 *   fit()       -> learn whatever the transformer needs to remember
 *                  (e.g. the mean and standard deviation of each column)
 *   transform() -> apply the learned transformation to any data
 *
 * IMPORTANT: always fit on TRAINING data only, then transform the
 * test data with the same fitted transformer. Fitting on test data
 * leaks information and inflates your results.
 */
interface Transformer
{
    /**
     * Learn the transformation parameters from data.
     *
     * @param array $samples Input rows used to compute the parameters
     *                       (e.g. min/max of every column).
     *
     * @return static The fitted transformer, so calls can be chained.
     */
    public function fit(array $samples): static;

    /**
     * Apply the learned transformation.
     *
     * @param array $samples Rows to transform (same column count as fit()).
     *
     * @return array The transformed rows.
     */
    public function transform(array $samples): array;
}
