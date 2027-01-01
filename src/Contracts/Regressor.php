<?php

declare(strict_types=1);

namespace ML\Contracts;

/**
 * Contract for regressors - models that predict a NUMBER.
 *
 * A regressor answers questions like:
 *   - what is the price of this house? (e.g. 245,300.50)
 *   - how many users will visit tomorrow? (e.g. 1,204)
 *   - how much will this customer spend next month? (e.g. 74.90)
 *
 * The targets are continuous numeric values, not categories.
 * Like Classifier, this is a marker interface used for type-safety
 * and clear intent in signatures and IDE autocompletion.
 */
interface Regressor extends Estimator
{
}
