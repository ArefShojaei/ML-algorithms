<?php

declare(strict_types=1);

namespace ML\Contracts;

/**
 * Contract for classifiers - models that predict a CATEGORY.
 *
 * A classifier answers questions like:
 *   - "spam" or "not spam"?
 *   - which fruit is this: apple, orange or lemon?
 *   - will this customer churn: yes / no?
 *
 * The targets are labels (strings or integers), not numbers.
 * Technically this interface adds nothing over Estimator - it exists
 * purely as a marker, so type-hints can say "this code needs a
 * classifier" instead of "this code needs any model". That makes
 * impossible states impossible: you cannot accidentally pass a
 * regression model (which predicts numbers) where a classifier
 * (which predicts categories) is required.
 */
interface Classifier extends Estimator
{
}
