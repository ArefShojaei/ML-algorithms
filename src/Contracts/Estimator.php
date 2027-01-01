<?php

declare(strict_types=1);

namespace ML\Contracts;

/**
 * The base contract every learning model must follow.
 *
 * An "Estimator" is anything that can LEARN from historical data
 * (the training phase) and then make PREDICTIONS on new, unseen data
 * (the prediction phase). Both steps share the same shape:
 *
 *   train()  -> feed the model examples (inputs + correct answers)
 *   predict() -> ask the model for answers on new inputs
 *
 * This interface is intentionally tiny: two methods, one contract.
 * Every concrete algorithm (linear regression, KNN, decision trees, ...)
 * implements it, which means calling code never has to care about
 * WHICH algorithm it is talking to. That is the whole point of an
 * interface - it lets you swap algorithms without changing your code.
 */
interface Estimator
{
    /**
     * Learn from historical data.
     *
     * @param array $samples The input rows. Each row is a flat array of
     *                       numbers, e.g. `[[150, 7], [80, 5]]` means two
     *                       samples with two features each.
     * @param array $targets The correct answer for every sample, e.g.
     *                       `[12.5, 8.0]`. One target per sample, same order.
     *
     * @return static The trained model, so calls can be chained.
     */
    public function train(array $samples, array $targets): static;

    /**
     * Predict answers for new samples.
     *
     * @param array $samples One or more input rows (same shape as train()).
     *
     * @return array One prediction per input row.
     */
    public function predict(array $samples): array;

    /**
     * Whether train() has been called at least once.
     */
    public function isTrained(): bool;
}
