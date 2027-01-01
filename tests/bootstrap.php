<?php

/**
 * Tiny test harness - zero dependencies, readable by anyone.
 *
 * Usage in a test file:
 *
 *     test('KNN classifies the fruit correctly', function () {
 *         assertEqual(3, 1 + 2);
 *     });
 *
 * Run everything with:  php tests/run.php
 */

declare(strict_types=1);

require __DIR__ . '/../autoload.php';

/** @var array<string, callable> */
$GLOBALS['__tests'] = [];

function test(string $name, callable $body): void
{
    $GLOBALS['__tests'][$name] = $body;
}

/** @var array<string, string> */
$GLOBALS['__test_results'] = ['passed' => [], 'failed' => []];

function assertEqual(mixed $expected, mixed $actual, string $message = ''): void
{
    if ($expected !== $actual) {
        throw new RuntimeException(
            ($message !== '' ? $message . ': ' : '')
            . 'expected ' . var_export($expected, true)
            . ', got ' . var_export($actual, true)
        );
    }
}

function assertClose(float $expected, float $actual, float $tolerance = 1e-6, string $message = ''): void
{
    if (abs($expected - $actual) > $tolerance) {
        throw new RuntimeException(
            ($message !== '' ? $message . ': ' : '')
            . 'expected ~' . $expected . ', got ' . $actual
        );
    }
}

function assertTrue(mixed $condition, string $message = 'Expected true'): void
{
    if (!$condition) {
        throw new RuntimeException($message);
    }
}

function run_tests(): int
{
    $passed = 0;
    $failed = 0;

    foreach ($GLOBALS['__tests'] as $name => $body) {
        try {
            $body();
            $passed++;
            echo "  PASS  {$name}\n";
        } catch (Throwable $e) {
            $failed++;
            echo "  FAIL  {$name}\n";
            echo '        ' . $e->getMessage() . "\n";
        }
    }

    echo "\n{$passed} passed, {$failed} failed\n";

    return $failed === 0 ? 0 : 1;
}
