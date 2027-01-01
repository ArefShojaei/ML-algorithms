<?php

/**
 * Entry point that runs the whole test suite.
 *
 *   php tests/run.php          (or `composer test` when Composer is used)
 */

declare(strict_types=1);

require __DIR__ . '/bootstrap.php';

// Every file in tests/ that starts with "Test" is part of the suite.
foreach (glob(__DIR__ . '/Test*.php') as $file) {
    echo '-> ' . basename($file) . "\n";
    require $file;
}

exit(run_tests());
