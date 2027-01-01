<?php

/**
 * Runs every example in order. Use it as a quick smoke test:
 *
 *   php examples/run_all.php
 */

declare(strict_types=1);

foreach (glob(__DIR__ . '/[0-9]*.php') as $example) {
    echo "====================================================\n";
    echo '  ' . basename($example) . "\n";
    echo "====================================================\n";
    passthru('php ' . escapeshellarg($example), $code);
    if ($code !== 0) {
        echo "\nFAILED with exit code {$code}\n";
        exit($code);
    }
    echo "\n";
}

echo "All examples finished successfully.\n";
