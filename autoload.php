<?php

/**
 * Development autoloader (PSR-4).
 *
 * In production, run `composer install` and require `vendor/autoload.php`
 * instead. This file exists so the library can be used and tested without
 * Composer.
 */

declare(strict_types=1);

spl_autoload_register(static function (string $class): void {
    $prefix = 'ML\\';
    $baseDir = __DIR__ . '/src/';

    if (!str_starts_with($class, $prefix)) {
        return;
    }

    $relativeClass = substr($class, strlen($prefix));
    $file = $baseDir . str_replace('\\', '/', $relativeClass) . '.php';

    if (is_file($file)) {
        require $file;
    }
});
