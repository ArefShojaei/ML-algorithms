# الگوریتم‌های یادگیری ماشین برای PHP

**[English](README.md)** | **[فارسی](README.fa.md)**

یک کتابخانه یادگیری ماشین برای PHP که **از صفر** نوشته شده با یک هدف مشخص:
بتوانی هر خط کد را بخوانی، هر الگوریتم را بفهمی و از آن در پروژه‌های واقعی
استفاده کنی. به مدرک ریاضی نیاز نیست — هر کلاس خودش را به زبان ساده توضیح
می‌دهد: *چیست، چطور کار می‌کند، کِی استفاده شود و کِی استفاده نشود.*

- **بدون هیچ وابستگی** — PHP خالص نسخه ۸.۲ به بالا، همین.
- **اول آموزش، بعد API** — هر الگوریتم با توضیح شهودی شروع می‌شود، نه فرمول.
- **API در سطح پروژه‌های واقعی** — قراردادها (Contracts)، Pipeline، متریک‌ها، اعتبارسنجی متقابل.
- **PSR-4** و autoloading با Composer.

```bash
composer require arefshojaei/ml-algorithms
```

---

## فهرست

۱. [شروع سریع](#شروع-سریع)
۲. [روند کار در یک تصویر](#روند-کار-در-یک-تصویر)
۳. [الگوریتم‌ها](#الگوریتم‌ها)
۴. [پیش‌پردازش داده](#پیشپردازش-داده)
۵. [ارزیابی مدل](#ارزیابی-مدل)
۶. [Pipeline (خط لوله)](#pipeline-خط-لوله)
۷. [مثال‌ها](#مثالها)
۸. [پروژه‌ها](#پروژهها)
۹. [ساختار کد](#ساختار-کد)
۱۰. [اجرای تست‌ها](#اجرای-تستها)
۱۱. [اصول طراحی](#اصول-طراحی)

---

## شروع سریع

```php
require 'vendor/autoload.php';   // یا require 'autoload.php' بدون Composer

use ML\Classification\KNearestNeighbors;
use ML\Metrics\Accuracy;
use ML\Pipeline;
use ML\Preprocessing\StandardScaler;

// ۱. داده‌ها: [وزن (گرم), شیرینی (۰ تا ۱)] -> نام میوه
$samples = [
    [150, 0.2], [160, 0.1], [155, 0.2],          // سیب
    [10,  0.9], [12,  0.8], [11,  0.95],         // توت‌فرنگی
];
$labels = ['apple', 'apple', 'apple', 'strawberry', 'strawberry', 'strawberry'];

// ۲. «مقیاس‌سازی + مدل» را در یک شیء واحد بسته‌بندی کن و آموزش بده
$model = new Pipeline([new StandardScaler()], new KNearestNeighbors(k: 3));
$model->train($samples, $labels);

// ۳. درباره یک میوه‌ی جدید و دیده‌نشده بپرس
[$prediction] = $model->predict([[120, 0.5]]);

echo "این میوه احتمالاً: {$prediction}\n";
// -> این میوه احتمالاً: apple
```

هر مدل همان ریتم دو مرحله‌ای را دارد:

```php
$model->train($samples, $targets);   // یادگیری از مثال‌ها
$model->predict($newSamples);        // پاسخ به سوال‌های جدید
```

---

## روند کار در یک تصویر

```
            ┌────────────┐   ┌────────────┐   ┌────────────┐
داده خام ►  │ پیش‌پردازش │ ─►│   آموزش    │ ─►│   پیش‌بینی  │ ─► پاسخ
            │ (مقیاس‌سازی│   │ (یادگیری   │   │ (اعمال     │
            │  و کدگذاری)│   │  الگوها)   │   │  الگوها)   │
            └────────────┘   └────────────┘   └────────────┘
                    ▲               ▲
                    └── پارامترهای پیش‌پردازش همیشه فقط از داده «آموزشی»
                        ساخته شود و بعد روی داده «تست» استفاده گردد
                        (کلاس Pipeline این کار را خودش انجام می‌دهد)
```

۱. **تفکیک داده**: یک بخش تست کنار بگذار که هرگز روی آن آموزش نمی‌گیری
   (`ModelSelection\TrainTestSplit`).
۲. **پیش‌پردازش**: ویژگی‌ها را در مقیاس‌های قابل مقایسه قرار بده (`Preprocessing\*`).
۳. **آموزش** مدل با `train()`.
۴. **ارزیابی** روی داده‌ی تست (`Metrics\*`) — هرگز روی داده‌ی آموزشی.
۵. **اعتبارسنجی متقابل** برای امتیاز قابل اعتماد (`ModelSelection\CrossValidator`).

---

## الگوریتم‌ها

### رگرسیون (Regression) — پیش‌بینی یک «عدد»

| کلاس | چه می‌کند | کاربرد معمول |
|---|---|---|
| `Regression\LinearRegression` | بهترین خط/صفحه را برازش می‌دهد. دو حل‌کننده: دقیق (`normal-equation`) یا تدریجی (`gradient-descent`). | قیمت خانه، پیش‌بینی فروش، تخمین حقوق |
| `Regression\RidgeRegression` | رگرسیون خطی + جریمه‌ی کوچک‌سازی وزن‌ها؛ نتیجه‌ی پایدار روی ویژگی‌های هم‌بسته. | وقتی ویژگی‌ها با هم هم‌خطی دارند |
| `Regression\PolynomialRegression` | توان‌های ویژگی را اضافه می‌کند تا «خط» بتواند خم شود. | منحنی‌های رشد، روابط فیزیکی‌مانند |
| `Regression\DecisionTreeRegressor` | با پله‌ای از قوانین اگر/آنگاه پیش‌بینی می‌کند. | داده‌های غیرخطی که برای خط زیادی سخت‌اند |
| `Ensemble\RandomForestRegressor` | تعداد زیادی درخت رگرسیون روی زیرمجموعه‌های تصادفی، میانگین‌گیری‌شده. | گزینه‌ی پیش‌فرض مطمئن برای رگرسیون جدولی |

### دسته‌بندی (Classification) — پیش‌بینی یک «دسته»

| کلاس | چه می‌کند | کاربرد معمول |
|---|---|---|
| `Classification\LogisticRegression` | امتیاز خطی را به احتمال (۰ تا ۱) تبدیل می‌کند. دودویی و چندکلاسه. | ریزش مشتری، قبول/مردود، ریسک بیماری |
| `Classification\KNearestNeighbors` | برچسبِ k نقطه‌ی نزدیکِ شناخته‌شده را می‌گیرد. مرحله‌ی آموزش ندارد. | خط پایه سریع، مسائل پیشنهاددهنده |
| `Classification\GaussianNaiveBayes` | توزیع هر ویژگی در هر کلاس را مدل می‌کند. سریع و کم‌خواه. | تشخیص پزشکی، متن با ویژگی‌های عددی |
| `Classification\MultinomialNaiveBayes` | روی «شمارش‌ها» (مثلاً فراوانی کلمات) کار می‌کند. فیلتر اسپم کلاسیک. | تشخیص اسپم، دسته‌بندی اسناد |
| `Classification\DecisionTreeClassifier` | قوانین اگر/آنگاهِ خوانا برای انسان یاد می‌گیرد. | تأیید وام، هر مسئله‌ی تصمیم‌قاعده‌ای |
| `Ensemble\RandomForestClassifier` | تعداد زیادی درختِ کمی متفاوت که با هم رأی می‌دهند. | دسته‌بند همه‌کاره برای داده جدولی |
| `Classification\Perceptron` | نیای شبکه‌های عصبی (سال ۱۹۵۷). فقط خطی. | آموزش، مسائل خطی‌تفکیک‌پذیر |
| `Classification\LinearSVC` | مرز جداکننده را با بیشترین حاشیه می‌کشد. | داده‌های با بعد بالا، دسته‌بندی متن |
| `NeuralNetwork\MultilayerPerceptron` | شبکه عصبی واقعی کوچک با پس‌انتشار خطا. | الگوهای پیچیده غیرخطی، فهم شبکه‌های عصبی |

### خوشه‌بندی (Clustering) — یافتن گروه‌ها بدون برچسب

| کلاس | چه می‌کند | کاربرد معمول |
|---|---|---|
| `Clustering\KMeans` | k مرکز خوشه پیدا می‌کند و هر نقطه را به نزدیک‌ترین می‌سپارد. | دسته‌بندی مشتریان، کاهش رنگ تصویر |
| `Clustering\DBSCAN` | خوشه‌های با هر شکلی را از نواحی پرتراکم می‌سازد؛ داده پرت را می‌یابد. | تشخیص تقلب/ناهنجاری، خوشه‌های شکل‌عجیب |

### کاهش بعد (Dimensionality Reduction)

| کلاس | چه می‌کند | کاربرد معمول |
|---|---|---|
| `DimensionReduction\PCA` | جهت‌های اطلاعاتیِ داده را پیدا و فقط بهترین‌ها را نگه می‌دارد. | مصورسازی (n بعد → ۲ بعد)، حذف نویز |

هر کلاس **مزایا، معایب و «کِی استفاده نشود»** خودش را در ابتدای فایل
توضیح داده — docblock را بخوانید؛ برای همین نوشته شده است.

---

## پیش‌پردازش داده

داده‌ی واقعی کثیف است. این ابزارها تمیزش می‌کنند:

| کلاس | وظیفه |
|---|---|
| `Preprocessing\StandardScaler` | هر ستون → میانگین ۰، انحراف معیار ۱. **انتخاب پیش‌فرض** برای مدل‌های فاصله‌محور و گرادیانی. |
| `Preprocessing\MinMaxScaler` | هر ستون در بازه‌ای مثل ۰ تا ۱ فشرده می‌شود. |
| `Preprocessing\Normalizer` | هر سطر به طول یک نرمال می‌شود. مناسب بردارهای متن/شباهت. |
| `Preprocessing\Imputer` | مقادیر گمشده (`null`/`NAN`) را با میانگین یا میانه‌ی ستون پر می‌کند. |
| `Preprocessing\LabelEncoder` | دسته‌ها → عدد صحیح (`cat/dog` → `0/1`). |
| `Preprocessing\OneHotEncoder` | دسته‌ها → ستون‌های باینری؛ ترتیب ساختگی بین دسته‌ها نمی‌سازد. |

```php
$scaler = new StandardScaler();
$scaler->fit($trainSamples);              // پارامترها فقط از داده «آموزش»
$trainReady = $scaler->transform($trainSamples);
$testReady  = $scaler->transform($testSamples);   // همان پارامترها، استفاده مجدد
```

---

## ارزیابی مدل

هرگز به امتیازی که روی داده‌ی آموزش حساب شده اعتماد نکن — آن حفظ‌کردن را
پاداش می‌دهد، نه یادگیری را:

```php
use ML\Metrics\Accuracy;
use ML\Metrics\ClassificationReport;
use ML\Metrics\ConfusionMatrix;
use ML\Metrics\RegressionMetrics;
use ML\ModelSelection\TrainTestSplit;
use ML\ModelSelection\CrossValidator;

// ۲۰٪ داده را برای بررسی نهایی نگه دار
$split = TrainTestSplit::split($samples, $labels, testSize: 0.2, seed: 42);

$model->train($split['train_samples'], $split['train_targets']);
$predicted = $model->predict($split['test_samples']);

// دسته‌بندی
Accuracy::score($actual, $predicted);              // 0.95
ClassificationReport::generate($actual, $predicted);
// ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'per_class' => [...]]
ConfusionMatrix::prettyPrint(ConfusionMatrix::compute($actual, $predicted));

// رگرسیون
RegressionMetrics::r2Score($actual, $predicted);   // 1.0 = کامل
RegressionMetrics::rmse($actual, $predicted);      // خطا با واحد خودِ هدف

// اعتبارسنجی متقابل: هر نمونه یک بار در k مرحله تست می‌شود
$result = CrossValidator::validate($model, $samples, $labels, folds: 5, seed: 42);
// ['scores' => [...], 'mean' => 0.93, 'std' => 0.02]
```

**کدام متریک مهم است؟** دقت (Accuracy) روی داده‌ی نامتوازن دروغ می‌گوید
(مدلی که همیشه «نه» بگوید، وقتی ۱٪ جواب‌ها «بله» است، ۹۹٪ دقیق است!).
Precision یعنی از علامت‌گذرده‌ها چند تا واقعی بودند؛ Recall یعنی از واقعی‌ها
چند تا را پیدا کردیم؛ F1 این دو را متعادل می‌کند. docblock‌ها با مثال
فیلتر اسپم این را قدم‌به‌قدم توضیح می‌دهند.

---

## Pipeline (خط لوله)

باگ شماره‌ی یک کدهای واقعی ML: پیش‌پردازش داده‌ی تست با پارامترهایی غیر از
داده‌ی آموزش. `Pipeline` این باگ را غیرممکن می‌کند:

```php
use ML\Pipeline;
use ML\Classification\LogisticRegression;
use ML\Preprocessing\StandardScaler;

$pipeline = new Pipeline(
    [new StandardScaler()],
    new LogisticRegression()
);

$pipeline->train($samples, $labels);   // مقیاس‌ساز را fit می‌کند، تبدیل، سپس آموزش
$pipeline->predict($newSamples);       // با «همان» مقیاس‌ساز تبدیل، سپس پیش‌بینی
```

کلاس `Pipeline` همان قرارداد `Estimator` را پیاده می‌کند — هرجا مدل جا
می‌گیرد، خط لوله هم جا می‌گیرد.

---

## مثال‌ها

قابل اجرا، کامنت‌گذاری‌شده و شماره‌دار — از ۰۱ شروع کن و به ترتیب جلو برو:

```bash
php examples/01_linear_regression.php           # پیش‌بینی قیمت خانه
php examples/02_logistic_regression.php         # قبول/مردود از ساعت مطالعه
php examples/03_knn.php                         # دسته‌بندی میوه + چرایی مقیاس‌سازی
php examples/04_naive_bayes_spam.php            # فیلتر اسپم کلاسیک
php examples/05_decision_tree_and_forest.php    # تأیید وام + قوانین خوانا
php examples/06_kmeans.php                      # دسته‌بندی مشتریان
php examples/07_pca.php                         # گل‌های ۴ بعدی روی نمودار ۲ بعدی
php examples/08_mlp.php                         # شبکه عصبی و مسئله XOR
php examples/09_pipeline_and_cross_validation.php  # روند کامل حرفه‌ای

php examples/run_all.php                        # اجرای همه به عنوان تست دود
```

## پروژه‌ها

برنامه‌های کامل و کوچک و واقعی روی این کتابخانه — هر یک با فایل داده و README خودش:

| پروژه | چه یاد می‌دهد |
|---|---|
| [`projects/house-price-predictor`](projects/house-price-predictor) | خواندن CSV، خط لوله، ارزیابی درست، تخمین قیمت از خط فرمان |
| [`projects/spam-detector`](projects/spam-detector) | تبدیل متن به شمارش کلمات (Bag of Words)، تفکر Precision/Recall |
| [`projects/customer-segmentation`](projects/customer-segmentation) | خوشه‌بندی بدون نظارت K-Means + تبدیل خوشه‌ها به تصمیم کسب‌وکاری |

---

## ساختار کد

```
src/
├── Contracts/          قراردادها: Estimator، Classifier، Regressor،
│                       Clusterer، Transformer (واژگان مشترک کتابخانه)
├── Support/            توابع ریاضی، عملیات ماتریسی، Dataset (خواندن CSV)
├── Preprocessing/      مقیاس‌سازها، کدگذارها، پرکننده مقادیر گمشده
├── Regression/         مدل‌های پیش‌بینی عدد
├── Classification/     مدل‌های پیش‌بینی دسته
├── Ensemble/           جنگل‌های تصادفی (رأی‌گیری چند مدل)
├── Clustering/         خوشه‌بندی بدون برچسب (KMeans، DBSCAN)
├── DimensionReduction/ PCA
├── NeuralNetwork/      شبکه‌ی چندلایه (MultilayerPerceptron)
├── ModelSelection/     تفکیک آموزش/تست، اعتبارسنجی متقابل
├── Metrics/            دقت، Precision/Recall/F1، ماتریس آشفتگی،
│                       MSE/RMSE/MAE/R2
└── Pipeline.php        پیش‌پردازشگرها + مدل در قالب یک شیء
```

---

## اجرای تست‌ها

به PHPUnit نیازی نیست — یک اجراکننده‌ی آزمون کوچک بدون وابستگی همراه پروژه است:

```bash
php tests/run.php
```

هر الگوریتم تست‌هایی دارد که روی داده‌ی کوچک آموزش می‌بینند و هم پیش‌بینی و
هم حالت‌های خطا را بررسی می‌کنند.

---

## اصول طراحی

- **SOLID**: کلاس‌های کوچک و تک‌وظیفه؛ اینترفیس‌های `Contracts\*` اجازه می‌دهند
  الگوریتم‌ها بدون دست‌زدن به کدِ فراخوان عوض شوند (وارونگی وابستگی).
- **الگوی Strategy**: `LinearRegression` بین دو حل‌کننده انتخاب می‌کند،
  `CrossValidator` متریک دلخواه می‌پذیرد، `Pipeline` هر پیش‌پردازشگری به
  هر مدلی می‌چسباند.
- **الگوی Prototype**: `CrossValidator` مدلی که به آن می‌دهی را clone می‌کند —
  هر مرحله از صفر آموزش می‌بیند.
- **زود و بلند شکست بخور**: آرگومان نامعتبر → `InvalidArgumentException`؛
  پیش‌بینی قبل از آموزش → `RuntimeException` با پیامی که می‌گوید چه کنی.
- **قطعیت در صورت تمایل**: هرجا تصادف وجود دارد (جنگل‌ها، K-Means، شبکه عصبی)،
  `seed` بده تا نتایج تکرارپذیر شوند.
- **کد را بخوان، الگوریتم را یاد بگیر**: docblock‌ها همان مستندات‌اند —
  اول زبان ساده، بعد فرمول، و همیشه «چرا».

## مجوز

MIT — فایل [LICENSE](LICENSE) را ببینید.
