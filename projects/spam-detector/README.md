# Project 2 - Spam Detector

**[English](#english)** | **[فارسی](#فارسی)**

A text classification pipeline: messages from CSV, text -> word-count
vectors (bag of words), Multinomial Naive Bayes, and the metrics spam
filters actually live by: precision and recall.

---

## English

### What you will learn

- **Feature engineering**: models cannot read words, so we turn each
  message into counts over a vocabulary built from *training data only*
  (the same "fit on train, apply to test" discipline as scalers)
- The classic spam-filter algorithm: `MultinomialNaiveBayes`
- Why accuracy is not enough, and how to read precision / recall
- Printing a confusion matrix to see exactly *what kind* of mistakes
  the filter makes

### The data

`data/messages.csv` - 40 short messages labeled `spam` / `ham`.
Spam messages are full of `buy`, `cheap`, `win`, `prize`, `pills`;
ham messages talk about `meeting`, `report`, `project`, `team`.

### Run it

```bash
php detect.php                            # train + evaluation report

php detect.php "win a free prize now"     # judge a specific message
php detect.php "the meeting is tomorrow"  # judge another one
```

### Sample output

```
Loaded 40 messages (20 spam, 20 ham).
Vocabulary built from training messages: 62 words.

--- Evaluation on unseen messages ---
Accuracy : 100%
Spam precision : 1.00  (of flagged, how many really spam)
Spam recall    : 1.00  (of true spam, how much we caught)

"win a free prize now"
  -> spam (96.4% spam probability)
```

### Why precision AND recall?

- **Precision** answers: "when my filter shouts SPAM, how often is it
  right?" Low precision = real emails land in the junk folder.
- **Recall** answers: "of all the spam out there, how much do I catch?"
  Low recall = spam slips into the inbox.

Which one hurts more depends on the product - that is a business
decision, not a math one. The report shows both so you can decide.

---

## فارسی

**تشخیص‌دهنده اسپم** — یک خط لوله‌ی کامل دسته‌بندی متن: پیام‌ها از CSV،
تبدیل متن به بردار شمارش کلمات (Bag of Words)، الگوریتم کلاسیک
Multinomial Naive Bayes، و متریک‌هایی که فیلترهای اسپم واقعاً با آن‌ها
سنجیده می‌شوند: Precision و Recall.

**چیزهایی که یاد می‌گیرید:**

- **مهندسی ویژگی**: مدل کلمه نمی‌فهمد؛ هر پیام را به شمارش‌هایی روی یک
  واژگان تبدیل می‌کنیم — واژگانی که فقط از داده‌ی آموزش ساخته شده
  (همان نظمِ «fit روی آموزش، اعمال روی تست»)
- الگوریتم فیلتر اسپم کلاسیک: `MultinomialNaiveBayes`
- چرا «دقت» به‌تنهایی کافی نیست و چگونه Precision/Recall را بخوانیم
- چاپ ماتریس آشفتگی برای دیدن اینکه فیلتر دقیقاً «چه نوعی» اشتباه می‌کند

**اجرا:**

```bash
php detect.php                           # آموزش + گزارش ارزیابی
php detect.php "win a free prize now"    # قضاوت درباره یک پیام مشخص
```

**چرا هم Precision و هم Recall؟**

- **Precision**: وقتی فیلتر داد می‌زند «اسپم!»، چند‌درصد واقعاً اسپم است؟
  کم بودنش یعنی ایمیل‌های واقعی به پوشه‌ی هرزنامه می‌روند.
- **Recall**: از کل اسپم‌های موجود، چند درصد را می‌گیریم؟ کم بودنش یعنی
  اسپم‌ها به صندوق ورودی نفوذ می‌کنند.

کدام بدتر است، به محصولتان بستگی دارد — تصمیم کسب‌وکاری است، نه ریاضی.
گزارش هر دو را نشان می‌دهد تا شما تصمیم بگیرید.
