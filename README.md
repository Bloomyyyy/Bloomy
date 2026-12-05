# Bloomy: розпізнавання квітів по фото

Класифікація 102 видів квітів (Oxford 102 Flowers) згортковими нейронними мережами та вебзастосунок на Gradio.

## Запуск застосунку

    pip install -r requirements.txt
    python app.py

Відкрийте http://127.0.0.1:7860. За замовчуванням використовується `checkpoints/efficientnet_b0.pt`.
Інша модель і поріг «Не впевнений»: `python app.py checkpoints/convnext_tiny.pt --threshold 0.4`.
Назви видів показуються українською з англійською в дужках (`names_uk.py`).

## Навчання (GPU T4 у Colab, зокрема через розширення Colab для VS Code)

Завантажте на сервер `model.py`, `data.py`, `train.py`, `requirements.txt` і виконайте в ноутбуці:

    !pip install -r requirements.txt
    !python train.py --arch efficientnet_b0

Архітектури: `efficientnet_b0`, `mobilenet_v3_large`, `resnet50`, `convnext_tiny`, `simple_cnn` (запускали з `--epochs 100`).
Дані завантажуються самі. Заберіть `checkpoints/` і `results.csv` до відключення сервера.

Експерименти (кожен зберігає окремий чекпойнт, напр. `checkpoints/efficientnet_b0-none-frozen.pt`,
і додає рядок у `results.csv` разом із точністю на валідації):

    !python train.py --arch efficientnet_b0 --aug none       # без аугментації
    !python train.py --arch efficientnet_b0 --freeze         # заморожена основа, вчиться лише голова
    !python train.py --arch efficientnet_b0 --aug strong     # посилена аугментація
    !python train.py --arch efficientnet_b0 --split resplit  # більше даних: 5728 фото в train замість 1020

`--split resplit` об'єднує всі 8189 фото й ділить кожен вид 70/10/20 (train/val/test). Тестова частина
інша, тож ці метрики не можна напряму порівнювати з таблицею нижче.

## Аналіз (працює й на CPU)

    python evaluate.py checkpoints/efficientnet_b0.pt             # test: метрики, точність по видах, матриця плутанини
    python evaluate.py checkpoints/*.pt --split val               # порівняння моделей за валідацією
    python threshold.py checkpoints/efficientnet_b0.pt --ood photos/other   # поріг «Не впевнений»
    python inspect_photos.py checkpoints/efficientnet_b0.pt photos/closeup photos/other   # топ-3 і Grad-CAM

Результати зберігаються в `reports/`. Для `threshold.py` і `inspect_photos.py` покладіть власні фото в папки
(`photos/closeup` для квітів крупним планом, `photos/other` для фото без квітів, як-от кіт чи чашка).

## Що зроблено

- Конвеєр навчання й оцінювання, 5 архітектур (30 епох, проста CNN: 100).
- Застосунок: топ-3 види та «Не впевнений», якщо ймовірність нижча за 50%.

| Модель | Top-1 | Top-5 | Macro F1 | Розмір, МБ | CPU, мс |
|---|---|---|---|---|---|
| ConvNeXt-Tiny | 94,7% | 98,9% | 0,944 | 111,7 | 115,3 |
| ResNet-50 | 91,5% | 97,4% | 0,909 | 95,2 | 147,8 |
| EfficientNet-B0 | 90,3% | 97,0% | 0,903 | 16,9 | 51,8 |
| MobileNetV3-Large | 89,5% | 96,9% | 0,891 | 17,5 | 20,3 |
| Проста CNN (з нуля) | 41,6% | 68,4% | 0,390 | 1,7 | 40,9 |

Метрики пораховано на тестовій частині набору, по одному запуску на модель. Час виміряно на CPU сервера Colab.

## Відомі проблеми

- `rose` на тесті: 80,8% (122 з 151), 15-те місце з кінця серед 102 видів; найчастіше плутається з cyclamen (16 разів).
  Найслабший вид: petunia, 48,3% (36 разів як hibiscus). Див. `python evaluate.py checkpoints/efficientnet_b0.pt`.
- Через label smoothing ймовірності невисокі: поріг 0,5 відкидає 93% помилок на валідації,
  але й 19% правильних відповідей (`threshold.py`, лише валідація, без сторонніх фото).

- Фото гілок троянд на білому фоні розпізнаються погано: EfficientNet-B0 помилилася на двох (garden phlox 24%, cape flower 13%).
  На другому з них пізніший запуск дав rose, але лише 20%.
  Припущення (не перевірене): такі фото сильно відрізняються від навчальних.

## Що доробити

- [x] Перевірити точність класу `rose` на тестовому наборі (див. «Відомі проблеми»).
- [ ] Перевірити фото крупним планом і сторонні фото (кіт, чашка): зібрати фото й запустити `inspect_photos.py`.
- [ ] Підібрати поріг «Не впевнений» на валідаційних і сторонніх фото: запустити `threshold.py --ood` зі сторонніми фото.
- [ ] Довчити на більшій кількості даних і з посиленою аугментацією: запустити `--split resplit`, `--aug strong` на GPU.
- [ ] Порівняти моделі за валідацією та обрати модель для застосунку: `evaluate.py checkpoints/*.pt --split val`
      (потрібні всі чекпойнти; EfficientNet-B0 на валідації: 92,9%).
- [ ] Експерименти: з аугментацією і без, заморожена основа проти повного донавчання: запустити `--aug none`, `--freeze` на GPU.
- [x] Матриця плутанини та Grad-CAM (`evaluate.py`, `inspect_photos.py`).
- [x] Українські назви видів.
- [x] Зафіксувати версії бібліотек (`requirements.txt`).
- [ ] Звіт і презентація.

## Моделі

У репозиторії лише `efficientnet_b0.pt`. Інші ваги зберігаються окремо (ConvNeXt більший за ліміт GitHub 100 МБ).
