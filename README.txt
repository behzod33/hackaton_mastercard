ПОВЕДЕНЧЕСКАЯ СЕГМЕНТАЦИЯ ДЕРЖАТЕЛЕЙ КАРТ — кейс Mastercard, DECENTRATHON 3.0
==========================================================================

Кратко
------
11.5 млн транзакций 2 000 карт (2023-01-01 — 2024-12-31) -> 46 поведенческих метрик на карту
-> 28 признаков модели -> log1p + z-score + PCA (16 компонент, 90.8% дисперсии)
-> иерархическая кластеризация Ward, k = 10 -> 10 именованных сегментов.
Стабильность проверяется консенсусным ансамблем (K-Means + Ward + GMM на 60 бутстрэпах),
по нему же для каждой карты считается уверенность сегмента (segment_confidence).

Состав решения
--------------
notebooks/segmentation.ipynb          Jupyter Notebook: весь пайплайн с комментариями, промежуточными
                                      результатами и графиками (уже исполнен, выводы сохранены)
notebooks/segmentation.py             тот же код в виде скрипта (из него собирается ноутбук)
presentation/Mastercard_Decentrathon_segmentation.pdf   презентация (16 слайдов)
presentation/Mastercard_Decentrathon_segmentation.pptx  редактируемая версия презентации
presentation/make_presentation.py     сборка PPTX из результатов ноутбука
outputs/segmentation_results.parquet  РЕЗУЛЬТАТ: card_id, segment_id, segment_name, segment_description,
                                      segment_confidence, churn_status, low_history
outputs/data_dictionary.xlsx          DATA DICTIONARY: листы input_fields (поля датасета),
                                      behavioral_metrics (метрики: тип, формула, в модели, трансформация),
                                      segments (описания и рекомендации)
outputs/card_features.parquet         все метрики по каждой карте + сегмент
outputs/segment_summary.csv           абсолютные и относительные показатели сегментов
outputs/segment_recommendations.csv   описание и рекомендации банку по сегментам
outputs/model_comparison.csv          метрики K-Means / Ward / GMM / Spectral / HDBSCAN для k = 4..12
outputs/model_stability.csv           стабильность (ARI на бутстрэпах 80%)
outputs/data_quality_checks.csv       найденные проблемы качества данных и их обработка
outputs/run_metadata.json             ключевые числа прогона (используются в презентации)
outputs/figures/*.png                 все графики

Как воспроизвести
-----------------
Требования: Python 3.9+, около 16 ГБ RAM (пиковое потребление около 9 ГБ), время прогона около 2 минут.

1. Положить DECENTRATHON_3.0.parquet в корень проекта (рядом с этим файлом).
2. Установить зависимости:
       pip install -r requirements.txt
3. Запустить ноутбук (из папки notebooks, пути в коде относительные):
       cd notebooks
       jupyter nbconvert --to notebook --execute --inplace segmentation.ipynb
   или как обычный скрипт:
       cd notebooks
       python segmentation.py
   Результаты появятся в outputs/.
4. (Опционально) пересобрать презентацию из корня проекта:
       python presentation/make_presentation.py
   Экспорт в PDF: открыть PPTX в PowerPoint -> «Сохранить как PDF»
   (или: soffice --headless --convert-to pdf presentation/Mastercard_Decentrathon_segmentation.pptx).

Воспроизводимость: RANDOM_STATE = 42 во всех стохастических шагах (PCA, K-Means, GMM, t-SNE, бутстрэп).
Финальная модель Ward детерминирована, названия сегментов присваиваются правилами на медианных
профилях кластеров, поэтому от нумерации кластеров они не зависят.

Сегменты
--------
 1  Универсалы                   587 карт  29.4%   оборот 36.9%
 2  Офлайн-шопперы               358       17.9%          32.7%
 3  Цифровые P2P-активные        326       16.3%          19.1%
 4  Плательщики услуг            201       10.1%           8.3%
 5  Пассивные зарплатники        168        8.4%           0.2%
 6  Любители наличных             98        4.9%           0.6%
 7  Онлайн-шопперы                84        4.2%           1.0%
 8  Молодёжь / P2P-микроплатежи   69        3.5%           0.3%
 9  Новички                       65        3.2%           0.3%
10  Путешественники               44        2.2%           0.6%

Примечания
----------
- 15 карт с историей меньше 30 транзакций не участвуют в обучении. Сегмент им назначается по
  ближайшему центроиду (low_history = True, segment_confidence пустой).
- churn_status: «активен» — последняя операция не позднее 30 дней до 01.01.2025,
  «риск оттока» — 31–90 дней, «ушёл» — больше 90 дней.
- Суммы обрезаются по 99.9-му перцентилю внутри своего типа операции (11 464 транзакции).
  Исходная сумма используется только в признаке big_purchase_share.

Данные: большие датасеты не хранятся в git — откуда скачать, см. DATASETS.md
