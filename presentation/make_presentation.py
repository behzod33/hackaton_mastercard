"""Сборка презентации (PPTX) из результатов ноутбука notebooks/segmentation.ipynb.

Запуск из корня проекта:  python presentation/make_presentation.py
Экспорт в PDF (Windows + PowerPoint):  см. PROJECT_GUIDE.md
"""
import json
import os

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'outputs')
FIG = os.path.join(OUT, 'figures')
PPTX_PATH = os.path.join(ROOT, 'presentation', 'Mastercard_Decentrathon_segmentation.pptx')

RED, ORANGE, YELLOW = RGBColor(0xEB, 0x00, 0x1B), RGBColor(0xFF, 0x5F, 0x00), RGBColor(0xF7, 0x9E, 0x1B)
DARK, GREY, LIGHT, WHITE = RGBColor(0x1A, 0x1F, 0x36), RGBColor(0x5F, 0x63, 0x73), RGBColor(0xF4, 0xF4, 0xF6), RGBColor(0xFF, 0xFF, 0xFF)
FONT = 'Segoe UI'

meta = json.load(open(os.path.join(OUT, 'run_metadata.json'), encoding='utf-8'))
summary = pd.read_csv(os.path.join(OUT, 'segment_summary.csv'), index_col=0, encoding='utf-8-sig').sort_values('segment_id')
reco = pd.read_csv(os.path.join(OUT, 'segment_recommendations.csv'), index_col=0, encoding='utf-8-sig')
dq = pd.read_csv(os.path.join(OUT, 'data_quality_checks.csv'), encoding='utf-8-sig')
cmp_df = pd.read_csv(os.path.join(OUT, 'model_comparison.csv'))
stab = pd.read_csv(os.path.join(OUT, 'model_stability.csv'))

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = prs.slide_width, prs.slide_height
slide_no = [0]


def text(slide, x, y, w, h, s, size=14, bold=False, color=DARK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = s if isinstance(s, list) else [s]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, FONT
    return tb


def bullets(slide, x, y, w, h, items, size=14, color=DARK, space=6):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        head, _, rest = it.partition('|')
        r = p.add_run()
        r.text = '•  ' + head
        r.font.size, r.font.color.rgb, r.font.name = Pt(size), color, FONT
        r.font.bold = bool(rest)
        if rest:
            r2 = p.add_run()
            r2.text = ' ' + rest
            r2.font.size, r2.font.color.rgb, r2.font.name = Pt(size), color, FONT
    return tb


def rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, x, y, w, h)
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
    s.shadow.inherit = False
    return s


def new_slide(title, subtitle=None):
    slide_no[0] += 1
    s = prs.slides.add_slide(BLANK)
    rect(s, 0, 0, Inches(0.18), H, RED)
    rect(s, Inches(0.18), 0, Inches(0.08), H, ORANGE)
    text(s, Inches(0.6), Inches(0.3), Inches(11.5), Inches(0.7), title, size=28, bold=True)
    if subtitle:
        text(s, Inches(0.6), Inches(0.95), Inches(12), Inches(0.5), subtitle, size=14, color=GREY)
    text(s, Inches(12.3), Inches(7.0), Inches(0.8), Inches(0.35), str(slide_no[0]), size=11, color=GREY, align=PP_ALIGN.RIGHT)
    text(s, Inches(0.6), Inches(7.0), Inches(8), Inches(0.35), 'DECENTRATHON 3.0 · Поведенческая сегментация держателей карт', size=10, color=GREY)
    return s


def picture(slide, name, x, y, w=None, h=None):
    return slide.shapes.add_picture(os.path.join(FIG, name), x, y, width=w, height=h)


def table(slide, x, y, w, h, df, col_w=None, size=11, header_fill=DARK):
    rows, cols = df.shape[0] + 1, df.shape[1]
    t = slide.shapes.add_table(rows, cols, x, y, w, h).table
    for j, c in enumerate(df.columns):
        cell = t.cell(0, j)
        cell.text = str(c)
        cell.fill.solid(); cell.fill.fore_color.rgb = header_fill
    for i, row in enumerate(df.itertuples(index=False), start=1):
        for j, v in enumerate(row):
            cell = t.cell(i, j)
            cell.text = str(v)
            cell.fill.solid(); cell.fill.fore_color.rgb = LIGHT if i % 2 else WHITE
    for i in range(rows):
        for j in range(cols):
            for p in t.cell(i, j).text_frame.paragraphs:
                for r in p.runs:
                    r.font.size, r.font.name = Pt(size), FONT
                    r.font.color.rgb = WHITE if i == 0 else DARK
                    r.font.bold = i == 0
            t.cell(i, j).margin_top = t.cell(i, j).margin_bottom = Inches(0.03)
    if col_w:
        for j, cw in enumerate(col_w):
            t.columns[j].width = Inches(cw)
    return t


def kpi(slide, x, y, value, label, color=RED, w=Inches(2.35)):
    rect(slide, x, y, w, Inches(1.25), LIGHT)
    rect(slide, x, y, Inches(0.07), Inches(1.25), color)
    text(slide, x + Inches(0.2), y + Inches(0.1), w - Inches(0.3), Inches(0.6), value, size=26, bold=True, color=color)
    text(slide, x + Inches(0.2), y + Inches(0.72), w - Inches(0.3), Inches(0.5), label, size=11, color=GREY)


# ---------------------------------------------------------------- 1. Титул
s = prs.slides.add_slide(BLANK); slide_no[0] += 1
rect(s, 0, 0, W, H, DARK)
c1 = rect(s, Inches(9.2), Inches(1.6), Inches(3.2), Inches(3.2), RED, shape=MSO_SHAPE.OVAL)
c2 = rect(s, Inches(10.9), Inches(1.6), Inches(3.2), Inches(3.2), YELLOW, shape=MSO_SHAPE.OVAL)
c2.fill.fore_color.rgb = YELLOW
text(s, Inches(0.8), Inches(1.6), Inches(8.5), Inches(0.5), 'КЕЙС MASTERCARD · DECENTRATHON 3.0', size=16, bold=True, color=YELLOW)
text(s, Inches(0.8), Inches(2.2), Inches(8.3), Inches(2.0), 'Поведенческая сегментация держателей карт', size=44, bold=True, color=WHITE)
text(s, Inches(0.8), Inches(5.0), Inches(8.3), Inches(1.2),
     f'{meta["n_segments"]} сегментов из {meta["n_transactions"] / 1e6:.1f} млн транзакций {meta["n_cards"]:,} клиентов '
     f'· иерархическая кластеризация Ward + консенсусный ансамбль'.replace(',', ' '), size=18, color=RGBColor(0xC8, 0xCB, 0xD6))

# ---------------------------------------------------------------- 2. Задача и данные
s = new_slide('Задача и данные', 'Разделить клиентов на сегменты по поведению с картой — без учителя, с понятной бизнес-интерпретацией')
kpi(s, Inches(0.6), Inches(1.6), f'{meta["n_transactions"] / 1e6:.1f} млн', 'транзакций')
kpi(s, Inches(3.1), Inches(1.6), f'{meta["n_cards"]:,}'.replace(',', ' '), 'карт (клиентов)', ORANGE)
kpi(s, Inches(5.6), Inches(1.6), '24 мес.', f'{meta["period"][0]} — {meta["period"][1]}', YELLOW)
kpi(s, Inches(8.1), Inches(1.6), f'{meta["n_merchants"]}', 'мерчантов, 12 категорий MCC', GREY)
kpi(s, Inches(10.6), Inches(1.6), '11 стран', 'зарубежные операции в 10 валютах', DARK)
text(s, Inches(0.6), Inches(3.2), Inches(5.9), Inches(0.4), 'Подход', size=16, bold=True)
bullets(s, Inches(0.6), Inches(3.7), Inches(5.9), Inches(3.2), [
    'Метрики поведения считаются на уровне карты и нормируются на срок её жизни: карты выпускались равномерно все 2 года.',
    'Модель без учителя сравнивается с 4 альтернативами по силуэту, Davies-Bouldin, Calinski-Harabasz и стабильности.',
    'Названия сегментам даются по правилам на профилях, поэтому повторный запуск даст те же названия.',
], size=14)
picture(s, '01_eda_overview.png', Inches(6.7), Inches(3.3), w=Inches(6.2))

# ---------------------------------------------------------------- 3. Качество данных
s = new_slide('Качество данных: что нашли и как обработали', 'В датасете есть намеренные «ошибки», мы проверили их систематически')
d = dq.copy(); d.columns = ['Проверка', 'Найдено', 'Обработка']
table(s, Inches(0.6), Inches(1.6), Inches(12.1), Inches(4.4), d, col_w=[4.2, 1.4, 6.5], size=12)
text(s, Inches(0.6), Inches(6.2), Inches(12), Inches(0.7),
     'Пропуски merchant_id / MCC / pos_entry_mode / wallet_type структурные: у ATM, P2P и SALARY нет мерчанта, у BILL и P2P нет POS-режима. '
     'Это не ошибки, а признак типа операции.', size=12, color=GREY)

# ---------------------------------------------------------------- 4. Метрики
s = new_slide(f'{meta["n_features_total"]} поведенческих метрик в 7 блоках',
              f'В модель идут {meta["n_features_model"]} из них. Остальные описывают профиль: отток, срок жизни, тренд')
blocks = pd.DataFrame([
    ('Активность (RF)', 'транзакций/мес, доля активных дней, recency, срок жизни', 'вовлечённость, риск оттока'),
    ('Деньги (M)', 'траты/мес, медианный и средний чек, вариативность чека, доля крупных покупок', 'ценность клиента, доходность'),
    ('Каналы', 'доли POS / ECOM / BILL / ATM / P2P, доля наличных в оттоке по сумме', 'как клиент пользуется картой'),
    ('Доходы', 'зарплата/мес, входящие P2P/мес, приток/отток, флаг зарплаты', 'зарплатный клиент, финансовая модель'),
    ('Платёжные технологии', 'доли contactless / QR / chip / swipe, доля Apple/Google/Samsung Pay', 'цифровизация, готовность к новым продуктам'),
    ('Категории MCC', 'доли трат в 12 категориях, энтропия корзины, число мерчантов', 'интересы и образ жизни'),
    ('География и время', 'доля зарубежных операций, число стран, ночные и выходные операции', 'путешествия, образ жизни'),
], columns=['Блок', 'Метрики', 'Бизнес-смысл'])
table(s, Inches(0.6), Inches(1.6), Inches(12.1), Inches(3.6), blocks, col_w=[2.4, 6.4, 3.3], size=12)
bullets(s, Inches(0.6), Inches(5.45), Inches(12.1), Inches(1.5), [
    'Нормировка на срок жизни карты:| «в месяц» вместо абсолютных сумм, иначе старые карты выглядели бы «богаче».',
    'Доли считаются по количеству операций, а не по сумме:| одна покупка на 30 млн ₸ не должна менять сегмент. Суммы обрезаются по P99.9 внутри своего типа операции.',
    'Исключены:| почти константы (ночные и выходные операции, CV < 0.25) и дубли (pos_chip/swipe в сумме с другими режимами дают 1; avg_ticket неустойчив, вместо него median_ticket).',
], size=12, space=4)

# ---------------------------------------------------------------- 5. Подготовка
s = new_slide('Подготовка признаков', 'Признаки → log1p → z-score → PCA')
bullets(s, Inches(0.6), Inches(1.6), Inches(5.6), Inches(5), [
    'log1p|для денежных и счётных признаков с тяжёлым хвостом: траты, чек, зарплата, P2P, число мерчантов и стран.',
    'StandardScaler|приводит все признаки к одной шкале, чтобы суммы в тенге не перевешивали доли.',
    f'PCA до 90% дисперсии|оставляет {meta["n_pca"]} компонент ({meta["pca_var"]:.1%}): убирает коллинеарность (|r| до 0.9 между каналом и технологией) и шум.',
    f'Обучение на {meta["n_train"]} картах с ≥ 30 транзакциями.|{meta["n_cards"] - meta["n_train"]} карт с короткой историей получают сегмент по ближайшему центроиду с флагом low_history.',
    'random_state = 42|зафиксирован во всех стохастических шагах; Ward детерминирован сам по себе.',
], size=14, space=10)
picture(s, '03_pca.png', Inches(6.5), Inches(1.7), w=Inches(6.4))
picture(s, '02_feature_corr.png', Inches(8.3), Inches(4.4), h=Inches(2.5))

# ---------------------------------------------------------------- 6. Сравнение моделей
s = new_slide('Выбор модели: 5 алгоритмов, k = 4…12', 'Силуэт ↑, Davies-Bouldin ↓, Calinski-Harabasz ↑ на 16 PCA-компонентах')
picture(s, '04_model_comparison.png', Inches(0.5), Inches(1.5), w=Inches(12.3))
st10 = stab[stab.k == 10].set_index('model').ari_mean
hdb = cmp_df[cmp_df.model == 'HDBSCAN']
models = pd.DataFrame([
    ('K-Means', 'минимизирует дисперсию, сферические кластеры', f'стабилен (ARI {st10["K-Means"]:.2f})', 'при k=10 смешивает «Молодёжь» и «Новичков», дробит ядро'),
    ('Ward ✔', 'иерархия: объединяет кластеры с минимальным ростом дисперсии', 'детерминирован, дендрограмма, чётко выделяет ниши', f'ARI {st10["Ward"]:.2f}: нестабилен только на границе 3 крупных сегментов'),
    ('GMM', 'смесь гауссиан, мягкие вероятности', 'эллиптические кластеры', f'хуже по всем метрикам при k ≥ 8, ARI {st10["GMM"]:.2f}'),
    ('Spectral', 'кластеризация kNN-графа', 'невыпуклые формы', '50–70% карт в одном кластере'),
    ('HDBSCAN', 'плотностная, k находит сама', 'высокий силуэт', f'{hdb.noise_share.min():.0%}–{hdb.noise_share.max():.0%} карт уходят в шум, без сегмента'),
], columns=['Модель', 'Как работает', 'Плюсы', 'Минусы на наших данных'])
table(s, Inches(0.6), Inches(4.85), Inches(12.1), Inches(2.0), models, col_w=[1.3, 3.8, 3.2, 3.8], size=11)

# ---------------------------------------------------------------- 7. Ward и k
fs = meta['final_scores']
s = new_slide('Финальная модель: Ward, k = 10', 'Метрики выходят на плато при k = 8…11, внутри плато k выбираем по иерархии дендрограммы')
picture(s, '05_dendrogram.png', Inches(0.5), Inches(1.5), w=Inches(7.6))
bullets(s, Inches(8.4), Inches(1.55), Inches(4.6), Inches(3.4), [
    'k = 8:| «Молодёжь» сливается с «Универсалами».',
    'k = 9:| сливаются «Пассивные» и «Любители наличных», а им нужны разные стратегии (активация vs перевод в безнал).',
    'k = 10:| у каждого сегмента своё бизнес-действие ✔',
    'k = 11–12:| от «Универсалов» откалываются подгруппы, которым не нужна отдельная продуктовая стратегия.',
], size=13, space=8)
kpi(s, Inches(0.6), Inches(4.4), f'{fs["silhouette"]:.2f}', 'силуэт (на уровне K-Means)', RED, w=Inches(2.3))
kpi(s, Inches(3.05), Inches(4.4), f'{fs["davies_bouldin"]:.2f}', 'Davies-Bouldin', ORANGE, w=Inches(2.3))
kpi(s, Inches(5.5), Inches(4.4), f'{meta["ari_consensus"]:.2f}', 'ARI с консенсусным ансамблем', YELLOW, w=Inches(2.3))
kpi(s, Inches(7.95), Inches(4.4), f'{meta["confidence_median"]:.2f}', 'медианная уверенность сегмента', DARK, w=Inches(2.3))
kpi(s, Inches(10.4), Inches(4.4), '0%', 'карт без сегмента (vs HDBSCAN)', GREY, w=Inches(2.3))
text(s, Inches(0.6), Inches(5.9), Inches(12.2), Inches(1.0),
     'Консенсусный ансамбль: 60 бутстрэпов по 80% карт, на каждом K-Means, Ward или GMM со случайным k от 6 до 14. Матрица совместной встречаемости '
     'показывает, насколько надёжно каждая карта попадает в свой сегмент (поле segment_confidence). Ниши устойчивы на 0.84–1.0, '
     'неопределённость сосредоточена на границе трёх крупных сегментов, которые плавно переходят друг в друга.', size=12, color=GREY)

# ---------------------------------------------------------------- 8. Карта
s = new_slide('10 сегментов на карте клиентов', 't-SNE проекция: ниши образуют изолированные «острова», три крупных сегмента плавно переходят друг в друга')
picture(s, '09_tsne_map.png', Inches(0.6), Inches(1.45), h=Inches(5.5))
bullets(s, Inches(8.4), Inches(1.7), Inches(4.6), Inches(5), [
    'Чёткие ниши:| плательщики услуг, любители наличных, онлайн-шопперы, пассивные, молодёжь, новички и путешественники.',
    'Ядро базы:| универсалы, офлайн-шопперы и цифровые P2P-активные. Это континуум «офлайн ↔ онлайн/P2P».',
    'Плательщики услуг:| внутри сегмента видны несколько «островов». Это кандидаты в подсегменты, если понадобится детализация.',
], size=13, space=10)

# ---------------------------------------------------------------- 9. Размеры
s = new_slide('Размеры сегментов', 'Абсолютные и относительные показатели: доля в базе и доля в обороте трат')
pic = picture(s, '06_segment_sizes.png', Inches(0.5), Inches(1.4), h=Inches(2.95))
pic.left = int((W - pic.width) / 2)
sz = summary[['segment_id', 'карт', '% базы', '% оборота (траты)', 'траты в мес., млн KZT (медиана)', 'транзакций в мес. (медиана)', 'зарплата в мес., тыс. KZT', 'неактивны >30 дн., %']].copy()
sz.insert(0, 'сегмент', sz.index)
sz.columns = ['Сегмент', '#', 'Карт', '% базы', '% оборота', 'Траты/мес, млн ₸', 'Транз./мес', 'Зарплата, тыс. ₸', 'Неактивны >30 дн.']
for c in ['% базы', '% оборота', 'Неактивны >30 дн.']:
    sz[c] = sz[c].map(lambda v: f'{v:.1f}%')
sz['Траты/мес, млн ₸'] = sz['Траты/мес, млн ₸'].map(lambda v: f'{v:.2f}')
sz['Транз./мес'] = sz['Транз./мес'].map(lambda v: f'{v:.0f}')
sz['Зарплата, тыс. ₸'] = sz['Зарплата, тыс. ₸'].map(lambda v: f'{v:.0f}')
table(s, Inches(0.6), Inches(4.45), Inches(12.1), Inches(2.4), sz, col_w=[2.9, 0.5, 0.8, 1.1, 1.2, 1.6, 1.2, 1.5, 1.3], size=9)

# ---------------------------------------------------------------- 10. Профили
s = new_slide('Поведенческие профили сегментов', 'z-оценка медианы сегмента относительно всей базы: красный — выше среднего, синий — ниже')
picture(s, '07_profile_heatmap.png', Inches(0.6), Inches(1.45), w=Inches(12.1))

# ---------------------------------------------------------------- 11–12. Карточки сегментов
TAGS = {
    'Универсалы': 'ядро базы', 'Офлайн-шопперы': 'максимальный оборот', 'Цифровые P2P-активные': 'онлайн + P2P',
    'Плательщики услуг': 'карта = «платёжка»', 'Пассивные зарплатники': 'потенциал активации', 'Любители наличных': 'потенциал безнала',
    'Онлайн-шопперы': 'e-commerce', 'Молодёжь / P2P-микроплатежи': 'будущие универсалы', 'Новички': 'онбординг 90 дней',
    'Путешественники': 'премиум / travel',
}
COLORS = [RGBColor(0x1F, 0x77, 0xB4), RGBColor(0xFF, 0x7F, 0x0E), RGBColor(0x2C, 0xA0, 0x2C), RGBColor(0xD6, 0x27, 0x28),
          RGBColor(0x94, 0x67, 0xBD), RGBColor(0x8C, 0x56, 0x4B), RGBColor(0xE3, 0x77, 0xC2), RGBColor(0x7F, 0x7F, 0x7F),
          RGBColor(0xBC, 0xBD, 0x22), RGBColor(0x17, 0xBE, 0xCF)]
names = list(summary.index)
for part, chunk in enumerate([names[:5], names[5:]]):
    s = new_slide(f'Портреты сегментов ({part + 1}/2)', 'Описание, ключевые цифры и рекомендация банку')
    cw = Inches(2.42)
    for i, n in enumerate(chunk):
        x = Inches(0.6) + i * (cw + Inches(0.06))
        row, r = summary.loc[n], reco.loc[n]
        col = COLORS[int(row.segment_id) - 1]
        rect(s, x, Inches(1.5), cw, Inches(5.35), LIGHT)
        rect(s, x, Inches(1.5), cw, Inches(0.12), col)
        text(s, x + Inches(0.12), Inches(1.68), cw - Inches(0.2), Inches(0.75), f'{int(row.segment_id)}. {n}', size=15, bold=True)
        text(s, x + Inches(0.12), Inches(2.4), cw - Inches(0.2), Inches(0.3), TAGS.get(n, ''), size=11, bold=True, color=col)
        text(s, x + Inches(0.12), Inches(2.72), cw - Inches(0.2), Inches(0.5), f'{int(row["карт"])} карт · {row["% базы"]:.1f}%', size=16, bold=True, color=RED)
        text(s, x + Inches(0.12), Inches(3.12), cw - Inches(0.2), Inches(0.3), f'{row["% оборота (траты)"]:.1f}% оборота трат', size=11, color=GREY)
        text(s, x + Inches(0.12), Inches(3.5), cw - Inches(0.2), Inches(1.7), r['описание'], size=10.5)
        text(s, x + Inches(0.12), Inches(5.1), cw - Inches(0.2), Inches(0.3), 'Что делать банку', size=10.5, bold=True, color=col)
        text(s, x + Inches(0.12), Inches(5.38), cw - Inches(0.2), Inches(1.45), r['рекомендация'], size=10)

# ---------------------------------------------------------------- 13. Каналы и категории
s = new_slide('Как сегменты пользуются картой', 'Структура операций и индекс категорий трат (> 1: категория популярнее, чем в среднем по базе)')
picture(s, '08_channel_mix.png', Inches(0.5), Inches(1.5), w=Inches(6.3))
picture(s, '10_category_index.png', Inches(6.9), Inches(1.6), w=Inches(6.0))
bullets(s, Inches(6.9), Inches(4.3), Inches(6.0), Inches(2.6), [
    'Сегменты различаются прежде всего каналом|(POS, ECOM, ATM, P2P, BILL) и уровнем активности, а не категориями MCC.',
    'Плательщики услуг|почти не тратят в других категориях: их траты — это коммунальные платежи.',
    'Любители наличных и пассивные|снимают 50–90% оттока в банкомате, поэтому банк не видит их трат.',
], size=12, space=6)

# ---------------------------------------------------------------- 14. Отток и динамика
s = new_slide('Инсайты: отток и динамика', 'Доля карт без операций > 30 дней на 31.12.2024 и тренд трат за последние 3 месяца')
picture(s, '11_churn_growth.png', Inches(0.5), Inches(1.5), w=Inches(12.3))
picture(s, '12_monthly_turnover.png', Inches(0.5), Inches(5.35), h=Inches(1.6))
bullets(s, Inches(5.5), Inches(5.4), Inches(7.4), Inches(1.6), [
    'В зрелых сегментах 12–17% карт «засыпают».|Нужен триггер оттока: 30 дней без операций → удерживающее предложение.',
    'У путешественников «засыпает» лишь около 5% карт:| это самый лояльный премиальный сегмент.',
    'Рост оборота банка обеспечивают|универсалы, офлайн-шопперы и цифровые P2P-активные.',
], size=12, space=4)

# ---------------------------------------------------------------- 15. Рекомендации
top3 = summary.loc[names[:3]]
s = new_slide('Что это даёт банку', 'Сегменты → конкретные продуктовые действия')
kpi(s, Inches(0.6), Inches(1.55), f'{top3["% базы"].sum():.0f}% → {top3["% оборота (траты)"].sum():.0f}%', 'ядро: доля карт → доля оборота', RED, w=Inches(3.0))
pas = summary.loc[['Пассивные зарплатники', 'Любители наличных']]
kpi(s, Inches(3.75), Inches(1.55), f'{int(pas["карт"].sum())} карт', 'получают зарплату, но почти не платят картой', ORANGE, w=Inches(3.0))
kpi(s, Inches(6.9), Inches(1.55), f'{summary.loc["Офлайн-шопперы", "% базы"]:.0f}% → {summary.loc["Офлайн-шопперы", "% оборота (траты)"]:.0f}%', 'офлайн-шопперы: карты → оборот', YELLOW, w=Inches(3.0))
kpi(s, Inches(10.05), Inches(1.55), f'{int(summary.loc["Путешественники", "карт"])} карт', 'премиальная ниша с самой высокой зарплатой', DARK, w=Inches(2.65))
bullets(s, Inches(0.6), Inches(3.1), Inches(12.1), Inches(3.8), [
    'Удерживать ядро:| кешбэк-подписка для универсалов, кобренды с ритейлом и QR-акции для офлайн-шопперов, бизнес-карта и эквайринг для цифровых P2P-активных (вероятно, ИП и самозанятые).',
    'Активировать спящий потенциал:| пассивные зарплатники и любители наличных получают зарплату на карту, но тратят наличными. Бонус за первые безналичные покупки, кешбэк на QR, Apple/Google Pay в один клик дадут прямой рост interchange-дохода.',
    'Кросс-продажи:| плательщикам услуг предложить автоплатежи с кешбэком и welcome-кешбэк на покупки, онлайн-шопперам — BNPL и виртуальные карты.',
    'Растить будущих клиентов:| молодёжная карта без комиссий для сегмента «Молодёжь», 90-дневный онбординг для новичков (перевод зарплаты, подключение кошелька).',
    'Премиум:| travel-карта с мультивалютой, милями и бесплатным снятием за рубежом для путешественников.',
    'Мониторинг:| ежемесячный пересчёт сегментов, отслеживание переходов между ними (пассивный → универсал как KPI активации) и триггер оттока через 30 дней без операций.',
], size=13, space=7)

# ---------------------------------------------------------------- 16. Воспроизводимость
s = new_slide('Воспроизводимость и состав решения')
bullets(s, Inches(0.6), Inches(1.4), Inches(6.2), Inches(5.5), [
    'notebooks/segmentation.ipynb|весь пайплайн с комментариями, промежуточными результатами и графиками.',
    'outputs/segmentation_results.parquet|card_id, сегмент, описание, уверенность, статус активности.',
    'outputs/data_dictionary.xlsx|входные поля, все метрики (тип, формула), справочник сегментов.',
    'outputs/card_features.parquet|все метрики по картам.',
    'outputs/*.csv|сводка сегментов, сравнение и стабильность моделей, проверки качества данных.',
    'README.md, PROJECT_GUIDE.md + requirements.txt|инструкция запуска и версии библиотек.',
], size=13, space=8)
bullets(s, Inches(7.1), Inches(1.4), Inches(5.8), Inches(5.5), [
    'Запуск:|pip install -r requirements.txt, затем jupyter nbconvert --execute notebooks/segmentation.ipynb.',
    'Время:|около 2 минут на 11.5 млн транзакций, пик памяти около 9 ГБ (нужно ≥ 16 ГБ RAM).',
    'Детерминизм:|RANDOM_STATE = 42 во всех стохастических шагах; Ward и правила именования детерминированы.',
    'Масштабирование:|признаки считаются группировками pandas, на продовых объёмах переносятся в SQL/Spark. Новые карты получают сегмент по ближайшему центроиду без переобучения.',
], size=13, space=8)

prs.save(PPTX_PATH)
print('Сохранено:', PPTX_PATH, '| слайдов:', len(prs.slides))
