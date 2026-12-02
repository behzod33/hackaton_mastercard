# %% [markdown]
# # Поведенческая сегментация держателей карт
# **Кейс Mastercard · DECENTRATHON 3.0**
#
# Задача: на основе транзакций по картам построить модель машинного обучения без учителя,
# которая разделит клиентов на сегменты по их поведенческим характеристикам.
#
# **Структура ноутбука**
# 1. Загрузка данных и проверка качества (намеренные «ошибки» в датасете)
# 2. Очистка данных
# 3. Поведенческие метрики (feature engineering) — по одной строке на карту
# 4. Подготовка признаков для модели: отбор, трансформации, PCA
# 5. Сравнение алгоритмов (K-Means, Ward, GMM, Spectral, HDBSCAN) и выбор числа сегментов
# 6. Финальная модель: иерархическая кластеризация Ward + проверка стабильности консенсусным ансамблем
# 7. Профили и названия сегментов, абсолютные и относительные показатели
# 8. Инсайты: отток, динамика, рекомендации для банка
# 9. Экспорт результатов (parquet с сегментами, Data Dictionary)
#
# Все случайные процессы зафиксированы через `RANDOM_STATE = 42`.

# %%
import os, json, time, warnings
import numpy as np
import pandas as pd
import fastparquet as fp
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, SpectralClustering, HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestCentroid
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', 60)
pd.set_option('display.width', 220)
pd.set_option('display.float_format', lambda x: f'{x:,.3f}')

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

DATA_PATH = os.path.join('..', 'DECENTRATHON_3.0.parquet')
OUT_DIR = os.path.join('..', 'outputs')
FIG_DIR = os.path.join(OUT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# единый стиль графиков
sns.set_theme(style='whitegrid', font_scale=1.0)
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 160, 'savefig.bbox': 'tight',
                     'axes.titleweight': 'bold', 'axes.spines.top': False, 'axes.spines.right': False})
MC_RED, MC_ORANGE, MC_YELLOW, MC_DARK = '#EB001B', '#FF5F00', '#F79E1B', '#1A1F36'

def savefig(name):
    plt.savefig(os.path.join(FIG_DIR, f'{name}.png'))

# %% [markdown]
# ## 1. Загрузка данных и проверка качества

# %%
t0 = time.time()
pf = fp.ParquetFile(DATA_PATH)
df = pf.to_pandas(columns=[c for c in pf.columns if c != '__index_level_0__'])
print(f'Загружено {len(df):,} транзакций за {time.time() - t0:.1f} с; колонок: {df.shape[1]}')
print(f'Карт: {df.card_id.nunique():,} | Мерчантов: {df.merchant_id.nunique():,} | '
      f'Период: {df.transaction_timestamp.min():%Y-%m-%d} — {df.transaction_timestamp.max():%Y-%m-%d}')
df.head(3).T

# %%
# Доля пропусков по полям — большинство пропусков структурные (см. ниже)
na = df.isna().mean().sort_values(ascending=False)
na[na > 0].to_frame('доля пропусков')

# %%
# Пропуски объясняются типом операции: у ATM/P2P/SALARY нет мерчанта, у BILL/P2P/ATM нет POS-режима
pd.crosstab(df.transaction_type, [df.merchant_id.isna().rename('нет merchant_id')])

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
m = df.groupby(df.transaction_timestamp.dt.to_period('M')).size()
axes[0].bar(m.index.astype(str), m.values / 1e3, color=MC_ORANGE)
axes[0].set_title('Транзакций в месяц, тыс.'); axes[0].tick_params(axis='x', rotation=90, labelsize=7)
tt = df.transaction_type.value_counts(normalize=True)
axes[1].barh(tt.index[::-1], tt.values[::-1], color=MC_RED)
axes[1].xaxis.set_major_formatter(mtick.PercentFormatter(1)); axes[1].set_title('Структура по типу операции')
axes[2].hist(np.log10(df.transaction_amount_kzt), bins=80, color=MC_YELLOW)
axes[2].set_title('Сумма транзакции, log10(KZT)'); axes[2].set_xlabel('log10(сумма)')
plt.tight_layout(); savefig('01_eda_overview'); plt.show()

# %% [markdown]
# ### Обнаруженные проблемы качества данных
# Организаторы предупредили, что в датасете есть намеренные «ошибки». Проверяем систематически.

# %%
issues = []

# 1) Один merchant_id привязан к нескольким MCC и городам
mm = df.dropna(subset=['merchant_id']).groupby('merchant_id').agg(n_mcc=('merchant_mcc', 'nunique'),
                                                                  n_city=('merchant_city', 'nunique'))
issues.append(('merchant_id с >1 MCC', int((mm.n_mcc > 1).sum()), 'используем mcc_category транзакции, а не мерчанта'))
issues.append(('merchant_id с >1 городом', int((mm.n_city > 1).sum()), 'город мерчанта не используем как признак локации клиента'))

# 2) Экстремальные суммы (до десятков млн KZT при медиане ~6 тыс.)
q999 = df.groupby('transaction_type').transaction_amount_kzt.transform(lambda s: s.quantile(0.999))
n_out = int((df.transaction_amount_kzt > q999).sum())
issues.append(('суммы > 99.9 перцентиля своего типа', n_out, 'винзоризация (cap) по типу операции'))

# 3) Иностранная валюта, но город мерчанта — казахстанский
kz_cities = {'Almaty', 'Astana', 'Shymkent', 'Karaganda', 'Aktobe'}
foreign_kz = df[(df.acquirer_country_iso != 'KAZ') & df.merchant_city.isin(kz_cities)]
issues.append(('зарубежная транзакция с городом РК', len(foreign_kz), 'страну берём из acquirer_country_iso'))

# 4) Курс конвертации: проверяем, что original_amount согласован с суммой в тенге
fx = df[df.transaction_currency != 'KZT'].assign(rate=lambda d: d.transaction_amount_kzt / d.original_amount)
fx_dev = fx.groupby('transaction_currency').rate.transform(lambda r: (r / r.median() - 1).abs())
issues.append(('отклонение курса > 5% от медианы валюты', int((fx_dev > 0.05).sum()), 'сумму берём в KZT'))

# 5) Транзакции после окончания срока действия карты
exp = pd.to_datetime(df.expiry_date, format='%m/%y') + pd.offsets.MonthEnd(0)
issues.append(('транзакции после expiry_date', int((df.transaction_timestamp > exp + pd.Timedelta(days=1)).sum()), '—'))

# 6) Карты с очень короткой историей
n_per_card = df.groupby('card_id').size()
issues.append(('карт с < 30 транзакциями', int((n_per_card < 30).sum()), 'не участвуют в обучении, сегмент назначается по ближайшему центроиду'))

# 7) Дубли
issues.append(('дубли transaction_id', int(df.transaction_id.duplicated().sum()), '—'))
issues.append(('дубли (карта, время, сумма)', int(df.duplicated(['card_id', 'transaction_timestamp', 'transaction_amount_kzt']).sum()), '—'))

dq = pd.DataFrame(issues, columns=['проверка', 'найдено', 'как обрабатываем'])
dq

# %% [markdown]
# ## 2. Очистка данных
# * Суммы винзоризируются по 99.9-му перцентилю **внутри своего типа операции** — единичная покупка на 30 млн KZT
#   не должна определять сегмент клиента. Исходная сумма сохраняется для признака «крупные покупки».
# * Пропуски `merchant_id / mcc / pos_entry_mode / wallet_type` — структурные, заполняются категорией `NA`/`Plastic`.
# * `transaction_id` больше не нужен — удаляем для экономии памяти.

# %%
df['amount'] = np.minimum(df.transaction_amount_kzt, q999)        # винзоризированная сумма
df['is_outlier_amount'] = df.transaction_amount_kzt > q999
df['pos_entry_mode'] = df.pos_entry_mode.fillna('NA')
df['wallet_type'] = df.wallet_type.fillna('Plastic')
df.drop(columns=['transaction_id'], inplace=True)

ts = df.transaction_timestamp
df['date'] = ts.dt.normalize()
df['hour'] = ts.dt.hour
df['dow'] = ts.dt.dayofweek
df['month'] = ts.dt.to_period('M')

SPEND_TYPES = ['POS', 'ECOM', 'BILL_PAYMENT']          # расходные операции по карте
df['is_spend'] = df.transaction_type.isin(SPEND_TYPES)
REF_DATE = df.transaction_timestamp.max().normalize() + pd.Timedelta(days=1)
print('Дата отсчёта для recency:', REF_DATE.date(), '| выбросов заменено:', int(df.is_outlier_amount.sum()))

# %% [markdown]
# ## 3. Поведенческие метрики
# Каждая карта описывается набором метрик, сгруппированных в 7 блоков. Ключевой принцип — **нормировка на срок жизни карты**:
# карты выпускались равномерно в течение двух лет, поэтому абсолютные суммы и количества несравнимы между клиентами.
#
# | Блок | Метрики | Бизнес-смысл |
# |---|---|---|
# | Активность (Recency/Frequency) | транзакций в месяц, доля активных дней, дней с последней операции, срок жизни | вовлечённость, риск оттока |
# | Деньги (Monetary) | траты в месяц, медианный и средний чек, вариативность чека, доля крупных покупок | ценность клиента, доходность |
# | Каналы | доли POS / ECOM / BILL / ATM / P2P, доля наличных в оттоке | как клиент пользуется картой |
# | Доходы | зарплата в месяц, входящие P2P, отношение притока к оттоку | зарплатный ли клиент, финансовая модель |
# | Платёжные технологии | доли contactless / QR / chip / swipe, доля цифровых кошельков | цифровизация, готовность к новым продуктам |
# | Категории (MCC) | доли трат в 12 категориях, энтропия корзины, число мерчантов | интересы, образ жизни |
# | География и время | доля зарубежных операций, число стран, ночные и выходные операции | путешествия, образ жизни |

# %%
g = df.groupby('card_id')
F = pd.DataFrame(index=g.size().index)

# --- Активность
first, last = g.transaction_timestamp.min(), g.transaction_timestamp.max()
F['n_txn'] = g.size()
F['lifetime_days'] = (last.dt.normalize() - first.dt.normalize()).dt.days + 1
F['active_months'] = (F.lifetime_days / 30.44).clip(lower=1)
F['recency_days'] = (REF_DATE - last).dt.days
F['txn_per_month'] = F.n_txn / F.active_months
F['active_days_share'] = g.date.nunique() / F.lifetime_days

# --- Деньги (на винзоризированных суммах)
sp = df[df.is_spend]
gs = sp.groupby('card_id')
F['spend_per_month'] = gs.amount.sum().reindex(F.index, fill_value=0) / F.active_months
F['avg_ticket'] = gs.amount.mean().reindex(F.index)
F['median_ticket'] = gs.amount.median().reindex(F.index)
F['ticket_cv'] = (gs.amount.std() / gs.amount.mean()).reindex(F.index)
p99 = sp.transaction_amount_kzt.quantile(0.99)
F['big_purchase_share'] = (sp.transaction_amount_kzt > p99).groupby(sp.card_id).mean().reindex(F.index, fill_value=0)

# --- Каналы (доли по количеству)
type_share = pd.crosstab(df.card_id, df.transaction_type, normalize='index')
for t in ['POS', 'ECOM', 'BILL_PAYMENT', 'ATM_WITHDRAWAL']:
    F[f'share_{t}'] = type_share.get(t, 0)
F['share_P2P'] = type_share.get('P2P_IN', 0) + type_share.get('P2P_OUT', 0)
amt_t = df.pivot_table(index='card_id', columns='transaction_type', values='amount', aggfunc='sum', fill_value=0)
outflow = amt_t[['POS', 'ECOM', 'BILL_PAYMENT', 'ATM_WITHDRAWAL', 'P2P_OUT']].sum(axis=1)
F['cash_share_amt'] = amt_t.ATM_WITHDRAWAL / outflow
F['p2p_out_share_amt'] = amt_t.P2P_OUT / outflow

# --- Доходы
F['salary_per_month'] = amt_t.SALARY / F.active_months
F['has_salary'] = (amt_t.SALARY > 0).astype(int)
F['p2p_in_per_month'] = amt_t.P2P_IN / F.active_months
F['inflow_outflow_ratio'] = (amt_t.SALARY + amt_t.P2P_IN) / outflow

# --- Платёжные технологии
# знаменатель — все траты карты (POS+ECOM+BILL): у карт с малым числом покупок доли внутри POS были бы шумными
pm = pd.crosstab(sp.card_id, sp.pos_entry_mode, normalize='index')
for mode in ['Contactless', 'QR_Code', 'Chip', 'Swipe']:
    F[f'pos_{mode.lower()}_share'] = pm.get(mode, 0).reindex(F.index, fill_value=0)
F['wallet_share'] = sp.wallet_type.isin(['Apple Pay', 'Google Pay', 'Samsung Pay']).groupby(sp.card_id).mean()

# --- Категории (доли по количеству трат: устойчивы к редким крупным чекам).
# Знаменатель — все траты; «Utilities & Bill Payments» не берём в модель: дублирует share_BILL_PAYMENT
CATS = sorted(c for c in df.mcc_category.unique() if c != 'Unknown')
cat_share = pd.crosstab(sp.card_id, sp.mcc_category, normalize='index').reindex(columns=CATS, fill_value=0)
cat_cols = {c: 'cat_' + c.lower().replace(' & ', '_').replace(', ', '_').replace(' ', '_')
                .replace('(', '').replace(')', '') for c in CATS}
F = F.join(cat_share.rename(columns=cat_cols))
p = cat_share.values
F['category_entropy'] = pd.Series(-(np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0)).sum(axis=1), index=cat_share.index)
F['n_merchants'] = gs.merchant_id.nunique().reindex(F.index, fill_value=0)

# --- География и время
F['foreign_share'] = (df.acquirer_country_iso != 'KAZ').groupby(df.card_id).mean()
F['n_countries'] = g.acquirer_country_iso.nunique()
F['night_share'] = (df.hour < 6).groupby(df.card_id).mean()
F['weekend_share'] = (df.dow >= 5).groupby(df.card_id).mean()

# --- Тренд: траты последних 3 мес. жизни карты к предыдущим 3 мес. (для профилей, не для модели)
sp_m = sp.groupby(['card_id', 'month']).amount.sum().unstack(fill_value=0)
def growth(row):
    v = row.values
    nz = np.flatnonzero(v)
    if len(nz) < 6: return np.nan
    v = v[nz[0]:nz[-1] + 1]
    prev, last3 = v[-6:-3].sum(), v[-3:].sum()
    return last3 / prev - 1 if prev > 0 else np.nan
F['spend_growth_3m'] = sp_m.apply(growth, axis=1).reindex(F.index)

F = F.fillna({c: 0 for c in F.columns if c != 'spend_growth_3m'})
print('Матрица признаков:', F.shape)
F.describe().T[['mean', '50%', 'min', 'max']]

# %% [markdown]
# ## 4. Подготовка признаков для модели
# Не все метрики идут в модель:
# * **почти константные** признаки (низкий коэффициент вариации) не разделяют клиентов, но добавляют шум в расстояния;
# * **дублирующие** признаки (линейно зависимые или описывающие одно и то же) искусственно увеличивают вес
#   одного поведенческого аспекта. Пары с |r| ≈ 0.9 (`share_ECOM`–`wallet_share`, `share_ATM_WITHDRAWAL`–`cash_share_amt`)
#   оставлены осознанно: они описывают разные аспекты (канал vs технология, частота vs сумма), а остаточную
#   коллинеарность снимает PCA;
# * служебные признаки (`n_txn`, `lifetime_days`, `recency_days`, `spend_growth_3m`) используются для профилирования и анализа оттока,
#   а не для сегментации: сегмент должен описывать *как* клиент платит, а не *сколько дней* он с банком.

# %%
cv = (F.std() / F.mean().abs()).sort_values()
print('Признаки с наименьшей вариативностью (CV):')
print(cv.head(6).round(3).to_string())

# %%
MODEL_FEATURES = [
    # активность и деньги
    'txn_per_month', 'n_merchants', 'median_ticket', 'big_purchase_share',
    # каналы
    'share_POS', 'share_ECOM', 'share_BILL_PAYMENT', 'share_ATM_WITHDRAWAL', 'share_P2P', 'cash_share_amt',
    # доходы
    'salary_per_month', 'p2p_in_per_month',
    # платёжные технологии
    'pos_contactless_share', 'pos_qr_code_share', 'wallet_share',
    # категории (без коммунальных — дублируют share_BILL_PAYMENT)
    *[cat_cols[c] for c in CATS if c != 'Utilities & Bill Payments'],
    # география
    'foreign_share', 'n_countries',
]
LOG_FEATURES = ['txn_per_month', 'n_merchants', 'median_ticket', 'salary_per_month', 'p2p_in_per_month', 'n_countries']
EXCLUDED = {'night_share': 'почти константа (CV≈0.14) — не разделяет клиентов',
            'weekend_share': 'почти константа (CV≈0.09) — не разделяет клиентов',
            'spend_per_month': 'дублирует txn_per_month × чек',
            'avg_ticket': 'неустойчив к выбросам, используем median_ticket',
            'pos_chip_share / pos_swipe_share': 'дополняют contactless/QR до 1 (линейная зависимость)',
            'category_entropy': 'производная от долей категорий',
            'cat_utilities_bill_payments': 'дублирует share_BILL_PAYMENT',
            'inflow_outflow_ratio, p2p_out_share_amt': 'дублируют доходные и P2P признаки'}
print(f'В модель идут {len(MODEL_FEATURES)} признаков')

corr = F[MODEL_FEATURES].corr()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).abs().stack().sort_values(ascending=False)
print('Максимальные корреляции между признаками модели:'); print(upper.head(5).round(2).to_string())

fig, ax = plt.subplots(figsize=(13, 10.5))
sns.heatmap(corr, cmap='RdBu_r', center=0, vmin=-1, vmax=1, ax=ax, cbar_kws={'shrink': .6})
ax.set_title('Корреляции признаков модели'); plt.tight_layout(); savefig('02_feature_corr'); plt.show()

# %% [markdown]
# **Трансформации:**
# 1. `log1p` для денежных и счётных признаков с тяжёлым правым хвостом;
# 2. стандартизация (z-score) — все признаки в одной шкале;
# 3. PCA до 90% объяснённой дисперсии — убирает остаточную коллинеарность и шум, ускоряет кластеризацию.
#
# Обучаем модель на картах с историей ≥ 30 транзакций, остальным сегмент назначается по ближайшему центроиду.

# %%
MIN_TXN = 30
train_mask = F.n_txn >= MIN_TXN
X = F[MODEL_FEATURES].copy()
X[LOG_FEATURES] = np.log1p(X[LOG_FEATURES])
scaler = StandardScaler().fit(X[train_mask])
Xs = scaler.transform(X)

pca_full = PCA(random_state=RANDOM_STATE).fit(Xs[train_mask])
cum = np.cumsum(pca_full.explained_variance_ratio_)
N_COMP = int(np.searchsorted(cum, 0.90) + 1)
pca = PCA(n_components=N_COMP, random_state=RANDOM_STATE).fit(Xs[train_mask])
Z_all = pca.transform(Xs)
Z = Z_all[train_mask.values]
print(f'Карт в обучении: {len(Z)} из {len(F)}; компонент PCA: {N_COMP} (объяснено {cum[N_COMP - 1]:.1%} дисперсии)')

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.bar(range(1, len(cum) + 1), pca_full.explained_variance_ratio_, color=MC_YELLOW, label='доля компоненты')
ax.plot(range(1, len(cum) + 1), cum, color=MC_RED, marker='o', ms=3, label='накопленная')
ax.axhline(0.9, ls='--', c='grey'); ax.axvline(N_COMP, ls='--', c='grey')
ax.set_xlabel('компонента'); ax.set_title('PCA: объяснённая дисперсия'); ax.legend()
plt.tight_layout(); savefig('03_pca'); plt.show()

# %% [markdown]
# ## 5. Сравнение алгоритмов и выбор числа сегментов
# K-Means организаторы уже использовали и просили выйти за его рамки. Сравниваем пять семейств алгоритмов:
#
# | Алгоритм | Как работает | Плюсы | Минусы |
# |---|---|---|---|
# | **K-Means** | минимизирует внутрикластерную дисперсию, сферические кластеры | быстрый, простой | чувствителен к инициализации, плохо ловит малые и вытянутые группы |
# | **Ward (иерархическая)** | снизу вверх объединяет кластеры с минимальным приростом дисперсии | детерминирован, дендрограмма показывает иерархию сегментов и подсегментов, хорошо выделяет малые «нишевые» группы | O(n²) по памяти — ок для 2 000 карт |
# | **GMM** | смесь гауссиан, мягкие вероятности принадлежности | эллиптические кластеры, вероятность сегмента | много параметров (full cov), нестабилен в 16D |
# | **Spectral** | кластеризация графа k-ближайших соседей | ловит невыпуклые формы | на наших данных собирает 50–70% карт в один кластер |
# | **HDBSCAN** | плотностная, сама определяет число кластеров | находит плотные «ядра», выделяет шум | 14–47% карт уходят в «шум» — неприемлемо для бизнеса, где сегмент нужен каждому клиенту |
#
# Метрики качества: **Silhouette** (↑, разделимость), **Davies-Bouldin** (↓, компактность/разделённость), **Calinski-Harabasz** (↑).

# %%
def scores(Z, labels):
    m = labels >= 0
    return dict(silhouette=silhouette_score(Z[m], labels[m]), davies_bouldin=davies_bouldin_score(Z[m], labels[m]),
                calinski_harabasz=calinski_harabasz_score(Z[m], labels[m]), noise_share=1 - m.mean(),
                n_clusters=len(set(labels[m])), min_size=np.bincount(labels[m]).min())

rows = []
K_RANGE = range(4, 13)
for k in K_RANGE:
    models = {
        'K-Means': KMeans(k, n_init=20, random_state=RANDOM_STATE),
        'Ward': AgglomerativeClustering(k, linkage='ward'),
        'GMM': GaussianMixture(k, covariance_type='full', n_init=3, random_state=RANDOM_STATE),
        'Spectral': SpectralClustering(k, affinity='nearest_neighbors', n_neighbors=15, random_state=RANDOM_STATE),
    }
    for name, model in models.items():
        rows.append(dict(model=name, k=k, **scores(Z, model.fit_predict(Z))))
for mcs in [15, 25, 40]:
    lab = HDBSCAN(min_cluster_size=mcs, min_samples=10).fit_predict(Z)
    rows.append(dict(model='HDBSCAN', k=len(set(lab[lab >= 0])), param=f'min_cluster_size={mcs}', **scores(Z, lab)))
cmp_df = pd.DataFrame(rows)
cmp_df[cmp_df.model == 'HDBSCAN']

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
pal = {'K-Means': '#8C8C8C', 'Ward': MC_RED, 'GMM': MC_YELLOW, 'Spectral': '#5B8DEF'}
for metric, ax in zip(['silhouette', 'davies_bouldin', 'calinski_harabasz'], axes):
    for name, d in cmp_df[cmp_df.model != 'HDBSCAN'].groupby('model'):
        ax.plot(d.k, d[metric], marker='o', label=name, color=pal[name], lw=2.5 if name == 'Ward' else 1.5)
    ax.set_title(metric + (' ↑' if metric != 'davies_bouldin' else ' ↓')); ax.set_xlabel('число сегментов k')
axes[0].legend()
plt.tight_layout(); savefig('04_model_comparison'); plt.show()

# %% [markdown]
# **Стабильность.** Хорошая сегментация должна воспроизводиться на подвыборках.
# 20 раз берём случайные 80% карт, переобучаем модель и сравниваем метки с моделью на полных данных (Adjusted Rand Index).

# %%
def stability(make_model, Z, k, n_iter=20, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    base = make_model(k, 0).fit_predict(Z)
    out = []
    for i in range(n_iter):
        idx = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
        out.append(adjusted_rand_score(base[idx], make_model(k, i + 1).fit_predict(Z[idx])))
    return np.mean(out), np.std(out)

makers = {
    'K-Means': lambda k, s: KMeans(k, n_init=20, random_state=s),
    'Ward': lambda k, s: AgglomerativeClustering(k, linkage='ward'),
    'GMM': lambda k, s: GaussianMixture(k, covariance_type='full', n_init=3, random_state=s),
}
stab_rows = [dict(model=n, k=k, ari_mean=m, ari_std=s)
             for n, f in makers.items() for k in [6, 8, 10, 12] for m, s in [stability(f, Z, k)]]
stab = pd.DataFrame(stab_rows)
stab.pivot(index='k', columns='model', values='ari_mean')

# %% [markdown]
# ### Выбор модели и числа сегментов
# **Что говорят метрики.** На наших данных нет «идеально разделённых» кластеров: есть большое ядро клиентов
# со смешанным поведением и несколько чётких нишевых групп. Поэтому силуэт у всех методов умеренный (0.15–0.23),
# и выбор делается по совокупности метрик, стабильности и интерпретируемости.
# * **GMM** при k ≥ 8 хуже по всем трём метрикам и наименее стабилен; **Spectral** собирает 50–70% карт в один кластер;
#   **HDBSCAN** даёт высокий силуэт только потому, что 14–47% «неудобных» карт отправляет в шум.
# * **K-Means и Ward** близки по силуэту и DB. K-Means стабильнее на подвыборках (ARI ≈ 0.82 против ≈ 0.59),
#   но неустойчивость Ward сосредоточена на границе трёх крупных сегментов (Универсалы / Офлайн / Цифровые),
#   которые образуют континуум; все нишевые сегменты Ward воспроизводятся с медианной уверенностью 0.84–1.0 (см. раздел 7).
# * **Почему Ward, а не K-Means.** При k = 10 K-Means смешивает «Молодёжь» с «Новичками» в один кластер и режет «Универсалов»
#   на три куска без бизнес-смысла; Ward выделяет каждую нишу отдельно. Кроме того, Ward детерминирован
#   (результат не зависит от random seed) и даёт дендрограмму — естественную иерархию «сегмент → подсегмент».
#
# **Почему k = 10.** Для Ward метрики выходят на плато при k = 8…11 (силуэт 0.19–0.20, DB 1.73–1.83).
# Внутри плато выбираем по иерархии дендрограммы:
# * k = 8 → «Молодёжь» вливается в «Универсалов»; k = 9 → сливаются «Пассивные зарплатники» и «Любители наличных»
#   (принципиально разные продуктовые стратегии: активация vs перевод в безнал);
# * k = 11 → от «Универсалов» откалывается подгруппа из 75 карт, k = 12 — ещё одна, без самостоятельной продуктовой стратегии.
# Итого k = 10 — максимальная детализация, при которой каждый сегмент требует своего бизнес-действия.

# %%
ward_cmp = cmp_df[(cmp_df.model == 'Ward')].set_index('k')[['silhouette', 'davies_bouldin', 'calinski_harabasz', 'min_size']]
ward_cmp

# %%
N_SEGMENTS = 10
lk = linkage(Z, method='ward')
fig, ax = plt.subplots(figsize=(14, 4.5))
dendrogram(lk, truncate_mode='lastp', p=30, color_threshold=lk[-(N_SEGMENTS - 1), 2], ax=ax,
           above_threshold_color='grey', leaf_font_size=8)
ax.axhline(lk[-(N_SEGMENTS - 1), 2], ls='--', c=MC_RED)
ax.set_title(f'Дендрограмма Ward: срез на {N_SEGMENTS} сегментов'); ax.set_ylabel('расстояние Ward')
plt.tight_layout(); savefig('05_dendrogram'); plt.show()

# %% [markdown]
# ## 6. Финальная модель
# **Иерархическая агломеративная кластеризация (Ward linkage)** на 16 PCA-компонентах, k = 10.
#
# Дополнительно строим **консенсусный ансамбль**: 60 бутстрэп-подвыборок (80% карт), на каждой — K-Means, Ward или GMM
# со случайным k ∈ [6, 14]. Матрица совместной встречаемости показывает, как часто две карты оказываются в одном кластере.
# Из неё получаем:
# * согласованность финальной модели с ансамблем (ARI);
# * **уверенность сегмента для каждой карты** — средняя частота совместной встречаемости карты с остальными членами её сегмента.

# %%
final_model = AgglomerativeClustering(n_clusters=N_SEGMENTS, linkage='ward')
labels_train = final_model.fit_predict(Z)

# карты с короткой историей -> ближайший центроид сегмента в пространстве PCA
nc = NearestCentroid().fit(Z, labels_train)
labels_all = pd.Series(nc.predict(Z_all), index=F.index)
labels_all[train_mask] = labels_train
print('Размеры кластеров:', np.bincount(labels_all).tolist())
print(scores(Z, labels_train))

# %%
def consensus_matrix(Z, n_boot=60, k_range=(6, 14), seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    n = len(Z); co = np.zeros((n, n)); cnt = np.zeros((n, n))
    for b in range(n_boot):
        idx = rng.choice(n, int(0.8 * n), replace=False)
        k = int(rng.integers(k_range[0], k_range[1] + 1))
        algo = b % 3
        if algo == 0:   lab = KMeans(k, n_init=5, random_state=b).fit_predict(Z[idx])
        elif algo == 1: lab = AgglomerativeClustering(k, linkage='ward').fit_predict(Z[idx])
        else:           lab = GaussianMixture(k, covariance_type='full', random_state=b).fit(Z[idx]).predict(Z[idx])
        co[np.ix_(idx, idx)] += lab[:, None] == lab[None, :]
        cnt[np.ix_(idx, idx)] += 1
    return co / np.maximum(cnt, 1)

C = consensus_matrix(Z)
cons_labels = AgglomerativeClustering(N_SEGMENTS, metric='precomputed', linkage='average').fit_predict(1 - C)
print(f'ARI(Ward, консенсусный ансамбль) = {adjusted_rand_score(labels_train, cons_labels):.3f}')

same = labels_train[:, None] == labels_train[None, :]
np.fill_diagonal(same, False)
confidence_train = (C * same).sum(1) / np.maximum(same.sum(1), 1)
confidence = pd.Series(np.nan, index=F.index)
confidence[train_mask] = confidence_train
print('Уверенность сегмента по картам: медиана', round(np.median(confidence_train), 3))

# %% [markdown]
# ## 7. Профили и названия сегментов
# Названия присваиваются **по правилам на медианных профилях** (а не вручную по номеру кластера),
# поэтому повторный запуск даст те же названия, даже если нумерация кластеров изменится.

# %%
PROFILE_COLS = ['txn_per_month', 'spend_per_month', 'median_ticket', 'share_POS', 'share_ECOM', 'share_BILL_PAYMENT',
                'share_ATM_WITHDRAWAL', 'share_P2P', 'cash_share_amt', 'salary_per_month', 'has_salary', 'p2p_in_per_month',
                'pos_qr_code_share', 'pos_contactless_share', 'wallet_share', 'foreign_share', 'n_countries',
                'n_merchants', 'lifetime_days', 'recency_days', 'big_purchase_share']
med = F[PROFILE_COLS].groupby(labels_all).median()

SEGMENTS = {
    'newcomers':   ('Новички',                    'Карта выпущена недавно (медиана жизни < 2 мес.), зарплаты на карту пока нет; поведение ещё формируется.'),
    'bills':       ('Плательщики услуг',          'Картой платят почти только коммунальные и регулярные счета (>80% операций); мало покупок и наличных.'),
    'travelers':   ('Путешественники',            'Операции в 5+ странах, высокая зарплата; много снятий наличных, в т.ч. за рубежом.'),
    'cash':        ('Любители наличных',          'Снятия в банкоматах — основной способ использования карты (~80% операций, ~90% оттока).'),
    'online':      ('Онлайн-шопперы',             'Около 80% операций — e-commerce; почти не пользуются POS, наличными и переводами.'),
    'offline':     ('Офлайн-шопперы',             'Самые частые покупки (≈1 000 в мес.) в POS-терминалах через QR и бесконтакт; максимальный оборот.'),
    'passive':     ('Пассивные зарплатники',      'Зарплата приходит, но картой почти не пользуются (≈20 операций в мес.), снимают зарплату наличными.'),
    'youth':       ('Молодёжь / P2P-микроплатежи', 'Маленький чек (~1 000 KZT), много P2P-переводов и QR, низкие доходы — профиль студентов и молодёжи.'),
    'digital':     ('Цифровые P2P-активные',      'Половина операций — онлайн, активно отправляют и получают P2P (входящие P2P ≫ зарплаты); пользуются картой за рубежом.'),
    'mainstream':  ('Универсалы',                 'Сбалансированное использование всех каналов и категорий, стабильная зарплата — ядро клиентской базы.'),
}

def name_segment(r):
    if r.lifetime_days < 60 and r.has_salary == 0:                      return 'newcomers'
    if r.share_BILL_PAYMENT > 0.5:                                      return 'bills'
    if r.n_countries >= 5 and r.share_ATM_WITHDRAWAL > 0.3:             return 'travelers'
    if r.share_ATM_WITHDRAWAL > 0.6:                                    return 'cash'
    if r.share_ECOM > 0.6:                                              return 'online'
    if r.share_POS > 0.7:                                               return 'offline'
    if r.txn_per_month < 60:                                            return 'passive'
    if r.median_ticket < 2000:                                          return 'youth'
    if r.share_ECOM > 0.3 and r.share_P2P > 0.15:                       return 'digital'
    return 'mainstream'

seg_key = med.apply(name_segment, axis=1)
assert seg_key.is_unique, f'Правила дали неуникальные названия: {seg_key.tolist()}'
ORDER = ['mainstream', 'offline', 'digital', 'bills', 'passive', 'cash', 'online', 'youth', 'newcomers', 'travelers']
seg_id = {k: i + 1 for i, k in enumerate(ORDER)}            # бизнес-нумерация сегментов 1..10

F['segment_key'] = labels_all.map(seg_key)
F['segment_id'] = F.segment_key.map(seg_id)
F['segment_name'] = F.segment_key.map(lambda k: SEGMENTS[k][0])
F['segment_description'] = F.segment_key.map(lambda k: SEGMENTS[k][1])
F['segment_confidence'] = confidence
NAMES = [SEGMENTS[k][0] for k in ORDER]
seg_colors = dict(zip(NAMES, sns.color_palette('tab10', len(NAMES))))
F.segment_name.value_counts()

# %% [markdown]
# ### Абсолютные и относительные показатели сегментов

# %%
F['churn_status'] = pd.cut(F.recency_days, [-1, 30, 90, 10_000], labels=['активен', 'риск оттока (31–90 дн.)', 'ушёл (>90 дн.)'])
total_spend = (F.spend_per_month * F.active_months).sum()
seg = F.groupby('segment_name', observed=True)
summary = pd.DataFrame({
    'segment_id': seg.segment_id.first(),
    'карт': seg.size(),
    '% базы': seg.size() / len(F) * 100,
    '% оборота (траты)': seg.apply(lambda d: (d.spend_per_month * d.active_months).sum()) / total_spend * 100,
    'траты в мес., млн KZT (медиана)': seg.spend_per_month.median() / 1e6,
    'транзакций в мес. (медиана)': seg.txn_per_month.median(),
    'медианный чек, KZT': seg.median_ticket.median(),
    'зарплата в мес., тыс. KZT': seg.salary_per_month.median() / 1e3,
    'доля наличных в оттоке, %': seg.cash_share_amt.median() * 100,
    'доля ECOM, %': seg.share_ECOM.median() * 100,
    'цифровые кошельки, %': seg.wallet_share.median() * 100,
    'зарубежные страны (медиана)': seg.n_countries.median(),
    'неактивны >30 дн., %': seg.recency_days.apply(lambda r: (r > 30).mean() * 100),
    'уверенность сегмента': seg.segment_confidence.median(),
}).sort_values('segment_id')
summary.round(2)

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
s = summary.sort_values('% базы')
colors = [seg_colors[n] for n in s.index]
axes[0].barh(s.index, s['карт'], color=colors)
for i, (n, v) in enumerate(zip(s['карт'], s['% базы'])):
    axes[0].text(n + 5, i, f'{n} ({v:.1f}%)', va='center', fontsize=9)
axes[0].set_title('Размер сегментов: число карт и % базы'); axes[0].set_xlim(0, s['карт'].max() * 1.25)
x = np.arange(len(s)); w = 0.4
axes[1].barh(x - w / 2, s['% базы'], w, label='% карт', color='#BBBBBB')
axes[1].barh(x + w / 2, s['% оборота (траты)'], w, label='% оборота', color=MC_ORANGE)
axes[1].set_yticks(x); axes[1].set_yticklabels(s.index); axes[1].legend(loc='lower right')
axes[1].set_title('Доля в базе vs доля в обороте'); axes[1].xaxis.set_major_formatter(mtick.PercentFormatter(100))
plt.tight_layout(); savefig('06_segment_sizes'); plt.show()

# %%
# Тепловая карта профилей: z-оценки медиан сегментов относительно всей базы
heat_cols = {'txn_per_month': 'транзакций/мес', 'spend_per_month': 'траты/мес', 'median_ticket': 'медианный чек',
             'share_POS': 'доля POS', 'share_ECOM': 'доля ECOM', 'share_BILL_PAYMENT': 'доля счетов',
             'share_ATM_WITHDRAWAL': 'доля ATM', 'share_P2P': 'доля P2P', 'salary_per_month': 'зарплата/мес',
             'p2p_in_per_month': 'входящие P2P/мес', 'pos_qr_code_share': 'доля QR', 'wallet_share': 'цифр. кошельки',
             'n_countries': 'число стран', 'n_merchants': 'число мерчантов', 'lifetime_days': 'срок жизни карты'}
Hraw = F.groupby('segment_name')[list(heat_cols)].median().reindex(NAMES)
Hlog = F[list(heat_cols)].copy()
for c in ['txn_per_month', 'spend_per_month', 'median_ticket', 'salary_per_month', 'p2p_in_per_month', 'n_countries']:
    Hlog[c] = np.log1p(Hlog[c])
Hz = (Hlog.groupby(F.segment_name).median().reindex(NAMES) - Hlog.mean()) / Hlog.std()
fig, ax = plt.subplots(figsize=(15, 6))
sns.heatmap(Hz.rename(columns=heat_cols), cmap='RdBu_r', center=0, vmin=-2.5, vmax=2.5, annot=True, fmt='.1f',
            annot_kws={'size': 8}, ax=ax, cbar_kws={'label': 'z-оценка медианы'})
ax.set_title('Поведенческий профиль сегментов (z-оценка медианы относительно базы)'); ax.set_ylabel('')
plt.tight_layout(); savefig('07_profile_heatmap'); plt.show()

# %%
# Структура операций по сегментам
mix = df.assign(seg=df.card_id.map(F.segment_name)).pipe(lambda d: pd.crosstab(d.seg, d.transaction_type, normalize='index')).reindex(NAMES)
mix = mix[['POS', 'ECOM', 'BILL_PAYMENT', 'ATM_WITHDRAWAL', 'P2P_OUT', 'P2P_IN', 'SALARY']]
fig, ax = plt.subplots(figsize=(13, 5.5))
mix.plot.barh(stacked=True, ax=ax, colormap='tab20c', width=0.8)
ax.invert_yaxis(); ax.xaxis.set_major_formatter(mtick.PercentFormatter(1)); ax.set_ylabel('')
ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left'); ax.set_title('Структура операций по сегментам (по количеству)')
plt.tight_layout(); savefig('08_channel_mix'); plt.show()

# %%
# Карта клиентов: t-SNE проекция PCA-пространства
emb = TSNE(n_components=2, perplexity=40, random_state=RANDOM_STATE, init='pca').fit_transform(Z)
fig, ax = plt.subplots(figsize=(11, 8))
names_train = F.segment_name[train_mask].values
for n in NAMES:
    m = names_train == n
    ax.scatter(emb[m, 0], emb[m, 1], s=9, alpha=.75, color=seg_colors[n], label=f'{n} ({m.sum()})')
ax.legend(markerscale=2.5, fontsize=9, loc='best'); ax.set_xticks([]); ax.set_yticks([])
ax.set_title('Карта клиентов (t-SNE): каждая точка — карта, цвет — сегмент')
plt.tight_layout(); savefig('09_tsne_map'); plt.show()

# %%
# Категории покупок: индекс относительно средней доли по базе (>1 — категория популярнее, чем в среднем)
cat_feature_cols = [cat_cols[c] for c in CATS]
cat_idx = F.groupby('segment_name')[cat_feature_cols].mean().reindex(NAMES) / F[cat_feature_cols].mean()
cat_idx.columns = CATS
fig, ax = plt.subplots(figsize=(15, 5.5))
sns.heatmap(cat_idx, cmap='PuOr_r', center=1, vmin=0, vmax=2, annot=True, fmt='.2f', annot_kws={'size': 8}, ax=ax)
ax.set_title('Индекс категорий покупок относительно базы'); ax.set_ylabel('')
plt.tight_layout(); savefig('10_category_index'); plt.show()

# %% [markdown]
# ## 8. Инсайты и рекомендации для банка

# %%
# Отток и динамика трат по сегментам
churn = pd.crosstab(F.segment_name, F.churn_status, normalize='index').reindex(NAMES) * 100
growth_med = F.groupby('segment_name').spend_growth_3m.median().reindex(NAMES) * 100
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
churn[['риск оттока (31–90 дн.)', 'ушёл (>90 дн.)']].plot.barh(stacked=True, ax=axes[0], color=[MC_YELLOW, MC_RED])
axes[0].invert_yaxis(); axes[0].set_title('Отток: доля карт без операций > 30 дней'); axes[0].set_ylabel('')
axes[0].xaxis.set_major_formatter(mtick.PercentFormatter(100))
axes[1].barh(growth_med.index, growth_med.values, color=[MC_RED if v < 0 else '#2CA02C' for v in growth_med.values])
axes[1].invert_yaxis(); axes[1].axvline(0, c='k', lw=.8)
axes[1].set_title('Динамика трат: последние 3 мес. к предыдущим 3 мес. (медиана)')
axes[1].xaxis.set_major_formatter(mtick.PercentFormatter(100))
plt.tight_layout(); savefig('11_churn_growth'); plt.show()
churn.round(1)

# %%
# Помесячный оборот по сегментам — кто «делает» рост банка
monthly = (df[df.is_spend].assign(seg=lambda d: d.card_id.map(F.segment_name))
           .groupby(['month', 'seg']).amount.sum().unstack().reindex(columns=NAMES) / 1e9)
fig, ax = plt.subplots(figsize=(14, 5))
ax.stackplot(monthly.index.astype(str), monthly.T.values, labels=NAMES, colors=[seg_colors[n] for n in NAMES], alpha=.9)
ax.set_title('Помесячный оборот по сегментам, млрд KZT'); ax.tick_params(axis='x', rotation=90)
ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=9)
plt.tight_layout(); savefig('12_monthly_turnover'); plt.show()

# %%
RECOMMENDATIONS = {
    'Универсалы':                  'Удержание ядра: пакетная подписка (кешбэк в 3 любимых категориях), кредитная карта, депозиты.',
    'Офлайн-шопперы':              'Самый доходный сегмент: повышенный кешбэк у партнёров-ритейлеров, QR-акции, кобренд с продуктовыми сетями.',
    'Цифровые P2P-активные':       'Вероятно, ИП/самозанятые: бизнес-карта, эквайринг по QR, мультивалютный счёт, лимиты на P2P без комиссии.',
    'Плательщики услуг':           'Автоплатежи и кешбэк за ЖКУ; кросс-продажа покупок по карте (сейчас почти 0) — welcome-кешбэк на продукты.',
    'Пассивные зарплатники':       'Активация: бонус за первые 10 безналичных покупок, бесплатный выпуск Apple/Google Pay, push о кешбэке.',
    'Любители наличных':           'Перевод в безнал: кешбэк на QR, снижение лимита бесплатного снятия, кредит наличными по скорингу.',
    'Онлайн-шопперы':              'Кешбэк у маркетплейсов, виртуальные карты, рассрочка/BNPL, страховка покупок онлайн.',
    'Молодёжь / P2P-микроплатежи': 'Молодёжная карта без комиссий, кешбэк на кафе/транспорт, геймификация накоплений — растить будущих «универсалов».',
    'Новички':                     'Onboarding в первые 90 дней: перевод зарплаты, подключение кошелька, welcome-кешбэк — не потерять клиента.',
    'Путешественники':             'Премиальная travel-карта: мультивалюта, бесплатное снятие за рубежом, мили, страховка, lounge.',
}
reco = summary[['segment_id', 'карт', '% базы', '% оборота (траты)']].copy()
reco['описание'] = [SEGMENTS[[k for k in ORDER if SEGMENTS[k][0] == n][0]][1] for n in reco.index]
reco['рекомендация'] = reco.index.map(RECOMMENDATIONS)
reco

# %% [markdown]
# **Ключевые выводы**
# * Универсалы, Офлайн-шопперы и Цифровые P2P-активные — ≈64% карт и ≈89% оборота: приоритет удержания.
#   Офлайн-шопперы особенно ценны: 18% карт дают треть всего оборота.
# * Пассивные зарплатники и Любители наличных получают зарплату, но почти не платят картой — это прямой потенциал
#   роста interchange-дохода через активацию безналичных платежей.
# * Плательщики услуг используют карту как «платёжку» для ЖКУ — у них самый низкий чек по покупкам и потенциал кросс-продаж.
# * Путешественники — малый (≈2%) премиальный сегмент с самой высокой зарплатой: кандидаты на travel-продукты.
# * Новички — окно 90 дней для онбординга; в остальных сегментах 12–17% карт не совершали операций > 30 дней
#   (у Путешественников — лишь ≈5%).

# %% [markdown]
# ## 9. Экспорт результатов

# %%
# 9.1 Результаты сегментации: card_id + сегмент + описание (+ уверенность и статус активности)
result = F.reset_index()[['card_id', 'segment_id', 'segment_name', 'segment_description',
                          'segment_confidence', 'churn_status']].copy()
result['churn_status'] = result.churn_status.astype(str)
result['low_history'] = ~result.card_id.map(train_mask)
result = result.sort_values('card_id').reset_index(drop=True)
fp.write(os.path.join(OUT_DIR, 'segmentation_results.parquet'), result, compression='SNAPPY', write_index=False)

# 9.2 Все поведенческие метрики по картам (для повторного использования)
feat_out = F.drop(columns=['segment_key']).reset_index()
feat_out['churn_status'] = feat_out.churn_status.astype(str)
fp.write(os.path.join(OUT_DIR, 'card_features.parquet'), feat_out, compression='SNAPPY', write_index=False)

# 9.3 Сводка по сегментам и сравнение моделей
summary.round(3).to_csv(os.path.join(OUT_DIR, 'segment_summary.csv'), encoding='utf-8-sig')
reco.to_csv(os.path.join(OUT_DIR, 'segment_recommendations.csv'), encoding='utf-8-sig')
cmp_df.round(4).to_csv(os.path.join(OUT_DIR, 'model_comparison.csv'), index=False)
stab.round(4).to_csv(os.path.join(OUT_DIR, 'model_stability.csv'), index=False)
dq.to_csv(os.path.join(OUT_DIR, 'data_quality_checks.csv'), index=False, encoding='utf-8-sig')
result.head()

# %%
# 9.4 Data Dictionary: входные поля датасета + созданные метрики (название, тип, формула/источник)
input_fields = [
    ('transaction_id', 'string (UUID)', 'Уникальный идентификатор транзакции', 'исходное поле'),
    ('transaction_timestamp', 'datetime', 'Дата и время операции', 'исходное поле'),
    ('card_id', 'int', 'Внутренний идентификатор карты (клиента)', 'исходное поле'),
    ('expiry_date', 'string MM/YY', 'Срок действия карты', 'исходное поле'),
    ('issuer_bank_name', 'string', 'Банк-эмитент (в данных один: My Favorite Bank)', 'исходное поле'),
    ('merchant_id', 'int', 'ID торговой точки; пусто для ATM/P2P/SALARY', 'исходное поле'),
    ('merchant_mcc', 'int', 'MCC-код торговой точки', 'исходное поле'),
    ('mcc_category', 'string', 'Укрупнённая категория MCC (12 категорий + Unknown)', 'исходное поле'),
    ('merchant_city', 'string', 'Город торговой точки', 'исходное поле'),
    ('transaction_type', 'string', 'POS, ECOM, BILL_PAYMENT, ATM_WITHDRAWAL, P2P_OUT, P2P_IN, SALARY', 'исходное поле'),
    ('transaction_amount_kzt', 'float', 'Сумма операции в тенге', 'исходное поле'),
    ('original_amount', 'float', 'Сумма в валюте платежа (только для не-KZT)', 'исходное поле'),
    ('transaction_currency', 'string ISO-4217', 'Валюта платежа', 'исходное поле'),
    ('acquirer_country_iso', 'string ISO-3', 'Страна эквайера', 'исходное поле'),
    ('pos_entry_mode', 'string', 'Chip, Contactless, QR_Code, Swipe, ECOM; пусто для BILL/P2P/SALARY', 'исходное поле'),
    ('wallet_type', 'string', "Apple Pay, Google Pay, Samsung Pay, Bank's QR; пусто — пластик", 'исходное поле'),
]
amt = 'amount = min(transaction_amount_kzt, P99.9 своего transaction_type)'
derived = {
    'n_txn': ('int', 'Число транзакций карты за весь период', 'count(*)'),
    'lifetime_days': ('int', 'Срок жизни карты в данных, дней', 'date(last_txn) - date(first_txn) + 1'),
    'active_months': ('float', 'Срок жизни в месяцах (знаменатель нормировки)', 'max(lifetime_days / 30.44, 1)'),
    'recency_days': ('int', 'Дней с последней операции до 2025-01-01', 'REF_DATE - last_txn'),
    'txn_per_month': ('float', 'Частота: транзакций в месяц', 'n_txn / active_months'),
    'active_days_share': ('float', 'Доля дней с хотя бы одной операцией', 'nunique(date) / lifetime_days'),
    'spend_per_month': ('float', 'Траты (POS+ECOM+BILL) в месяц, KZT', f'sum(amount | spend) / active_months; {amt}'),
    'avg_ticket': ('float', 'Средний чек трат, KZT', 'mean(amount | spend)'),
    'median_ticket': ('float', 'Медианный чек трат, KZT', 'median(amount | spend)'),
    'ticket_cv': ('float', 'Вариативность чека', 'std(amount | spend) / mean(amount | spend)'),
    'big_purchase_share': ('float', 'Доля крупных покупок', 'mean(transaction_amount_kzt > P99 всех трат | spend)'),
    'share_POS': ('float', 'Доля POS-операций', 'count(POS) / n_txn'),
    'share_ECOM': ('float', 'Доля e-commerce', 'count(ECOM) / n_txn'),
    'share_BILL_PAYMENT': ('float', 'Доля оплат счетов', 'count(BILL_PAYMENT) / n_txn'),
    'share_ATM_WITHDRAWAL': ('float', 'Доля снятий наличных', 'count(ATM_WITHDRAWAL) / n_txn'),
    'share_P2P': ('float', 'Доля P2P-переводов (вход+исход)', '(count(P2P_IN) + count(P2P_OUT)) / n_txn'),
    'cash_share_amt': ('float', 'Доля наличных в оттоке по сумме', 'sum(amount | ATM) / sum(amount | POS,ECOM,BILL,ATM,P2P_OUT)'),
    'p2p_out_share_amt': ('float', 'Доля исходящих P2P в оттоке по сумме', 'sum(amount | P2P_OUT) / outflow'),
    'salary_per_month': ('float', 'Зарплата в месяц, KZT', 'sum(amount | SALARY) / active_months'),
    'has_salary': ('int 0/1', 'Есть зарплатные поступления', 'sum(SALARY) > 0'),
    'p2p_in_per_month': ('float', 'Входящие P2P в месяц, KZT', 'sum(amount | P2P_IN) / active_months'),
    'inflow_outflow_ratio': ('float', 'Приток / отток по карте', '(SALARY + P2P_IN) / outflow'),
    'pos_contactless_share': ('float', 'Доля бесконтактных оплат', 'count(Contactless | spend) / count(spend)'),
    'pos_qr_code_share': ('float', 'Доля QR-оплат', 'count(QR_Code | spend) / count(spend)'),
    'pos_chip_share': ('float', 'Доля оплат чипом', 'count(Chip | spend) / count(spend)'),
    'pos_swipe_share': ('float', 'Доля оплат магнитной полосой', 'count(Swipe | spend) / count(spend)'),
    'wallet_share': ('float', 'Доля трат через Apple/Google/Samsung Pay', 'count(wallet | spend) / count(spend)'),
    **{cat_cols[c]: ('float', f'Доля трат в категории «{c}»', f'count(mcc_category="{c}" | spend) / count(spend)') for c in CATS},
    'category_entropy': ('float', 'Разнообразие корзины (энтропия Шеннона)', '-Σ p_cat · ln p_cat по долям категорий'),
    'n_merchants': ('int', 'Число уникальных мерчантов', 'nunique(merchant_id | spend)'),
    'foreign_share': ('float', 'Доля зарубежных операций', 'mean(acquirer_country_iso != "KAZ")'),
    'n_countries': ('int', 'Число стран операций', 'nunique(acquirer_country_iso)'),
    'night_share': ('float', 'Доля ночных операций (00–06)', 'mean(hour < 6)'),
    'weekend_share': ('float', 'Доля операций в выходные', 'mean(dayofweek >= 5)'),
    'spend_growth_3m': ('float', 'Рост трат: последние 3 мес. жизни к предыдущим 3', 'sum(spend, m-2..m) / sum(spend, m-5..m-3) - 1'),
    'segment_id': ('int', 'Номер сегмента 1–10', 'модель Ward, k=10'),
    'segment_name': ('string', 'Название сегмента', 'правила на медианных профилях кластеров'),
    'segment_description': ('string', 'Описание сегмента', 'см. словарь SEGMENTS'),
    'segment_confidence': ('float 0–1', 'Уверенность сегмента (консенсус ансамбля)', 'средняя частота совместной встречаемости с картами своего сегмента в 60 бутстрэпах'),
    'churn_status': ('string', 'Статус активности', 'recency ≤30: активен; 31–90: риск оттока; >90: ушёл'),
    'low_history': ('bool', 'Карта с < 30 транзакциями (сегмент по ближайшему центроиду)', 'n_txn < 30'),
}
dd_derived = pd.DataFrame([(k, *v, 'да' if k in MODEL_FEATURES else 'нет',
                            'log1p + z-score' if k in LOG_FEATURES else ('z-score' if k in MODEL_FEATURES else ''))
                           for k, v in derived.items()],
                          columns=['поле', 'тип', 'описание', 'формула / источник', 'в модели', 'трансформация'])
dd_input = pd.DataFrame(input_fields, columns=['поле', 'тип', 'описание', 'источник'])
missing = set(feat_out.columns) - set(dd_derived['поле']) - {'card_id'}
assert not missing, f'Нет описания в словаре: {missing}'
with pd.ExcelWriter(os.path.join(OUT_DIR, 'data_dictionary.xlsx'), engine='openpyxl') as xw:
    dd_input.to_excel(xw, sheet_name='input_fields', index=False)
    dd_derived.to_excel(xw, sheet_name='behavioral_metrics', index=False)
    pd.DataFrame([(SEGMENTS[k][0], seg_id[k], SEGMENTS[k][1], RECOMMENDATIONS[SEGMENTS[k][0]]) for k in ORDER],
                 columns=['сегмент', 'segment_id', 'описание', 'рекомендация']).to_excel(xw, sheet_name='segments', index=False)
    for sh in xw.sheets.values():
        for col in sh.columns:
            sh.column_dimensions[col[0].column_letter].width = min(max(len(str(c.value or '')) for c in col) + 2, 90)
print('Файлы в outputs/:', sorted(os.listdir(OUT_DIR)))

# %%
# 9.5 Метрики для презентации
meta = dict(
    n_transactions=int(len(df)), n_cards=int(len(F)), n_train=int(train_mask.sum()), n_merchants=int(df.merchant_id.nunique()),
    period=[str(df.transaction_timestamp.min().date()), str(df.transaction_timestamp.max().date())],
    n_features_total=int(len(derived) - 6), n_features_model=len(MODEL_FEATURES), n_pca=N_COMP,
    pca_var=float(cum[N_COMP - 1]), n_segments=N_SEGMENTS,
    final_scores={k: float(v) for k, v in scores(Z, labels_train).items()},
    ari_consensus=float(adjusted_rand_score(labels_train, cons_labels)),
    stability=stab.round(3).to_dict(orient='records'),
    confidence_median=float(np.median(confidence_train)),
    n_outliers=int(df.is_outlier_amount.sum()),
)
with open(os.path.join(OUT_DIR, 'run_metadata.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
meta
