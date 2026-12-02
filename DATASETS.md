# Данные и модели — откуда скачать

Файлы ниже не хранятся в git (больше 50 МБ — лимит GitHub, либо закрытые данные). Скачайте их и положите по указанному пути.

| Путь | Размер | Откуда / как получить |
| --- | --- | --- |
| `data/DECENTRATHON_3.0.parquet` | 630 МБ | Организаторы DECENTRATHON 3.0 (кейс Mastercard), ссылка из условия задачи (`data/*.pdf`): [Google Drive](https://drive.google.com/file/d/1pkzNw-ngSHhsvxr1Xalwb3xXnFRK6Jrl/view?usp=sharing). Данные вымышленные, не конфиденциальные |

Из терминала:

```bash
pip install gdown
gdown 1pkzNw-ngSHhsvxr1Xalwb3xXnFRK6Jrl -O data/DECENTRATHON_3.0.parquet
```
