# UniMonitor AI — v1.0 RC11

Система интеллектуального анализа данных мониторинга вузов. Локальное веб-приложение: анализ фактических показателей, нейросетевая диагностика, прогнозирование, поиск и экспорт.



## Запуск (Windows, PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local-tested.txt
.\.venv\Scripts\python.exe main.py --init-admin
.\.venv\Scripts\python.exe main.py --port 8080
```



## Состав

| Компонент | Назначение |
|---|---|
| `main.py` | Точка входа |
| `secure_web.py`, `actual_dashboard.py` | Интерфейс и авторизация |
| `prepare_real.py`, `real_data/` | Подготовка и обработанные фактические данные |
| `real_score/`, `actual_score_positive/`, `real_employment/` | Прогнозы, обученные модели, выборки и метрики |
| `actual_anomalies/` | Обученные детекторы и контрольный эксперимент |
| `tests/` | Автоматизированные тесты |
| `*.ipynb` | Вычислительные эксперименты (включая демонстрационные) |
| `actual_screenshots/` | Визуализация HTML-ответов приложения |

## Тестирование

```bash
python -m pytest -q
```
