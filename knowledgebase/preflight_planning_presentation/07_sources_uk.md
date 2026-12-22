# Першоджерела та походження результатів

Зовнішні публікації використано для огляду методів. Кількісні результати виступу отримано з локальних даних. Номери в квадратних дужках у матеріалах слайдів відповідають цьому переліку.

## Література та документація

1. Costante G., Forster C., Delmerico J., Valigi P., Scaramuzza D. [Perception-aware Path Planning](https://arxiv.org/abs/1605.04151). 2016, ред. 2017. Урахування текстури й геометрії для оцінювання невизначеності візуальної локалізації.
2. Han J., Beyer L. L., Cavalheiro G. V., Karaman S. [SCREP: Scene Coordinate Regression and Evidential Learning-based Perception-Aware Trajectory Generation](https://arxiv.org/abs/2507.07467). 2025, ред. 2026. Планування за невизначеністю локалізації з використанням регресії координат сцени у приміщенні.
3. Qin C. та ін. [Perception-Aware Time-Optimal Planning for Quadrotor Waypoint Flight](https://arxiv.org/abs/2603.04305). Препринт, 2026. Спільне врахування тривалості польоту, динаміки й умов візуального оцінювання стану.
4. Yu C., Lu Z., Mei J., Zhou B. [Perception-aware Planning for Quadrotor Flight in Unknown and Feature-limited Environments](https://arxiv.org/abs/2503.15273). 2025. Окрема постановка за невідомої місцевості та обмеженої кількості ознак.
5. [OpenAerialMap](https://openaerialmap.org/). Походження ортофотопланів Agro, Berezivka, Pulyny і Pyatka підтвердив автор дослідження. Конкретний оператор зйомки, дата й ліцензія кожного файла потребують метаданих постачальника перед зовнішньою публікацією.
6. Copernicus Data Space Ecosystem. [Sentinel-2](https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-2). Зображення T35UPR_20260514T090549_TCI_10m.jp2 згідно з конфігурацією підготовки ділянки. Ідентифікатор у проєкті Zhytomyr_suburban_S2.
7. Copernicus Data Space Ecosystem. [Copernicus DEM](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM). Походження моделі висот підтвердив автор. Конкретну версію продукту не встановлено. Для Pyatka використано окремий файл. Не ототожнювати крок інтерполяції з просторовою роздільною здатністю джерела.
8. Ren Z. та ін. [Enhanced Multi-Objective A* Using Balanced Binary Search Trees](https://arxiv.org/abs/2202.08992). 2022. Алгоритмічна основа EMOA\*. Варіант його поєднання з моделюванням похибки описано за кодом проєкту.
9. [Exploring the best way for UAV visual localization under Low-altitude Multi-view Observation Condition: a Benchmark](https://arxiv.org/abs/2503.10692), [код авторів набору й локалізатора](https://github.com/UAV-AVL/Benchmark). Джерело архітектури пошуку та геометричної прив’язки. Відбір 160 кадрів та класифікація результатів належать до протоколу цього експерименту.
10. [CAMP — пошук відповідностей між різними ракурсами](https://www.skyearth.org/publication/papers/2024_acvglmucampap.pdf) та Edstedt J. та ін. [RoMa: Robust Dense Feature Matching](https://arxiv.org/abs/2305.15404). Різні функції пошуку фрагмента карти та щільного зіставлення зображень.
11. Guo C., Pleiss G., Sun Y., Weinberger K. Q. [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). ICML, 2017. Принцип температурного масштабування. Застосування до лісу перевіряється за конкретною реалізацією проєкту. Для оцінок розподілу див. Gneiting T., Raftery A. E. [Strictly Proper Scoring Rules, Prediction, and Estimation](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf), 2007.
12. [MUN-FRL: A Visual-Inertial-LiDAR Dataset for Aerial Autonomous Navigation and Mapping](https://doi.org/10.1177/02783649241238358) та [документація набору](https://mun-frl-vil-dataset.readthedocs.io/en/latest/). У маршрутах використано вектори похибок із запису Bell412-1. Лідарні вимірювання не є входом цих чотирьох реалізацій пошуку.
13. [OpenVINS](https://docs.openvins.com/), [код версії 2.7](https://github.com/rpng/open_vins/tree/v2.7). Візуально-інерціальне оцінювання стану. Умову зупинки за тривалої перерви введено в модулі експерименту.
14. NIST. [Estimating Instrument Performance: with Confidence Intervals and Confidence Bounds](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2119.pdf). Technical Note 2119. Інтерпретація інтервалів та точних біноміальних меж.
15. PX4 v1.16. [Simulation](https://docs.px4.io/v1.16/en/simulation/). Роль симулятора і програмного автопілота.
16. PX4 v1.16. [Offboard Mode](https://docs.px4.io/v1.16/en/flight_modes/offboard.html). Зовнішні завдання керування. Конкретні правила старту, завершення, таймерів та обробки корекцій визначає локальна реалізація.

## Локальні джерела

| Код | Джерело та сфера застосування |
|---|---|
| Доповідь | [Наукова доповідь М. О. Українця](../../docs/route_planning_report_uk.md), [опис експерименту](../../docs/route_planning_experiment_uk.md), [критичний огляд](../../docs/route_planning_critique_uk.md). Структура, визначення і методичні обмеження |
| Планування | [Підготовка територій, вибір моделі та повторна оцінка](../../scripts/arrival_experiment/preflight/__main__.py) |
| Граф | [Переходи](../../scripts/pipeline/chance_constrained/edges.py), [час](../../scripts/pipeline/utils/flight.py), [вітер](../../scripts/pipeline/utils/wind.py), [інформативність](../../scripts/pipeline/nav_quality.py), [критерії](../../scripts/planning_core/layers.py) |
| Пошук | [Алгоритми A\*](../../scripts/planning_core/search.py), [EMOA\*](../../scripts/planning_core/emoa.py), [просторові відхилення](../../scripts/route_planning/report.py) |
| Навчання | [Протокол](../../scripts/correction_models/README.md), [відбір](../../scripts/correction_models/selection.py), [розмітка](../../scripts/correction_models/contracts.py), [зіставлення](../../scripts/visibility_localization/backend.py), [моделі](../../scripts/correction_models/models.py), [вибір](../../scripts/correction_models/training.py) |
| Метрики | [Класифікація](../../scripts/correction_models/classification_metrics.py), [розподіли](../../scripts/correction_models/distribution_metrics.py), [валідація](../../scripts/correction_models/results/models-v3-cusolver/scores.csv), [тест](../../scripts/correction_models/results/test-v3-cusolver/summary.json) |
| Прогноз | [Дані відтворення OpenVINS](../../scripts/pipeline/chance_constrained/propagation/README.md), [модель руху](../../scripts/planning_core/simulation.py), [умови застосовності корекції](../../scripts/planning_core/vml.py) |
| Сенсори | [Відтворення](../../scripts/arrival_experiment/preflight/replay.py), [кінематичний цикл](../../scripts/arrival_experiment/sensor.py), [ослаблення світла](../../scripts/arrival_experiment/preflight/smoke.py) |
| PX4 | [Опис конфігурації](../../scripts/px4_sitl_experiment/README.md), [керування](../../scripts/px4_sitl_experiment/flight.py), [місія](../../scripts/px4_sitl_experiment/mission.py), [оцінювання](../../scripts/px4_sitl_experiment/evaluation.py) |

## Прив’язка таблиць і рисунків до серій

- **A** · [маніфест](../../results/preflight-5m-visibility-v2/manifest.json) · [зведення](../../results/preflight-5m-visibility-v2/results/summary.csv) · початок ідентифікатора 845fa6113d97. Модель forest_geometry_no_visibility, калібрована.
- **B** · [маніфест](../../results/preflight-5m-forest-geometry/manifest.json) · [зведення](../../results/preflight-5m-forest-geometry/results/summary.csv) · 945d501cf175. Модель forest_geometry, калібрована.
- **Kaggle** · [сенсорні записи](../../results/sensor-kaggle/). Ключ запису — ділянка / метод / smoke / vio-v2 / 001. Файл sensor.json містить план і метадані, 001.json — результат, 001.log — покадрові події. Плани й відбитки файлів диму звірено з [вихідною П1](../../results/preflight-5m/). У кількісних таблицях планування її результати не використано.
- **Рис. 7.1, 9.1** — знімки і растрова сітка A. Крок обробки зображень зменшено для оглядового рисунка. Рис. 11.1 походить з [аудиту сцени AnyVisLoc](../../results/vml/anyvisloc-audit-v1/scenes/Scene_05/geometry-L05_0001.png), не використовується для підрахунку метрик.
- **Рис. 16.1, 17.1** — окремі JSON і NPZ кожної серії, включно з архівними межами зон. Обчислення 10 м виконано повторним підрахунком за відстанями на тих самих планах. **Рис. 19.1** — лише журнали Kaggle. Кадри камери скопійовано без зміни пікселів.
- Схеми на слайдах 5, 8, 10 та 13 — умовні ілюстрації визначень. Схеми 6, 18, 20 відображають структуру відповідних програмних модулів.

Посилання за межі папки матеріалів розраховані на локальну копію проєкту з архівами експериментів. У Git частину результатів і журнали виключено. Для читання підготовлених таблиць, ілюстрацій і виступу доступ до архівів не потрібен.
