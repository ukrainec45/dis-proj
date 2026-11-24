"""Generate only the clean Kaggle notebook; preserve existing Colab evidence."""
from pathlib import Path
import nbformat as nbf

cells = []
def md(value):
    cells.append(nbf.v4.new_markdown_cell(value))
def code(value):
    cells.append(nbf.v4.new_code_cell(value))

md('''# Продовження збору: Kaggle GPU → Google Drive

Drive залишається постійним сховищем. Працюємо з наявним відбором і результатами,
без OneDrive, архівів, інвентаризації та повторення успішних спроб.

**Перед запуском:** завантажте оновлену папку `runtime_adapters/` у
`MyDrive/PhD/proj/scripts/correction_models/`. У Kaggle увімкніть **Internet** і
**GPU**, зупиніть запис цієї кампанії у Colab/інших ноутбуках.
Один GPU використовується навіть за наявності двох.

## Одноразове налаштування доступу

1. Встановіть [rclone](https://rclone.org/downloads/) на свій ПК.
2. Створіть власний Google OAuth client для Desktop app з увімкненим Drive API
   за [інструкцією rclone](https://rclone.org/drive/#making-your-own-client-id).
3. Виконайте `rclone config --config research-drive.conf`: New remote → назва
   `research` → Google Drive → власні client ID/secret → scope `drive` (читання й
   запис наявних файлів) → браузерна авторизація потрібного Google акаунта.
   Root folder ID залиште порожнім: шляхи нижче рахуються від MyDrive.
4. У Kaggle **Add-ons → Secrets** додайте `RCLONE_CONFIG` із вмістом цього
   окремого файлу та дозвольте доступ цьому ноутбуку. У файлі має бути лише
   remote `research`. Не вставляйте конфігурацію в комірку або її вивід.

Файли передаються Drive → локальний кеш Kaggle → результати назад на Drive.
Після втрати сесії вхідні файли можуть потребувати повторного копіювання.
Не публікуйте ноутбук із даними та не створюйте Kaggle Dataset для AnyVisLoc.''')

code('''import os, sys, shutil, subprocess, tempfile, urllib.request, zipfile, io
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['TORCH_LINALG_PREFER_CUSOLVER'] = '1'
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'

# Credentials stay outside working/output directories and notebook output.
from kaggle_secrets import UserSecretsClient
AUTH = Path(tempfile.gettempdir()) / 'correction-models-rclone.conf'
AUTH.write_text(UserSecretsClient().get_secret('RCLONE_CONFIG'), encoding='utf-8')
AUTH.chmod(0o600)
if shutil.which('rclone') is None:
    with urllib.request.urlopen('https://downloads.rclone.org/rclone-current-linux-amd64.zip', timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    binary = next(n for n in archive.namelist() if n.endswith('/rclone'))
    bindir = Path(tempfile.gettempdir()) / 'correction-models-bin'; bindir.mkdir(exist_ok=True)
    executable = bindir / 'rclone'
    executable.write_bytes(archive.read(binary)); executable.chmod(0o700)
    os.environ['PATH'] = str(bindir) + os.pathsep + os.environ['PATH']

REMOTE = 'research:'  # root of MyDrive, not a shared public link
# Keep raw data and caches out of Kaggle's saved /kaggle/working outputs.
CACHE = Path(tempfile.gettempdir()) / 'correction_models_kaggle/drive_cache'
PROJECT_REL = 'PhD/proj'
EXPERIMENT_REL = PROJECT_REL + '/scripts/correction_models'
OUTPUT_REL = EXPERIMENT_REL + '/results/main-v3-cusolver'
SELECTION_REL = EXPERIMENT_REL + '/data/main-v1/selection.json'
RUNTIME = Path(tempfile.gettempdir()) / 'correction_models_kaggle/runtime'

def bootstrap(*args):
    result = subprocess.run(['rclone', *map(str, args), '--config', str(AUTH),
        '--retries', '4', '--low-level-retries', '4', '--contimeout', '20s',
        '--timeout', '120s', '--log-level', 'ERROR'], capture_output=True)
    if result.returncode:
        raise RuntimeError('Drive/code bootstrap failed. Check Internet and RCLONE_CONFIG; '
                           f'exit={result.returncode}')
    return result.stdout

# Only code, no data/results/model caches and no OneDrive browser credentials.
for package in ('correction_models', 'visibility_localization'):
    relative = PROJECT_REL + '/scripts/' + package
    destination = CACHE / relative
    destination.mkdir(parents=True, exist_ok=True)
    bootstrap('copy', REMOTE + relative, destination, '--checksum',
        '--include', '/*.py', '--include', '/requirements*.txt',
        '--include', '/runtime_adapters/**', '--exclude', '*')
PROJECT_ROOT = CACHE / PROJECT_REL
sys.path.insert(0, str(PROJECT_ROOT))
EXPERIMENT = CACHE / EXPERIMENT_REL
print('Code copied from Drive. Credentials are not part of the output tree.')
''')

md('''## Залежності
Перша установка може вимагати **Restart Session** через заміну вже імпортованих
бібліотек. Після перезапуску виконайте комірки зверху з
`INSTALL_DEPENDENCIES=False`. Вбудований PyTorch Kaggle не перевстановлюємо;
його версію і GPU зафіксує маніфест.''')
code('''INSTALL_DEPENDENCIES = True
from scripts.correction_models.environment import loaded_snapshot, require_clean_kernel, verify_scipy_imports
if INSTALL_DEPENDENCIES:
    before = loaded_snapshot()
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-r',
        str(EXPERIMENT / 'requirements-colab.txt')])
    require_clean_kernel(before)
verify_scipy_imports()
import torch
assert torch.cuda.is_available(), 'Enable a GPU accelerator in Kaggle Settings'
print('PyTorch:', torch.__version__, 'GPU:', torch.cuda.get_device_name(0))
''')

md('''## Одна спроба, потім продовження
Початкове значення — **1 нова спроба**. Після повідомлення про підтверджене
збереження на Drive повторіть цю комірку з `MAX_NEW_ATTEMPTS=120`.
Повторний запуск пропускає вже виконане; кількість решти обчислюється автоматично.

Зупиніть Colab перед запуском. Маркер `_kaggle_writer.json` запобігає звичайному
паралельному запуску цього ноутбука, але старий Colab його не перевіряє.
Якщо Kaggle аварійно завершився, видаліть **лише цей маркер** на Drive після
перевірки, що жодна сесія більше не пише. Записи та результати не видаляйте.
''')
code('''import json
from scripts.correction_models.artifacts import load_verified
from scripts.correction_models.runtime_adapters.drive_transfer import DriveTransfer, SourceCache
from scripts.correction_models.runtime_adapters.kaggle_completion import run_kaggle_completion

MAX_NEW_ATTEMPTS = 1  # after a successful saved attempt: 120
transfer = DriveTransfer(REMOTE, CACHE, AUTH)
OUTPUT = transfer.local(OUTPUT_REL)
with transfer.writer(OUTPUT_REL):
    # Flush local pending records BEFORE refreshing the cache from Drive.
    transfer.flush_pending(OUTPUT)
    transfer.fetch_tree(OUTPUT_REL)
    SELECTION = transfer.fetch(SELECTION_REL)
    selection = load_verified(SELECTION)
    # No automatic model downloads: reuse all three existing Drive checkpoints.
    model_rel = EXPERIMENT_REL + '/model_cache'
    parent = load_verified(OUTPUT / 'campaign.json')
    weights = {'weights_0.9446_for_U1652.pth': parent['backend']['camp_checkpoint_sha256']}
    weights.update({Path(k).name: v for k, v in parent['backend']['roma_checkpoint_sha256'].items()})
    for name, expected in weights.items():
        transfer.fetch(model_rel + '/' + name, expected)
    os.environ['VISIBILITY_MODEL_CACHE'] = str(transfer.local(model_rel))
    sources = SourceCache(transfer, selection)
    def commit(path, row):
        transfer.commit(OUTPUT, path, row)
        if row is not None:
            print('Drive confirmed:', row['scene_id'], row['sample_id'],
                  row['sigma_xy_m'], row['condition'], flush=True)
    summary = run_kaggle_completion(SELECTION, OUTPUT, RUNTIME,
        checkpoint=transfer.local(model_rel + '/weights_0.9446_for_U1652.pth'),
        max_new_attempts=MAX_NEW_ATTEMPTS, prepare=sources.prepare,
        sample_reader=sources.sample, reference_reader=sources.reference, commit=commit,
        progress=lambda message: print(message, flush=True))
    transfer.flush_pending(OUTPUT)
print(json.dumps(summary, indent=2))
''')

md('''## Де результати
На тому самому Drive: `PhD/proj/scripts/correction_models/results/main-v3-cusolver/`.
Нові записи — у `kaggle_completion/`; старі Colab/CPU-записи не змінюються.
Кожна спроба підтверджується читанням із Drive після завантаження залежних файлів.
У разі мережевої помилки збір зупиняється; повторіть комірку, поки кеш ще існує.
Після втрати сесії непередану спробу доведеться повторити.

Після 1920 валідних спроб з'явиться **`dataset-kaggle-completed.json`** у корені
цієї папки. У ноутбуці навчання задайте `DATASET = OUTPUT / 'dataset-kaggle-completed.json'`.
Це спільний датасет Colab/CPU/Kaggle з явним походженням записів; однаковість
чисельних результатів різних GPU, CPU та версій бібліотек не гарантується.
Навчання та фінальний тест тут не запускаються.''')

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata.update(kernelspec={'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                         language_info={'name': 'python'}, accelerator='GPU')
nbf.validate(notebook)
nbf.write(notebook, Path(__file__).with_name('04_complete_collection_kaggle.ipynb'))
