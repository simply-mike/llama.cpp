# llama.cpp на RTX 12 ГБ под WSL2

Руководство для Windows, 32 ГБ RAM, одной NVIDIA RTX и Fedora 44 WSL x86-64. Есть также команды для Ubuntu 24.04. Исходная версия llama.cpp — [0c4e8c850](https://github.com/ggml-org/llama.cpp/commit/0c4e8c850d34eaa7e6db4760ed764a3ade667f28). Скрипты лежат в ветке [moe-tests-wsl](https://github.com/simply-mike/llama.cpp/tree/moe-tests-wsl). Для первой проверки хватит этой ветки и OLMoE.

**Порядок работы.** Сначала проверить CPU и сборку CUDA, затем получить ответ сервера на OLMoE и сверить replay. Основные замеры провести на Qwen3. Qwen4 оставить для отдельной проверки памяти и PLE. Переходить к следующему этапу после успешного завершения предыдущего. При повторном запуске начать с раздела 3 и пропустить уже выполненную установку.

## 1. Windows и WSL2

Установить актуальный [драйвер NVIDIA для Windows](https://www.nvidia.com/en-us/drivers/). В PowerShell проверить окружение.

```powershell
nvidia-smi
wsl --status
wsl --list --verbose
```

Если Fedora или Ubuntu уже использует WSL 2 и nvidia-smi видит RTX, пропустить установку дистрибутива и драйвера. Для новой установки в PowerShell администратора выполнить `wsl --install -d Ubuntu-24.04`, при необходимости перезагрузить ПК и создать пользователя Ubuntu. Для обновления WSL служит `wsl --update`. [Инструкция Microsoft](https://learn.microsoft.com/windows/wsl/install).

По умолчанию лимит WSL2 составляет половину RAM. Для Qwen3 и Qwen4 предлагаю начать с 24 ГБ и оставить Windows около 8 ГБ. Это лимит виртуальной машины, включая все дистрибутивы. Открыть `notepad "$env:USERPROFILE\.wslconfig"` в PowerShell. В существующей секции обновить нужные ключи, остальные настройки сохранить. Если файла нет, создать его без расширения .txt.

```ini
[wsl2]
memory=24GB
swap=4GB
```

Сохранить работу во всех дистрибутивах, включая Docker Desktop. Команда `wsl --shutdown` в PowerShell останавливает их все. После неё снова открыть свой дистрибутив и проверить `free -h`. При текущем лимите около 15 ГиБ можно начинать с CPU и OLMoE. Перед Qwen3 и Qwen4 проверить, что WSL видит примерно 23–24 ГиБ. [Параметры .wslconfig](https://learn.microsoft.com/windows/wsl/wsl-config).

## 2. Зависимости и CUDA в WSL2

Команды установки для Fedora можно вводить в zsh. Скрипты запускать через bash. Для оставшихся разделов можно перейти в Bash командой `bash` после настройки PATH. Держать исходники, модели и сборки на Linux-разделе WSL, например в домашнем каталоге на SSD. Для трёх моделей понадобится 53,65 ГБ только под GGUF. Для них, Toolkit и сборок желательно иметь 90–100 ГБ свободного места и на диске Windows, где хранится WSL.

```bash
cat /etc/os-release
uname -m
free -h
df -h "$HOME"
nproc
lscpu | grep -E 'Model name|avx2'
nvidia-smi
cmake --version
python3 --version
command -v nvcc || find /usr/local /opt -name nvcc -type f 2>/dev/null
```

Нужны CMake 3.20+, Python 3.10+ и AVX2 для CPU-теста. Для четырёх потоков и графового CPU-share оставить минимум два дополнительных логических CPU свободными. Если `nvidia-smi` не видит GPU, сначала проверить драйвер Windows и версию WSL. Поле CUDA Version в nvidia-smi показывает возможности драйвера. Компилятор проверяется командой `nvcc --version`.

Если nvcc уже есть на диске, добавить каталог с ним в PATH и проверить `nvcc --version`. Если совместимый Toolkit работает, пропустить его установку. Для WSL используется драйвер Windows. Не устанавливать Linux-драйвер, cuda-drivers или nvidia-open. [Правила NVIDIA для WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).

### Fedora 44 x86-64, DNF5 и zsh

Выполнить этот подраздел и перейти к разделу 3. На Ryzen 7 7800X3D из тестовой конфигурации видны AVX2, AVX-512 и 16 логических CPU. Микробенчмарк проверяет AVX2. Для него достаточно первого блока, CUDA пока не нужна.

```bash
sudo dnf install -y bash git gcc gcc-c++ make cmake python3 openssl-devel procps-ng util-linux tar gzip ca-certificates dnf5-plugins
command -v curl || sudo dnf install -y curl
g++ --version
```

При CUDA UMD 13.4 на RTX 4070 начать с Toolkit 13.4. Проверить, есть ли он в PATH или в /usr/local/cuda-13.4/bin. Если отсутствует, подключить [репозиторий NVIDIA для Fedora 44](https://developer.download.nvidia.com/compute/cuda/repos/fedora44/x86_64/) и установить только Toolkit. Если репозиторий уже подключён, пропустить addrepo. При установке проверить список пакетов до подтверждения. [Инструкция NVIDIA для Fedora](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#fedora).

```bash
if ! grep -qs '^\[cuda-fedora44-x86_64\]' /etc/yum.repos.d/*.repo; then
    sudo dnf config-manager addrepo --from-repofile=https://developer.download.nvidia.com/compute/cuda/repos/fedora44/x86_64/cuda-fedora44.repo
fi
sudo dnf install cuda-toolkit-13-4
```

Проверить инструменты и сделать путь доступным в новых сеансах zsh. При другой установленной версии заменить каталог в обеих командах.

```bash
export PATH="/usr/local/cuda-13.4/bin:$PATH"
nvcc --version
nvidia-smi
```

Если nvcc найден, сохранить путь для zsh один раз.

```bash
grep -Fqx 'export PATH="/usr/local/cuda-13.4/bin:$PATH"' ~/.zshrc 2>/dev/null || echo 'export PATH="/usr/local/cuda-13.4/bin:$PATH"' >> ~/.zshrc
```

Если nvcc отклоняет версию GCC, проверить `g++ --version`. Для этого случая Fedora 44 предлагает `sudo dnf install gcc15-c++`. Проверить `/usr/bin/g++-15 --version`, затем выполнить `export CUDAHOSTCXX=/usr/bin/g++-15` до первой конфигурации CMake в свежем каталоге. Использовать один компилятор хоста CUDA для обеих сборок. Если nvcc принимает системный GCC, менять компилятор не нужно.

### Ubuntu 24.04 x86-64, APT и Bash

Только для Ubuntu. На Fedora перейти к разделу 3.

```bash
sudo apt update
sudo apt install -y build-essential cmake git curl ca-certificates python3 libssl-dev procps
```

Для свежей Ubuntu 24.04 x86-64 ниже приведён вариант с CUDA 12.8. Для другой версии Ubuntu или более новой архитектуры GPU выбрать подходящий Toolkit по [руководству NVIDIA для WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html). Linux-драйвер NVIDIA внутри WSL устанавливать нельзя. Использовать пакет toolkit без cuda-drivers.

```bash
cd ~
curl -fLO https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install -y cuda-toolkit-12-8
export PATH="/usr/local/cuda-12.8/bin:$PATH"
nvcc --version
```

Если путь понадобился, добавить строку export в ~/.bashrc для новых терминалов. При уже настроенном репозитории NVIDIA пропустить установку keyring. [Инструкция по установке Toolkit](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html).

## 3. Репозиторий и переменные

Один раз клонировать ветку. Если уже есть одноимённый каталог, проверить `git status -sb` и `git remote -v` в нём. Для чистой ветки выполнить `git fetch origin` и `git pull --ff-only`. При расхождении истории сохранить старый клон с замерами и использовать новый каталог.

```bash
cd ~
git clone --branch moe-tests-wsl https://github.com/simply-mike/llama.cpp.git llama-moe
```

В начале каждой сессии, в том числе во втором терминале, выполнить блок ниже. При другом пути изменить LAB. Для этой версии должно появиться сообщение Base 0c4e8c850 OK. Сборка base извлекается из неё через git archive, trial собирается из текущего каталога. Не менять код между прогонами.

```bash
export LAB="$HOME/llama-moe"
export MODEL_DIR="$HOME/models"
export OLMOE="$MODEL_DIR/olmoe.gguf"
export QWEN3="$MODEL_DIR/Qwen3-30B-A3B-Q4_K_M.gguf"
export QWEN4="$MODEL_DIR/qwen4/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
export WORK="$LAB/build-moe-lab/0c4e8c850"
export SERVER="$WORK/trial/bin/llama-server"
cd "$LAB"
git status -sb
git log -1 --oneline
git merge-base --is-ancestor 0c4e8c850 HEAD && echo "Base 0c4e8c850 OK"
unset LLAMA_MOE_CACHE_TRACE LLAMA_MOE_CACHE_IN_GRAPH LLAMA_ARG_LAZY_MODE PYTHONOPTIMIZE
```

## 4. Модели

| GGUF | Размер файлов | Задача |
|---|---:|---|
| [OLMoE 1B-7B Instruct Q4_K_M](https://huggingface.co/bartowski/OLMoE-1B-7B-0924-Instruct-GGUF) | 4,21 ГБ | Быстрая проверка, тот же файл, что на M3 |
| [Qwen3-30B-A3B Q4_K_M](https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF) | 18,56 ГБ | Основные эксперименты с экспертами в RAM |
| [Qwen4-35B-A3B UD-Q3_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL) | 19,36 + 11,52 ГБ | Проверка 256 экспертов и чтения PLE по требованию |

Скачивать по одной модели по мере необходимости. Помощник использует фиксированные ревизии, докачивает .part и проверяет SHA-256. Существующий GGUF при несовпадении суммы остаётся на месте. Проверить путь и переименовать повреждённый файл перед повтором. Для текстовых тестов mmproj не нужен.

```bash
cd "$LAB"
bash experiments/wsl/download.sh olmoe
ls -lh "$OLMOE"
```

## 5. CPU и сборка CUDA

```bash
cd "$LAB"
bash experiments/wsl/run.sh cpu
bash experiments/wsl/run.sh build
test -x "$SERVER" && test -x "$WORK/base/bin/llama-server"
grep -E 'CUDA|n_tokens=4, .*share=32768/65536|passed' "$WORK"/results/build-*/ops.log
```

CPU запускается без модели и GPU. Его можно выполнить отдельно до установки Toolkit. Проверить четыре CSV для down и gate на одном и четырёх потоках. Маска −1 воспроизводит маршруты OLMoE, 8 означает все активные маршруты, 0 проверяет полностью пропущенный gate. Положительный saved_pct означает сокращение времени операции. Сравнить −1 и 8, повторить при заметном разбросе.

Build собирает оба сервера и test-moe-cache-ops. Под устройством CUDA должен быть OK для четырёх токенов и доли 32768/65536. Пропущенные тесты не подтверждают работу CUDA. После изменения исходников повторить build.

## 6. Первый ответ сервера

В первом терминале запустить сервер. Оставить его открытым до завершения пробного запроса. Для другой модели менять MODEL. Сервер слушает только локальный интерфейс.

```bash
cd "$LAB"
export MODEL="$OLMOE"
"$SERVER" -m "$MODEL" -ngl 99 -cmoe -nr -lm none \
  --moe-cache-mib 512 --moe-cache-cpu-share 0.5 \
  -t 4 -tb 4 -c 2048 -np 1 --host 127.0.0.1 --port 8080
```

Во втором терминале после загрузки модели проверить HTTP. Для ручной работы открыть [локальный интерфейс](http://127.0.0.1:8080) в браузере Windows, если UI включён в сборку. Для воспроизводимости тестов использовать API.

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/completion \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","n_predict":24,"temperature":0}' \
  | python3 -m json.tool
```

Ожидаются status ok и JSON с content. Остановить сервер через Ctrl+C перед замерами. Скрипты запускают собственные процессы. Закрыть другие генераторы, игры и тяжёлые задачи. Для наблюдения использовать `watch -n 2 nvidia-smi` и `vmstat 1`. Если во время генерации устойчиво растут si/so, измерение затронуто подкачкой. Первую строку vmstat с усреднением с момента загрузки пропустить.

## 7. Что запускать и в каком порядке

### Быстрая проверка на OLMoE

```bash
cd "$LAB"
bash experiments/wsl/run.sh verify "$OLMOE"
bash experiments/wsl/run.sh bench "$OLMOE"
```

В verify должны совпасть три счётчика replay и сервера (hits, misses, CPU), largest batch должен быть больше 1. Для содержательного теста нужны промахи на CPU. Трассировка отключает выбор экспертов в графе. Verify проверяет путь на хосте, а test-moe-cache-ops из build проверяет операции устройства.

В bench проверить четыре строки в summary.csv и сообщения `In-graph CPU share available: True` у обеих сборок. Это признак доступности пути. Для подтверждения фактического выполнения нужен профиль. Если False, проверить закрепление памяти, число доступных CPU и сообщения CUDA.

### Если graph_available=False на Qwen3

Сначала проверить причину. Из корня обновлённой ветки moe-tests-wsl запустить короткую диагностику. Отдельный build не требуется, probe пересобирает только экспериментальный сервер. Нужен CUDA Toolkit. Остановить другие серверы перед запуском.

```bash
bash experiments/wsl/run.sh probe "$HOME/models/Qwen3-30B-A3B-Q4_K_M.gguf"
```

Команда включает LLAMA_MOE_CACHE_DIAG=1 и подробный лог без трассировки. В каждой конфигурации четыре запроса по 24 токена и кеш 512 МиБ. Сначала все эксперты на хосте с долей CPU 0,5. Если устройство не выполнило lookup, проверяется доля 0. Для Qwen3-30B-A3B при отказе или частичной поддержке затем проверяется -ncmoe 32 с долей 0,5. Остальные 16 слоёв остаются на GPU, что уменьшает объём закрепляемых весов. Это другая раскладка памяти, для сравнения скорости нужен отдельный контроль.

- Строка `moe-diag: device lookup` показывает изменение счётчиков попаданий и копирований на устройстве. True подтверждает работу хотя бы одной группы. Проверить, есть ли и отключённые группы.
- При `expert buffer type` посмотреть имя тензора, фактический и ожидаемый тип буфера, сообщения об ошибках закрепления памяти. Если сработал только partial, использовать -ncmoe 32 вместо -cmoe в ручном запуске из раздела 6 для Qwen3 с тем же кешем.
- Если работает только zero, проверить сообщения host_call, host_add и assign with CPU share. Если инициализация прошла без обращений на устройстве, проверить число свободных CPU, размер батча и callback.
- Вывод диагностики сохраняется в build-moe-lab/0c4e8c850/results/probe-*/session.log. Для разбора достаточно строк moe-diag и device lookup observed. Подробные серверные логи попадают в pack. Прогон с отладочными логами не использовать для измерения скорости.

### Численная проверка Routes v1 на Qwen3

Закрой другие процессы инференса. Ветка moe-tests-wsl использует сборку matrix и требует не менее 7 ГиБ свободного места для временных логитов Qwen3 после сборки. Нужны CUDA Toolkit, C++17, flock и Python 3. Сырые логиты записываются вне каталога результатов и удаляются после каждой группы текстов.

```bash
git pull --ff-only
bash experiments/wsl/run.sh quality "$HOME/models/Qwen3-30B-A3B-Q4_K_M.gguf"
bash experiments/wsl/run.sh pack
```

Ожидаются 10 загрузок модели, 32 контекста и строка `Quality checks recorded. Pack results.` Если прогон прервался, выполни pack и сохрани results-wsl.tar.gz. В results/quality-* файла quality.csv достаточно для сводки, подробные CSV нужны для поиска выбросов.

Первые четыре загрузки сравнивают базу и Routes на двух наборах фиксированных входов. В original повторяются фрагменты из matrix. В alternate восемь новых фрагментов сменяют друг друга. Для каждой последовательности сверяются все 128 позиций, включая прогрев. Строки routes сравнивают базу и патч при одинаковой доле CPU. Контроли 8-0 и 1-90 проверяют случаи без перераспределения. Строки base-vs-zero показывают масштаб изменения при смене доли CPU с нуля в самой базе. Код случая содержит размер батча и процент CPU.

Проверяются конечность логитов и совпадение входов. top1_changes считает смены самого вероятного токена. mean_kl измеряет среднее KL от первого распределения ко второму в натуральных единицах. delta_nll и relative_ppl_pct рассчитаны по известному следующему токену, без последней позиции каждой последовательности. Короткие фрагменты не заменяют оценку качества на независимом корпусе. Завершение скрипта подтверждает сбор данных, автоматического порога эквивалентности нет.

Затем идут три пары загрузок без записи логитов на alternate с батчами 8 и 4 при доле 90%. Скорость берётся только из speed.csv. Сборки, размеры кеша, проверка CUDA и методика измерения те же, что в matrix.

### Routes и выбор доли CPU по размеру батча

В корне ветки moe-tests-wsl останови другие процессы инференса и выполни в WSL с CUDA Toolkit и flock из util-linux.

```bash
git pull --ff-only
bash experiments/wsl/run.sh matrix "$HOME/models/Qwen3-30B-A3B-Q4_K_M.gguf"
bash experiments/wsl/run.sh pack
```

Сборка автоматическая. Скрипт получает upstream e1c548b6b и собирает две версии с одинаковыми счётчиками устройства. Во вторую добавлены только изменения Routes из 0b9890f79 для CPU, CUDA и теста операций кеша. Перед измерениями обе сборки должны пройти test-moe-cache-ops с многотокенным выбором экспертов. Установлены -ncmoe 36, кеш 4096 МиБ, 4 потока CPU, контекст 2048 и запас VRAM 1536 МиБ. Модель загружается шесть раз. Каждый из трёх проходов проверяет по 24 конфигурации на сборку. Порядок сборок меняется между проходами, порядок настроек перемешан одинаково внутри пары.

Батчи 1, 2, 4, 8 используют первые N из восьми фиксированных последовательностей, доли CPU составляют 0, 25, 50, 75, 90 и 100 процентов. Каждый контекст получает 64 шага прогрева и 64 измеряемых шага decode с синхронизацией. Всего 144 контекста. Счётчики включают прогрев. Режимы с одним токеном и с нулевой долей CPU служат контролем. При отсутствии работы на CPU для конкретной настройки она не показывает выгоду перераспределения промахов. Проверяй поле cpu в runs.csv.

При успехе появится `Matrix complete. Pack results.` При ошибке тоже выполни pack и сохрани results-wsl.tar.gz. Каталог build-moe-lab/0c4e8c850/results/matrix-* содержит логи, runs.csv и при полном прогоне summary.csv. В delta_pct приведено относительное изменение суммарной скорости Routes против базы. wins показывает число побед из трёх. stable проверяет повторяемость финальных логитов внутри каждой сборки, hashes_match сравнивает их попарно. Различие хешей требует отдельной проверки численной ошибки.

В session.log сравниваются лучшая постоянная доля и лучшая доля для каждого батча на базовой сборке при одинаковом числе шагов каждого размера. Это оценка по той же выборке, без стоимости переключения, с отдельным кешем на конфигурацию. Реальный выигрыш онлайн-политики на меняющейся нагрузке нужно проверять отдельно.

### Контроль рекомендации Python-тюнера на Qwen3

Закрой другие процессы инференса. Из корня moe-tests-wsl выполни в Fedora WSL с CUDA Toolkit и установленным flock (util-linux).

```bash
git pull --ff-only
bash experiments/wsl/run.sh control "$HOME/models/Qwen3-30B-A3B-Q4_K_M.gguf"
bash experiments/wsl/run.sh pack
```

Если оба тюнера уже напечатали рекомендации, можно продолжить с независимых повторов. Передай имя предыдущего каталога третьим аргументом, например `bash experiments/wsl/run.sh control "$HOME/models/Qwen3-30B-A3B-Q4_K_M.gguf" control-XXXXXX`. Используй тот же GGUF и те же настройки. Скрипт проверит команду сервера и создаст новый каталог, сохранив предыдущие логи.

Сценарий сам получает upstream e1c548b6b с GitHub при необходимости. Он собирает отдельный llama-server в build-moe-lab/control-e1c548b6b и применяет к копии Python-тюнера только изменение из 60ab3854b. Сервер для замеров остаётся исходным. Установлены -ncmoe 36, один запрос, четыре потока CPU, контекст 4096 и верхняя граница рекомендации 4096 МиБ. Веса уже должны быть на диске.

Ожидается 14 запусков сервера. Шесть калибровок с трассировкой используются обоими тюнерами. Патч дополнительно проверяет две доли CPU без трассировки. Затем идут четыре независимых запуска без трассировки в порядке ABBA с попарно одинаковыми seed 21/22 и 23/24. Каждый запуск включает две генерации. Фиксированный seed не гарантирует совпадение текста. При сильном замедлении второй генерации тюнер может повторить запуск.

В конце сценарий пересобирает сервер с дополнительным выводом счётчиков только в каталоге сборки и проверяет обе доли на коротких запросах. Эти два запуска подтверждают работу устройства отдельно от замера скорости. Успешное завершение отмечено строкой `Control complete. Pack results.` При ошибке тоже выполни pack и сохрани results-wsl.tar.gz. Результаты лежат в build-moe-lab/0c4e8c850/results/control-*, включая source.txt, patched.txt, control.json и логи. Архив содержит и предыдущие серии, сырые трассы исключены.

### Подбор размещения экспертов на RTX 4070 SUPER

В Fedora WSL останови другие процессы инференса. Используй ветку moe-tests-wsl и уже скачанный Qwen3. Сборка теста запускается автоматически.

```bash
export MODEL="$HOME/models/Qwen3-30B-A3B-Q4_K_M.gguf"
unset GGML_CUDA_NO_PINNED
bash experiments/wsl/run.sh placement "$MODEL" quick
```

Дождись `Quick check passed`. При ошибке сразу упакуй результаты и пропусти full. В quick модель загружается один раз с -ncmoe 32, кешем 512 МиБ и долей CPU 0,5. Четыре запуска идут в порядке graph, host, host, graph. Режим graph засчитывается только при совпадении счётчиков устройства с общей статистикой кеша с учётом промахов на CPU.

```bash
bash experiments/wsl/run.sh placement "$MODEL" full
```

В full до семи загрузок модели в порядке 32, 24, 28, 36, 40, 44, 48 слоёв с экспертами на хосте. Для каждой раскладки проверяются доли CPU 0, 0,5 и 0,9. Размеры кеша составляют 512 МиБ, до 4096 МиБ и максимум в пределах 8192 МиБ с шагом 512 МиБ. Скрипт исключает дубли и оставляет запас 1536 МиБ свободной VRAM после загрузки весов. Это оценка, возможны ошибки выделения памяти. Оба режима повторяются в обратном порядке во втором проходе, всего до 252 запусков контекста. Если часть раскладок не поместилась, сохрани частичные результаты.

```bash
bash experiments/wsl/run.sh pack
explorer.exe .
```

Пришли results-wsl.tar.gz из корня репозитория. Каждый запуск получает отдельный каталог build-moe-lab/0c4e8c850/results/placement-*. В runs.csv попадают завершённые попытки, включая пропуски и откаты. В summary.csv попадают режимы с двумя подтверждёнными повторами. Сравнивай graph и host при одинаковых layers, cache_mib и share. Логи layers-*.log содержат диагностику, в том числе при аварийном завершении процесса.

Тест измеряет только decode в экспериментальной сборке. Четыре последовательности получают фиксированные токены, 24 шага прогрева и 40 измеряемых шагов. tps показывает суммарную скорость четырёх последовательностей, p95_ms усредняет 95-е процентили времени шага двух повторов. Счётчики кеша включают прогрев. stable_hash проверяет совпадение последних логитов между повторами одного режима. Лучшие варианты стоит перепроверить на реальной нагрузке llama-server.

### Основной замер на Qwen3

Сначала загрузить модель. Затем выполнить **один** из двух вариантов ниже. Оба используют один и тот же GGUF.

```bash
cd "$LAB"
bash experiments/wsl/download.sh qwen3
export MODEL="$QWEN3"
free -h
nvidia-smi
```

**Вариант А. Весь набор одной командой.** Подходит для длительного прогона без ручного переключения этапов.

```bash
bash experiments/run-all.sh "$MODEL" 4096 2048
```

Порядок — микробенчмарк CPU, build, verify, три серии bench, один bench-host, tune, два sweep и pack. При ошибке tune скрипт продолжит прямые замеры и вернёт ненулевой код после упаковки. При других ошибках выполнение остановится на проблемном этапе. Для полной серии на OLMoE использовать `bash experiments/run-all.sh "$OLMOE" 512 512`.

**Вариант Б. Отдельные этапы после сборки.** Выполнять последовательно, при ошибке проверить session.log до продолжения.

```bash
bash experiments/wsl/run.sh verify "$MODEL"
for i in 1 2 3; do bash experiments/wsl/run.sh bench "$MODEL" || break; done
bash experiments/wsl/run.sh bench-host "$MODEL"
bash experiments/wsl/run.sh tune "$MODEL" 4096
bash experiments/wsl/run.sh sweep "$MODEL" 2048
bash experiments/wsl/run.sh sweep "$MODEL" 2048
bash experiments/wsl/run.sh pack
```

| Этап | Что измеряется | Как читать |
|---|---|---|
| bench | Upstream и Routes в порядке A/B/B/A. Четыре одновременных запроса по 64 токена, первые 16 исключаются. Кеш 512 МиБ, доля CPU 0,5 | В summary.csv больше tps и меньше p95_ms лучше. Сопоставить разброс повторов с эффектом патча. При разных хешах ответов нагрузка различается. Одинаковые хеши не гарантируют одинаковые батчи |
| bench-host | Тот же тест с `LLAMA_MOE_CACHE_IN_GRAPH=0` | Ожидается False. Сравнивать A и B внутри режима. Одна серия служит контролем, при интересном эффекте повторить |
| tune | Один запрос, шесть калибровок. На совместимом пути CUDA проверка нуля и положительной доли без трассировки | Искать without tracing и recommended. Если прогноз выбрал ноль, тюнер проверяет и лучшую положительную долю. Она должна обогнать ноль более чем на 5%. При отклонённой подгонке рекомендацию не использовать |
| sweep | Исходный upstream без Routes. Две трассы и 28 прогонов без трассировки, 48 фиксированных входных токенов, 16 шагов прогрева | Для единицы 2048 размеры кеша составляют 2048, 4096 и 6144 МиБ. Сравнить штатную сетку с 1/3 и 2/3 на среднем размере. Проверить выбор первой серии на второй. В predictions.csv брать valid=True, смотреть measured.csv и validate.csv |

Число 4096 ограничивает рекомендацию tune в МиБ. Калибровка может занять больше памяти. Число 2048 задаёт единицу sweep. При нехватке VRAM повторить обе серии с 1024. Для сопоставления tune и sweep использовать одинаковый размер кеша и учитывать различие входных данных. Эти параметры не меняют фиксированные 512 МиБ в bench. Временное расхождение хешей на разных долях проверить точным повтором.

## 8. Qwen4-35B-A3B на 12 ГБ VRAM

Этот сценарий пока экспериментальный. Размер двух частей на диске не равен объёму одновременно занятых RAM и VRAM. Код [Qwen4](https://github.com/ggml-org/llama.cpp/blob/0c4e8c850d34eaa7e6db4760ed764a3ade667f28/src/models/qwen4exp.cpp#L204-L224) помечает таблицу PLE для ленивого чтения. [Загрузчик](https://github.com/ggml-org/llama.cpp/blob/0c4e8c850d34eaa7e6db4760ed764a3ade667f28/src/llama-model-loader.cpp#L1596-L1618) может отобразить её в память отдельно при `-lm none`. Страницы PLE по-прежнему занимают память по мере обращения. На конкретном ПК запуск не гарантирован.

```bash
cd "$LAB"
bash experiments/wsl/download.sh qwen4
ls -lh "$MODEL_DIR/qwen4/"
free -h
nvidia-smi
mkdir -p "$WORK/results"
Q4LOG=$(mktemp -d "$WORK/results/qwen4-XXXXXX")
"$SERVER" -m "$QWEN4" -ngl 99 -cmoe -nr -lm none --lazy-mode on \
  --moe-cache-mib 512 --moe-cache-cpu-share 0.5 \
  -t 4 -tb 4 -c 2048 -np 1 --host 127.0.0.1 --port 8080 \
  2>&1 | tee "$Q4LOG/server.log"
```

Обе части держать рядом с исходными именами. Указывать первую часть. Проверить загрузку обеих частей, строку `per_layer_token_embd.weight` с `lazy read enabled`, доступную память и ответ по HTTP из раздела 6. Остановить сервер Ctrl+C. При нехватке RAM попробовать вручную заменить `-lm none` на `-lm mmap`. В этой версии mmap для экспертов отключает графовый путь CUDA. Такой прогон пометить отдельно. При нехватке VRAM сначала закрыть другие приложения на GPU. Уменьшение кеша не освобождает память под исходные веса экспертов на хосте.

Только если обычный режим `-lm none` стабилен без активного swap, перейти к короткому тесту с четырьмя запросами. Переменная ниже включает ленивое чтение у серверов только на время команды.

```bash
cd "$LAB"
LLAMA_ARG_LAZY_MODE=on bash experiments/wsl/run.sh verify "$QWEN4"
LLAMA_ARG_LAZY_MODE=on bash experiments/wsl/run.sh bench "$QWEN4"
```

При успешном bench можно повторить и отдельно попробовать `LLAMA_ARG_LAZY_MODE=on bash experiments/wsl/run.sh tune "$QWEN4" 1024`. Сначала следить за памятью. Не начинать с run-all. Sweep использует собственную программу на C++ со стандартным lazy_mode, параметры серверного CLI туда не передаются. Перед сравнением проверить режим PLE в sweep.log. Задержки подгрузки PLE могут исказить вывод о политике MoE.

## 9. Работа с отдельными ветками

Общий набор из раздела 7 генерирует CPU-варианты внутри микробенчмарка. Сервер trial в нём содержит Routes и тюнер. Чтобы замерить только пропуск квантизации неактивных строк CPU на полном инференсе, нужна отдельная сборка. Существующий полный клон позволяет создать дополнительные рабочие каталоги без повторного скачивания истории. Выполнить один раз. После этого переходить между каталогами через cd.

```bash
cd "$LAB"
git fetch origin
git worktree add --detach "$HOME/llama-mmid" origin/cpu-mmid-skip-inactive
git worktree add --detach "$HOME/llama-rtx" origin/moe-cache-rtx
git worktree list
```

Каталоги привязаны к конкретным коммитам. Перед разработкой создать в нужном каталоге собственную ветку через `git switch -c имя-ветки`. Обновление origin само по себе не меняет эти каталоги. Для повторного замера на новой версии сначала проверить git status, базу скриптов и ревизии сравниваемых веток.

**[CPU](https://github.com/simply-mike/llama.cpp/blob/cpu-mmid-skip-inactive/EXPERIMENTS.md).** Сравнивается upstream с пропуском неактивных строк down. Gate остаётся отдельной гипотезой микробенчмарка.

```bash
cd "$HOME/llama-mmid"
bash experiments/run.sh cpu
bash experiments/run.sh build
bash experiments/run.sh bench "$OLMOE"
bash experiments/run.sh bench "$QWEN3"
```

Результаты находятся в `~/llama-mmid/build-mmid-lab/0c4e8c850/results`. Проверить ненулевую работу экспертов на CPU в серверных логах. Ускорение ядра само по себе не доказывает прирост токенов/с.

**[RTX](https://github.com/simply-mike/llama.cpp/blob/moe-cache-rtx/EXPERIMENTS.md).** Для изолированной разработки Routes и тюнера. Если нужен только замер опубликованной версии, достаточно раздела 7.

```bash
cd "$HOME/llama-rtx"
bash experiments/wsl/run.sh build
bash experiments/wsl/run.sh verify "$QWEN3"
bash experiments/wsl/run.sh bench "$QWEN3"
bash experiments/wsl/run.sh pack
cd "$LAB"
```

Рабочие каталоги имеют собственные сборки и результаты. Общий pack не забирает данные из соседних каталогов.

## 10. Что сохранить и передать

Каждый этап создаёт отдельный каталог. Архив pack включает **все** запуски данной базы в текущем клоне, включая предыдущие модели, и перезаписывает results-wsl.tar.gz. До нового прогона сохранить копию. При необходимости создать архив даже после прерванной серии.

```bash
cd "$LAB"
find "$WORK/results" -name summary.csv -o -name measured.csv -o -name validate.csv
grep -H 'look up and fill the cache within the graph' "$WORK"/results/tune-*/tune/verify-*.log
bash experiments/wsl/run.sh pack
tar -tzf results-wsl.tar.gz | head -30
cp results-wsl.tar.gz "$HOME/moe-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S).tar.gz"
explorer.exe .
```

Если tune ещё не запускался или не дошёл до проверки, grep может не найти файлов. Для CPU-ветки отдельно выполнить следующий блок после её тестов.

```bash
cd "$HOME/llama-mmid"
tar -C build-mmid-lab/0c4e8c850 -czf "$HOME/mmid-$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S).tar.gz" results
cd "$LAB"
```

Перед отправкой просмотреть логи на личные пути, сведения о системе и тексты запросов. В общий архив не попадают модели, бинарники, .mct и .trace. Для анализа приложить архив, название GGUF, точную модель RTX и CPU, версию драйвера, объём RAM в WSL, выбранные лимиты tune/sweep и информацию о подкачке. Отметить ручные изменения параметров и неполные серии.

## 11. Если что-то пошло не так

| Симптом | Что проверить |
|---|---|
| nvidia-smi работает, nvcc отсутствует | Проверить PATH и установку Toolkit в текущем дистрибутиве WSL. После смены Toolkit собирать в свежем каталоге |
| Ошибка AMX в amxtileintrin.h при компиляции internal-ops.cu | Записать версии nvcc и g++, свериться с [PR #34991](https://github.com/ggml-org/llama.cpp/pull/34991). Исправление сборки должно быть одинаковым у base и trial |
| Процесс завершился с Killed | Проверить `free -h` и `dmesg -T \| tail -50` на OOM. Закрыть лишние процессы, проверить лимит WSL. Начать с OLMoE |
| CUDA out of memory | Проверить nvidia-smi, освободить VRAM, снизить единицу sweep. Для ручного сервера уменьшить контекст или кеш. Зафиксировать изменение |
| Не совпал replay или нет промахов на CPU | Проверить модель, размер кеша, свежесть trial и лог verify-trial-4.log. Сохранить проблемный прогон до дальнейших тестов |
| Не удалось подобрать share | Проверить session.log и логи калибровки. Использовать прямой sweep, отбросить прогнозы с valid=False |
| Выходные хеши или скорость плавают | Повторить без фоновой нагрузки. Проверить swap, температурные ограничения GPU, одинаковый режим графа и модель. Для сравнения долей опираться на фиксированные токены |

После воспроизводимого эффекта отдельно снять профиль CPU FFN, передач и ожиданий в Nsight Systems. Итоговые замеры проводить без профилировщика. Автоматической онлайн-балансировки CPU/GPU в этих ветках пока нет.
