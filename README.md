# DZ1 — MobileNetV3 Small + KServe V2

Небольшой CPU-сервис классификации изображений на ONNX Runtime, реализующий HTTP API KServe Open Inference Protocol V2.

## Что реализовано

- `GET /v2` — metadata сервера.
- `GET /v2/health/live` — liveness.
- `GET /v2/health/ready` — readiness.
- `GET /v2/models/{model_name}` — metadata модели.
- `GET /v2/models/{model_name}/ready` — readiness модели.
- `POST /v2/models/{model_name}/infer` — инференс.
- Docker multi-stage image, запуск не от root.
- GitHub Actions: тесты, сборка и публикация в Docker Hub.
- Locust load test.

> Контракт: вход — один FP32 тензор NCHW `[N, 3, 224, 224]`, значения ожидаются предварительно нормализованными как для ImageNet. Выход — FP32 scores размерности `[N, 1000]`. Сервис возвращает оценки классов, а не текстовые названия ImageNet.

## 1. Локальный запуск без Docker

Требуется Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_model.py
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

Проверка:

```bash
curl http://localhost:8080/v2
curl http://localhost:8080/v2/health/ready
curl http://localhost:8080/v2/models/mobilenetv3-small
```

## 2. Docker

```bash
docker build -t dz1-mobilenetv3-kserve:local .
docker run --rm -p 8080:8080 dz1-mobilenetv3-kserve:local
```

Образ скачивает ONNX-модель из Hugging Face во время сборки и проверяет SHA256. Используется ONNX-файл MobileNetV3 Small размером около 10,2 MB. Размер итогового образа проверьте:

```bash
docker image ls dz1-mobilenetv3-kserve
docker image inspect dz1-mobilenetv3-kserve:local --format='{{.Size}}'
```

Критерий — менее 1 GB (значение `Size` в байтах).

## 3. Тесты

```bash
pip install -r requirements-dev.txt
pytest -q
```

Тесты подменяют модельный runtime и проверяют API/валидацию без скачивания весов.

## 4. Пример inference-запроса

В JSON поле `data` должно содержать `N*3*224*224` чисел. Для реального изображения сначала выполните resize 224×224, преобразуйте RGB в float32, масштабируйте в `[0,1]`, затем нормализуйте каналы ImageNet: mean `[0.485,0.456,0.406]`, std `[0.229,0.224,0.225]`, и переставьте оси HWC → CHW.

Для smoke-test (нулевой тензор; не является корректной предобработкой изображения):

```bash
python - <<'PY'
import json
body = {"id":"smoke","inputs":[{
  "name":"input","shape":[1,3,224,224],"datatype":"FP32",
  "data":[0.0]*(3*224*224)
}]}
open("/tmp/infer.json","w").write(json.dumps(body))
PY
curl -sS -X POST \
  http://localhost:8080/v2/models/mobilenetv3-small/infer \
  -H 'Content-Type: application/json' \
  --data-binary @/tmp/infer.json
```

## 5. GitHub → Docker Hub CI/CD

1. Создайте пустой репозиторий GitHub и отправьте туда содержимое проекта.
2. Создайте публичный репозиторий Docker Hub, например `dz1-mobilenetv3-kserve`.
3. В Docker Hub создайте Access Token с правами Read/Write.
4. В GitHub откройте **Settings → Secrets and variables → Actions → New repository secret**.
5. Добавьте:
   - `DOCKERHUB_USERNAME` — логин Docker Hub.
   - `DOCKERHUB_TOKEN` — созданный Access Token.
6. Сделайте push в `main`. Workflow сначала запустит тесты, затем соберёт и опубликует образ.
7. В Docker Hub убедитесь, что репозиторий Public и появился тег `latest`.

Команды Git:

```bash
git init
git add .
git commit -m "Implement MobileNetV3 KServe V2 inference service"
git branch -M main
git remote add origin https://github.com/<GITHUB_USER>/<REPO>.git
git push -u origin main
```

После публикации:

```bash
docker pull <DOCKERHUB_USER>/dz1-mobilenetv3-kserve:latest
docker run --rm -p 8080:8080 <DOCKERHUB_USER>/dz1-mobilenetv3-kserve:latest
```

## 6. Нагрузочное тестирование (дополнительный балл)

Установите Locust локально:

```bash
pip install locust
TARGET=http://localhost:8080 USERS=8 SPAWN_RATE=2 DURATION=60s bash scripts/run_loadtest.sh
```

Или откройте UI:

```bash
locust -f loadtest/locustfile.py --host http://localhost:8080
```

Сохраняются `loadtest/results_stats.csv`, `loadtest/results_failures.csv` и `loadtest/results_exceptions.csv`. В отчёт внесите конфигурацию машины, число пользователей, длительность, RPS, median/p95 latency, число ошибок и графики. Не указывайте результаты до фактического запуска теста.

## 7. Ресурсы контейнера

Рекомендуемый тест в лимитах задания:

```bash
docker run --rm -p 8080:8080 --cpus=4 --memory=16g \
  <DOCKERHUB_USER>/dz1-mobilenetv3-kserve:latest
```

## 8. Зависимости и допуск SBOM

В условии явно перечислены `fastapi`, `uvicorn`, `grpcio`, `onnx`, `safetensors`, но данный CPU-инференс использует также `onnxruntime` и `numpy`. До автоматической проверки согласуйте расширение allowlist/SBOM на `onnxruntime` и `numpy`. `httpx` и `pytest` нужны только в CI и не входят в production-образ.

## 9. Важные замечания по контракту

- Tensor input использует JSON representation KServe V2: `name`, `shape`, `datatype`, `data`.
- Не передавайте изображения как произвольный multipart upload: этот сервис принимает числовой тензор.
- Для production-grade строгой совместимости стоит дополнительно прогнать официальный KServe V2 conformance suite; данный проект реализует основной HTTP inference subset, необходимый для указанного задания.
- URL и SHA256 модели зафиксированы в `scripts/download_model.py`; при смене артефакта обновите оба значения.
