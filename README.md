# Monitoramento viário e otimização semafórica adaptativa

Vídeo do GTA VI no lugar do laço indutivo. O sistema conta carro, moto e pesado, lê o semáforo pela cor da lente, mede o verde que abre para a via vazia e propõe um split proporcional à demanda em UCP.

O pipeline inteiro roda em Docker Compose com a GPU NVIDIA. Não é preciso instalar Python nem ffmpeg no host.

## Problema

Um ciclo fixo dá o mesmo verde de manhã e de madrugada. Quando uma via está vazia e a outra tem fila, esse verde é tempo perdido. O projeto mede esse tempo nos quatro turnos do cruzamento principal e calcula um verde proporcional à demanda:

```text
T_verde_A = clip(T_verde_total * UCP_A / (UCP_A + UCP_B), T_min, T_max)
T_verde_B = T_verde_total - T_verde_A
```

UCP: moto 0,5, carro 1,0, pesado 2,5.

A cena é simulada (PS5, 1080p). O ensaio é *sim-to-real*: a câmera do jogo substitui o sensor de campo e permite repetir o mesmo cruzamento de dia e de noite. O personagem parado no primeiro plano (Jason) é uma oclusão estática. Uma máscara poligonal tira essa região da fila e do heatmap, e o ByteTrack guarda o id do veículo por 60 frames enquanto ele passa atrás do personagem.

## Como o sistema funciona

```text
MP4 em data/raw_videos/
        │
        ▼
01  frames a 0,75 fps + pré-rótulo YOLO11s (COCO 2, 3, 5, 7)
        │     carro ← car,  moto ← motorcycle,  pesado ← bus e truck
        ▼
    data/dataset_yolo/          conferência humana, prioridade no test/
        │
        ├── 02  canvas em http://localhost:8080
        │         máscara, via A, via B, lentes → config.yaml
        ▼
03  auditoria: caixa, background, vazamento entre splits
        ▼
04  zero-shot com remapeamento  vs  fine-tune YOLO11n e YOLO11s
        │     campeão em models/best.pt e models/best.onnx
        ▼
05  ByteTrack + máscara + HSV do semáforo
        │     UCP, verde ocioso, fila residual, split adaptativo
        ▼
06  gráficos 300 DPI, heatmaps, recortes e demo H.264 (45–60 s, < 45 MB)
```

O semáforo não é uma classe do YOLO. De dia a lente é pequena e some no céu; de noite ela compete com farol e outdoor. O script recorta o retângulo calibrado, mede verde, amarelo e vermelho no HSV do OpenCV (H de 0 a 179) e estabiliza o estado com voto e histerese.

O zero-shot não chama `val()` em cima do `data.yaml` local. Os ids do COCO não são os ids daqui. A inferência filtra as classes 2, 3, 5 e 7, remapeia, e só então entra no mesmo cálculo de mAP e F1 do modelo fine-tuned.

## Estrutura

```text
.
├── Dockerfile                          # PyTorch CUDA 12.4 + ffmpeg + dependências
├── compose.yaml                        # GPU, shm 8 GB, volumes, porta 8080
├── config.yaml                         # seed 42, ROIs, HSV, treino, UCP
├── configs/bytetrack_custom.yaml       # track_buffer 60
├── requirements.txt
├── data/
│   ├── raw_videos/                     # MP4 só locais (não vão ao Git)
│   ├── frames_raw/                     # candidatos da extração (não vão ao Git)
│   └── dataset_yolo/                   # imagens, rótulos e data.yaml (vão ao Git)
├── models/                             # best.pt e best.onnx depois do script 04
├── src/
│   ├── 01_extract_and_prelabel.py
│   ├── 02_calibrate_rois.py
│   ├── 03_prepare_and_audit_data.py
│   ├── 04_train_and_eval.py
│   ├── 05_infer_and_analyze.py
│   ├── 06_generate_visuals_and_demo.py
│   └── utils/                          # UCP, HSV, escrita dos docs
├── runs/                               # saídas brutas do Ultralytics (não vão ao Git)
├── outputs/                            # métricas, gráficos, heatmaps, demo
└── docs/                               # diário e relatórios 00 a 04
```

| Vai para o GitHub | Fica só na máquina |
| --- | --- |
| `data/dataset_yolo/`, `models/`, `outputs/`, `docs/`, `src/`, `config.yaml` | `data/raw_videos/*.mp4`, `data/frames_raw/`, `runs/`, pesos `yolo11*.pt` baixados na raiz |

O projeto usa [Git LFS](https://git-lfs.com/) para versionar arquivos maiores (configurado em `.gitattributes`, como `outputs/metrics/detections.csv`). Os demais artefatos ficam abaixo do teto de 100 MB do GitHub: o JPEG sai com qualidade 88, o demo é H.264 abaixo de 45 MB e o `best.pt` do YOLO11s fica bem abaixo desse limite.

## Pré-requisitos

- [Git LFS](https://git-lfs.com/) (para baixar os arquivos grandes versionados no repositório)
- Docker e Docker Compose v2
- Driver NVIDIA e NVIDIA Container Toolkit (CUDA 12.x)

Não instale Python, venv nem ffmpeg no host. A imagem já traz PyTorch, cuDNN, OpenCV headless, Ultralytics, ffmpeg e as bibliotecas de `requirements.txt`.

Hardware de referência deste projeto: RTX 3060 12 GB, Ryzen 5 5600, 32 GB de RAM. O treino usa batch 16, imgsz 640, workers 4 e AMP. O `shm_size` de 8 GB evita o `Bus error` do DataLoader.

## Como rodar

Se clonou o repositório antes de instalar o Git LFS, baixe os arquivos grandes primeiro:

```bash
git lfs install
git lfs pull
```

Na raiz do repositório:

```bash
docker compose build
```

Conferir a GPU:

```bash
docker compose run --rm vc-app nvidia-smi
docker compose run --rm vc-app python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Os arquivos gravados nos volumes ficam com o UID de quem é dono do `config.yaml`. Não é preciso exportar `UID` na mão.

Ajuda de cada script:

```bash
docker compose run --rm vc-app python src/01_extract_and_prelabel.py --help
docker compose run --rm vc-app python src/02_calibrate_rois.py --help
docker compose run --rm vc-app python src/03_prepare_and_audit_data.py --help
docker compose run --rm vc-app python src/04_train_and_eval.py --help
docker compose run --rm vc-app python src/05_infer_and_analyze.py --help
docker compose run --rm vc-app python src/06_generate_visuals_and_demo.py --help
```

Testes de lógica, sem vídeo e sem baixar peso:

```bash
docker compose run --rm vc-app python src/01_extract_and_prelabel.py --self-test
docker compose run --rm vc-app python src/02_calibrate_rois.py --self-test
docker compose run --rm vc-app python src/03_prepare_and_audit_data.py --self-test
docker compose run --rm vc-app python src/04_train_and_eval.py --self-test
docker compose run --rm vc-app python src/05_infer_and_analyze.py --self-test
docker compose run --rm vc-app python src/06_generate_visuals_and_demo.py --self-test
```

### Caminho A — do MP4 ao vídeo demo

1. Coloque os vídeos como em `data/raw_videos/README.md`. Um cruzamento por split. Os quatro clipes de teste precisam do token `manha`, `meio_dia`, `fim_tarde` ou `madrugada` no nome.

2. Extraia e pré-rotule. A primeira execução baixa `yolo11s.pt` para o volume de cache.

```bash
docker compose run --rm vc-app python src/01_extract_and_prelabel.py --config config.yaml
```

`--dry-run` só lista duração e quantidade de frames, sem GPU.

3. Confira os `.txt` em `data/dataset_yolo/labels/`, com prioridade para `test/`. Apague caixa errada e inclua a que o pré-rótulo perdeu antes do treino.

4. Calibre as ROIs no navegador:

```bash
docker compose run --rm --service-ports vc-app python src/02_calibrate_rois.py --config config.yaml
```

Ou, em primeiro plano:

```bash
docker compose --profile calibrator up calibrator
```

Abra `http://localhost:8080`. Escolha o vídeo e o turno, desenhe a máscara do Jason, a via A, a via B e os retângulos das lentes. Salvar grava coordenadas de 0 a 1 no `config.yaml`. Um turno sem override herda o `default`. Para ver as formas sem subir o servidor:

```bash
docker compose run --rm vc-app python src/02_calibrate_rois.py --preview
```

Os PNG saem em `outputs/metrics/roi_previews/`.

5. Audite, treine, infira e gere os visuais:

```bash
docker compose run --rm vc-app python src/03_prepare_and_audit_data.py --config config.yaml
docker compose run --rm vc-app python src/04_train_and_eval.py --config config.yaml
docker compose run --rm vc-app python src/05_infer_and_analyze.py --config config.yaml
docker compose run --rm vc-app python src/06_generate_visuals_and_demo.py --config config.yaml
```

O script 04 treina YOLO11n e YOLO11s por até 100 épocas, com parada após 15 épocas sem melhora na validação. Na RTX 3060 isso é a etapa longa. O campeão é quem tem o maior mAP@0.5:0.95 no teste, pelo critério comum do script, e é copiado para `models/best.pt` e `models/best.onnx`.

O script 05 percorre os quatro vídeos de `test_principal/`. Sem máscara, vias e lentes no config, ele para e pede a calibração. O script 06 grava o demo em H.264 (`yuv420p`, CRF 24, faststart) e sobe o CRF se o arquivo passar de 45 MB.

### Caminho B — reavaliar sem os MP4

Com o `data/dataset_yolo/` já versionado, a auditoria e o treino não precisam dos vídeos brutos:

```bash
docker compose build
docker compose run --rm vc-app python src/03_prepare_and_audit_data.py --config config.yaml
docker compose run --rm vc-app python src/04_train_and_eval.py --config config.yaml
```

Inferência, heatmap e demo continuam pedindo os MP4 de `test_principal/` e as ROIs, porque dependem do vídeo contínuo e da geometria do cruzamento.

## Onde olhar o resultado

| Documento | Conteúdo | Quem escreve |
| --- | --- | --- |
| [docs/00_PROGRESSO.md](docs/00_PROGRESSO.md) | diário, status e comandos | implementação e scripts |
| [docs/01_ARQUITETURA_E_DECISOES.md](docs/01_ARQUITETURA_E_DECISOES.md) | Docker, classes, Jason, HSV, plano | arquitetura |
| [docs/02_DADOS_E_PREPROCESSAMENTO.md](docs/02_DADOS_E_PREPROCESSAMENTO.md) | frames, classes, ROIs, aumentos | script 03 |
| [docs/03_TREINAMENTO_E_AVALIACAO.md](docs/03_TREINAMENTO_E_AVALIACAO.md) | zero-shot, fine-tune, FPS, VRAM | script 04 |
| [docs/04_ANALISE_SEMAFORICA_E_RESULTADOS.md](docs/04_ANALISE_SEMAFORICA_E_RESULTADOS.md) | UCP, ocioso, plano, links | script 06 |

Artefatos, depois das execuções correspondentes:

- `models/best.pt`, `models/best.onnx`
- `outputs/metrics/` — CSV de ciclos, `detection_comparison.json`, `adaptive_plan.json`
- `outputs/charts/` — mix, UCP, verde ocioso, métricas de detecção
- `outputs/heatmaps/` — geral e só pesados, com a máscara zerada
- `outputs/error_analysis/` — baixa confiança, falso positivo efêmero, caso difícil
- `outputs/demo_video/demo_final.mp4`

## Classes e config

| id | classe | COCO |
| --- | --- | --- |
| 0 | carro | 2 |
| 1 | moto | 3 |
| 2 | pesado | 5 e 7 |

`person` (COCO 0) não é rotulado. A seed é 42. Hiperparâmetros, faixas HSV e limites do verde (`T_min` 10 s, `T_max` 60 s) estão no `config.yaml`.

## Problemas comuns

- `torch.cuda.is_available()` falso: o Container Toolkit não entregou a GPU ao Compose. Confira `nvidia-smi` no host e o bloco `deploy` do `compose.yaml`.
- `Bus error` no treino: o serviço precisa de `shm_size: 8gb`.
- Arquivo criado como root: o entrypoint não conseguiu ler o dono de `config.yaml`. O arquivo precisa existir e pertencer ao seu usuário.
- Porta 8080 fechada: use `docker compose run --service-ports` ou o profile `calibrator`. Sem `--service-ports`, o `run` não publica porta.
- Script 05 recusa as ROIs: a máscara, as duas vias e ao menos uma lente precisam estar salvas para o turno daquele arquivo, ou herdadas do `default`.
