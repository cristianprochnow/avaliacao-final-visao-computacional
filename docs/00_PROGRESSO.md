# Diário de progresso

Registro do monitoramento viário. As entradas abaixo do marcador LOG são acrescentadas pelos scripts. O restante acompanha os marcos de implementação.

## Status

- [x] Fase 1 — código, Docker Compose, configuração e documentação inicial
- [x] Validação da GPU dentro do container
- [ ] Checkpoint humano 1 — vídeos em `data/raw_videos/` e script 01
- [ ] Conferência humana dos rótulos, com prioridade para `test/`
- [ ] Checkpoint humano 2 — calibração web das ROIs (script 02)
- [ ] Script 03 sobre o dataset real
- [ ] Script 04 — zero-shot, fine-tuning e exportação
- [ ] Script 05 — inferência, UCP e plano adaptativo
- [ ] Script 06 — gráficos, heatmaps, recortes e vídeo demo

## 2026-12-05 — Implementação da Fase 1

### O quê

Foi montada a árvore do projeto, a imagem PyTorch CUDA 12.4 e os scripts `01` a `06`, com a lógica de UCP, a máscara do Jason, o semáforo HSV e o calibrador em HTML5.

### Como

A imagem parte de `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`. O `pip` instala as bibliotecas de `requirements.txt` e o build falha se a versão do torch CUDA for trocada. O `compose.yaml` reserva uma GPU NVIDIA, define `shm_size: 8gb` e monta código, dados, modelos, runs, outputs e docs. O volume `vc_model_cache` guarda pesos baixados e caches em `/cache`.

O entrypoint lê o UID e o GID do `config.yaml` montado e executa o comando com `runuser`. Arquivos criados nos bind mounts ficam com o dono do projeto.

### Por quê

O host não entra no caminho de execução do pipeline. Sem `shm_size`, o DataLoader do PyTorch emite `Bus error`. Sem o drop de privilégio, o dataset e os gráficos nasceriam como root. Sem o volume de cache, cada container baixaria de novo o YOLO11.

### Decisões já fechadas no código

- Três classes: `0 carro`, `1 moto`, `2 pesado`. COCO `2→0`, `3→1`, `5→2`, `7→2`. `person` fica de fora.
- Extração a 0,75 fps, JPEG qualidade 88, alvos de 320 e 70 frames, 18 frames por vídeo de teste.
- ByteTrack com `track_buffer: 60`.
- Semáforo por HSV na escala do OpenCV, com voto e histerese. YOLO não lê a lente.
- AdamW com `lr0: 0.0005` explícito, cosseno, patience 15, AMP, batch 16, imgsz 640, seed 42.
- O zero-shot não chama `model.val()` no `data.yaml` local.

## Validação de ambiente

<!-- GPU -->
Medido em 2026-12-05, depois de `docker compose build` e `docker compose run --rm vc-app`.

| verificação | resultado |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3060, 12288 MiB, driver 595.99.02 |
| `torch.cuda.is_available()` | `True` |
| `torch.cuda.get_device_name(0)` | NVIDIA GeForce RTX 3060 |
| torch / CUDA | 2.5.1+cu124 / 12.4 |
| usuário do processo | uid 1000 (`vcuser`), o mesmo dono de `config.yaml` |
| `/dev/shm` | 8.0G |
| Ultralytics / OpenCV / ONNX | 8.3.49 / 4.10.0 / 1.17.0 |

`--help` e `--self-test` passaram nos scripts 01 a 06. O self-test cobre amostragem, remapeamento COCO, reescrita das ROIs, auditoria sintética, mAP, ciclo semafórico, HSV e o heatmap com a máscara zerada.

Dois ajustes saíram dessa validação, ainda sem vídeo:

- O Python da imagem é 3.11. Uma f-string do script 04 com barra invertida dentro da expressão não compilava. A expressão foi tirada da f-string.
- O calibrador recusava um retângulo de semáforo cujos cantos vinham fora de ordem. Agora ordena os cantos e só rejeita span menor que 0,0001.

O servidor do script 02 respondeu em `127.0.0.1:8080` com a página e com `/api/bootstrap` (vídeos vazios, turnos `default` até `madrugada`). O clique no canvas não foi exercido num navegador do host.

Os scripts 03 e 06 rodaram sobre a árvore vazia, gravaram `docs/02` e `docs/04` sem métrica inventada e saíram com código 1, porque ainda não há MP4 nem dataset.
<!-- /GPU -->

## Próximos passos

1. Colocar os MP4 conforme `data/raw_videos/README.md`.
2. Rodar o script 01 e revisar os rótulos, começando por `data/dataset_yolo/labels/test/`.
3. Abrir `http://localhost:8080`, marcar máscara, via A, via B e lentes, e salvar o `default` e os overrides de turno.
4. Rodar os scripts 03, 04, 05 e 06, nesta ordem.

<!-- LOG -->

### 2026-12-05 12:52 — Script 03 — auditoria dos dados

Comando: `docker compose run --rm vc-app python src/03_prepare_and_audit_data.py --config config.yaml`.

Resultado: com pendências. Imagens no dataset: 0. Vídeos brutos visíveis: 0. Detalhe em `docs/02_DADOS_E_PREPROCESSAMENTO.md`.

### 2026-12-05 12:52 — Script 06 — visuais e demo

Comando: `docker compose run --rm vc-app python src/06_generate_visuals_and_demo.py --config config.yaml`.

Evidências geradas: 0. Pendências: 10.

### 2026-12-05 17:17 — Script 01 — extração e pré-rotulagem

Comando de referência: `docker compose run --rm vc-app python src/01_extract_and_prelabel.py --config config.yaml`.

train: 320 frames, background 2 (0.6%), seleção poucos_negativos
val: 70 frames, background 0 (0.0%), seleção poucos_negativos
test: 72 frames, background 5 (6.9%), seleção test_principal/cruzamento_principal_fim_tarde.mp4:poucos_negativos:18;test_principal/cruzamento_principal_madrugada.mp4:ok:18;test_principal/cruzamento_principal_manha.mp4:poucos_negativos:18;test_principal/cruzamento_principal_meio_dia.mp4:ok:18

Dataset: `/app/data/dataset_yolo`. Manifesto: `data/dataset_yolo/manifest.csv`.
Os rótulos são pré-anotações do YOLO11s COCO. A conferência humana, com prioridade para `test/`, vem antes do treino.
<!-- /LOG -->
