# Diário de progresso

Registro do monitoramento viário. As entradas abaixo do marcador LOG são acrescentadas pelos scripts. O restante acompanha os marcos de implementação.

## Status

- [x] Fase 1 — código, Docker Compose, configuração e documentação inicial
- [x] Validação da GPU dentro do container
- [x] Vídeos em `data/raw_videos/` e script 01 (pré-rótulos automáticos)
- [ ] Conferência humana caixa a caixa dos rótulos de `test/` — não foi feita; o mAP usa a pré-anotação do YOLO11s COCO
- [x] Calibração web das ROIs nos quatro turnos de teste
- [x] Script 03 sobre o dataset real (462 imagens, sem vazamento)
- [x] Script 04 — zero-shot, fine-tuning e `models/best.pt`
- [x] Script 05 — contagem nos quatro turnos; plano semafórico só na madrugada
- [x] Script 06 — gráficos, heatmaps, recortes e vídeo demo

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

## Resultado final em 2026-12-06

O pipeline foi executado de ponta a ponta nos nove vídeos locais. A entrega para leitura é estática: `README.md`, `docs/00` a `docs/04`, `models/best.pt`, `models/best.onnx` e a pasta `outputs/`. Nada precisa permanecer rodando na hora da apresentação. O demo é o arquivo `outputs/demo_video/demo_final.mp4` (H.264, 1920×1080, 52 s, 13,6 MB).

### O que ficou medido nos quatro turnos

Cada vídeo de teste tem cerca de 300 s a 59,94 fps. A máscara removeu detecções em todos eles (971 de manhã, 2490 ao meio-dia, 1297 no fim de tarde, 2149 na madrugada). Veículos únicos com a base dentro da ROI:

| turno | carro | moto | pesado | UCP única via A | UCP única via B |
| --- | --- | --- | --- | --- | --- |
| manhã | 496 | 0 | 210 | 879,5 | 141,5 |
| meio-dia | 518 | 0 | 312 | 1085,0 | 213,0 |
| fim de tarde | 412 | 0 | 148 | 617,5 | 164,5 |
| madrugada | 363 | 0 | 40 | 301,0 | 162,0 |

Não há moto única dentro das ROIs desses quatro vídeos. No teste anotado também há 0 caixas de moto. A classe existe no treino (5 caixas) e na validação (2 caixas), em volume pequeno demais para um mAP de moto.

### O que não fechou

O plano adaptativo exige um ciclo semafórico, e o ciclo só começa quando a via A passa a verde. Isso ocorreu só na madrugada: 8 ciclos fechados, ciclo médio de 31,0 s, verde fixo A 18,2 s e B 0,4 s, proposta 11,9 s e 6,7 s, redução estimada de 97,3% do verde ocioso. A demanda do ciclo (33 + 18,6 UCP) ficou acima do limiar de 4 UCP, então o modo noturno sob demanda não foi recomendado.

Nos outros turnos o `frame_log.csv` mostra a causa, sem completar o plano:

- Manhã e meio-dia: estado da via A desconhecido em 100% dos frames. O recorte HSV das lentes não passou do limiar de cor.
- Fim de tarde: 55,1% vermelho, 33,0% amarelo, 12,0% desconhecido e 0% verde. Sem verde não há borda de subida e o ciclo não abre.

Há quatro retângulos de semáforo calibrados por turno. A leitura usa só o índice 0 na via A e o índice 1 na via B. Os outros dois ficam gravados e não entram no voto.

### Como o mAP deve ser lido

O campeão copiado para `models/best.pt` é o YOLO11s fine-tuned (mAP@0.5:0.95 de 0,577 no teste, contra 0,508 do YOLO11n). O zero-shot do YOLO11s COCO marca 0,993 no mesmo teste. Esse número não significa que o peso COCO seja um sistema melhor para a rua: o ground truth do teste é a pré-anotação do próprio YOLO11s, sem revisão humana caixa a caixa. O detalhe está em `docs/03_TREINAMENTO_E_AVALIACAO.md`. A contagem de tráfego e o demo usam o fine-tuned, como o protocolo de campeão entre os modelos treinados pedia.

### Incidentes já resolvidos antes deste resultado

O download do `yolo11s.pt` falhou porque a imagem não tinha `curl`. A pré-rotulagem de 1899 frames estourou o limite de arquivos abertos e passou a ir em lotes de 64. O fine-tuning terminou, mas a cópia do campeão quebrou ao ler vetores NumPy do Ultralytics; a avaliação foi refeita com `--skip-train` e gravou `models/best.pt`. O primeiro salvamento das ROIs no navegador respondia 422 porque o processo antigo não tinha o código corrigido; depois do reinício do calibrador, os cinco turnos ficaram com máscara, via A, via B e quatro semáforos.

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

### 2026-12-06 18:02 — Script 03 — auditoria dos dados

Comando: `docker compose run --rm vc-app python src/03_prepare_and_audit_data.py --config config.yaml`.

Resultado: sem pendências estruturais. Imagens no dataset: 462. Vídeos brutos visíveis: 9. Detalhe em `docs/02_DADOS_E_PREPROCESSAMENTO.md`.

### 2026-12-06 18:02 — Script 03 — auditoria dos dados

Comando: `docker compose run --rm vc-app python src/03_prepare_and_audit_data.py --config config.yaml`.

Resultado: sem pendências estruturais. Imagens no dataset: 462. Vídeos brutos visíveis: 9. Detalhe em `docs/02_DADOS_E_PREPROCESSAMENTO.md`.

### 2026-12-06 18:12 — Script 04 — treino e avaliação

Comando: `docker compose run --rm vc-app python src/04_train_and_eval.py --config config.yaml`.

Modelos concluídos: 2. Campeão: nenhum. Falhas: 2.

### 2026-12-06 18:45 — Script 04 — treino e avaliação

Comando: `docker compose run --rm vc-app python src/04_train_and_eval.py --config config.yaml`.

Modelos concluídos: 2. Campeão: nenhum. Falhas: 2.

### 2026-12-06 18:50 — Script 04 — treino e avaliação

Comando: `docker compose run --rm vc-app python src/04_train_and_eval.py --config config.yaml`.

Modelos concluídos: 4. Campeão: yolo11s fine-tuned. Falhas: 1.

### 2026-12-06 19:51 — Script 05 — inferência e plano semafórico

Comando: `docker compose run --rm vc-app python src/05_infer_and_analyze.py --config config.yaml`.

Vídeos: 4. Ciclos fechados: 8. Tabelas em `outputs/metrics/shift_summary.csv`, `cycle_metrics.csv` e `adaptive_plan.json`.

### 2026-12-06 20:00 — Script 06 — visuais e demo

Comando: `docker compose run --rm vc-app python src/06_generate_visuals_and_demo.py --config config.yaml`.

Evidências geradas: 12. Pendências: 0.

### 2026-12-06 20:04 — Script 03 — auditoria dos dados

Comando: `docker compose run --rm vc-app python src/03_prepare_and_audit_data.py --config config.yaml`.

Resultado: sem pendências estruturais. Imagens no dataset: 462. Vídeos brutos visíveis: 9. Detalhe em `docs/02_DADOS_E_PREPROCESSAMENTO.md`.

### 2026-12-06 20:10 — Relato final para a avaliação

Os documentos `docs/00` a `docs/04` foram alinhados ao resultado real. O plano semafórico numérico fica restrito à madrugada. Manhã e meio-dia não tiveram cor de semáforo. O fim de tarde não teve verde. A contagem, a máscara, os gráficos, os heatmaps, os recortes e o demo cobrem os quatro turnos. O mAP zero-shot do YOLO11s é explicado como concordância com o próprio pré-rótulo.
<!-- /LOG -->
