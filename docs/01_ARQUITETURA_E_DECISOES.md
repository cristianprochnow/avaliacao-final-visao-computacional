# Arquitetura e decisões

## Problema

O semáforo de tempo fixo abre verde para uma via vazia enquanto a via conflitante acumula fila. O projeto mede essa ociosidade em vídeo e propõe um split proporcional à demanda, em UCP (unidade de carro de passeio).

A cena é o GTA VI, gravado no PS5 em 1080p. É um ensaio *sim-to-real*: a câmera do jogo substitui o laço indutivo e deixa repetir manhã, meio-dia, fim de tarde e madrugada no mesmo cruzamento. O que se transfere para a rua é o método (detector, rastreamento, leitura de cor e a conta do verde), não um peso treinado só no jogo.

## Arquitetura

Tudo que transforma vídeo em número roda no container `vc-app`. O host contribui com Docker, o driver NVIDIA e os arquivos montados.

```text
MP4 locais
    │
    ▼
01 extração 0,75 fps + YOLO11s COCO (classes 2, 3, 5, 7)
    │
    ▼
dataset YOLO  (carro, moto, pesado)  +  conferência humana
    │
    ├── 02 calibrador web :8080  →  config.yaml (ROIs normalizadas)
    │
    ▼
03 auditoria de split, caixas e vazamento
    │
    ▼
04 zero-shot remapeado  vs  fine-tune YOLO11n e YOLO11s
    │
    ▼
models/best.pt + best.onnx
    │
    ▼
05 ByteTrack + máscara do Jason + HSV do semáforo
    │
    ▼
UCP, verde ocioso, fila residual, split adaptativo
    │
    ▼
06 gráficos, heatmaps, recortes e demo H.264
```

O `config.yaml` é a única fonte de seed, caminhos, ROIs, faixas HSV, UCP e hiperparâmetros. O `configs/bytetrack_custom.yaml` fixa o `track_buffer` em 60. Na execução, esse arquivo é mesclado com o `bytetrack.yaml` da versão instalada do Ultralytics, para um campo novo da biblioteca não quebrar o tracker, sem abrir mão dos 60 frames.

## Docker e GPU

| Peça | Escolha |
| --- | --- |
| Imagem | `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` |
| GPU | `deploy.resources.reservations.devices` com `driver: nvidia`, `count: 1`, `capabilities: [gpu]` |
| Memória compartilhada | `shm_size: 8gb` |
| Cache | volume `vc_model_cache` em `/cache` (`YOLO_CONFIG_DIR`, `TORCH_HOME`, `MPLCONFIGDIR`) |
| Usuário | entrypoint desce para o UID:GID dono de `config.yaml` |
| Calibrador | serviço `calibrator` no profile `calibrator`, porta `8080:8080`. O serviço `vc-app` também publica a 8080 para `docker compose run --service-ports` |

Na imagem construída em 2026-12-05 o container enxergou a RTX 3060 (12 GB, driver 595.99.02), `torch 2.5.1+cu124`, CUDA 12.4, Ultralytics 8.3.49, OpenCV 4.10.0 e ONNX 1.17.0. O processo rodou como uid 1000 e `/dev/shm` ficou com 8 GB. As chaves de treino usadas no script 04 existem no `default.yaml` dessa versão do Ultralytics, e o `bytetrack.yaml` dela tem exatamente os campos do `configs/bytetrack_custom.yaml`, com `track_buffer` forçado em 60.

O torch da imagem não entra no `requirements.txt`. O Dockerfile compara a versão do torch antes e depois do `pip` e interrompe o build se o wheel CUDA for substituído. OpenCV entra como `opencv-python-headless`, para não puxar o pacote com GUI.

O calibrador é uma página com canvas. Ela existe porque o container não tem sessão X11/Wayland utilizável por SSH ou Tailscale. O clique vira coordenada normalizada, e só o bloco entre `# BEGIN ROIS` e `# END ROIS` é reescrito. O restante do `config.yaml` permanece.

Um turno `{}` herda o `default`. Uma chave presente substitui só aquela forma. Isso cobre o pequeno deslocamento de câmera entre as gravações do mesmo cruzamento.

## Alinhamento com a disciplina

- Detector: YOLO11, via Ultralytics, `imgsz` 640 (o config também guarda 960, se uma ablação de moto distante for necessária).
- Otimizador: AdamW. `optimizer: auto` ignoraria o `lr0`; por isso `optimizer: AdamW` e `lr0: 0.0005` vão juntos, com `cos_lr: true`, `warmup_epochs: 3`, `weight_decay: 0.0005`, `epochs: 100`, `patience: 15`, `amp: true`, `batch: 16`, `workers: 4`.
- `lrf: 0.01` é o piso do cosseno (`lr_final = lr0 * lrf`). Está explícito para a curva não depender do default da biblioteca.
- Aumentos pedidos: `mosaic: 1.0`, `fliplr: 0.5`, `hsv_h: 0.015`, `hsv_s: 0.7`, `hsv_v: 0.4`. Os outros geométricos ficam fixos no config (`degrees: 0`, `translate: 0.1`, `scale: 0.5`, `mixup: 0`, `copy_paste: 0`) para duas versões do Ultralytics não divergirem em silêncio.
- Seed 42 no NumPy, no PyTorch e no `train(seed=42, deterministic=true)`.
- Rastreamento: ByteTrack, `track_buffer: 60`, para o id sobreviver à oclusão estática.

Se `deterministic: true` esbarrar numa operação CUDA sem kernel determinístico, o ajuste é trocar a chave no config e anotar a troca neste diário. O script não refaz o treino escondido com outro modo.

## Taxonomia

| id local | nome | origem COCO |
| --- | --- | --- |
| 0 | carro | 2 car |
| 1 | moto | 3 motorcycle |
| 2 | pesado | 5 bus e 7 truck |

Utilitário, SUV, picape leve e van permanecem em carro. Não há classe de pedestre: o id COCO 0 (`person`) é excluído na pré-rotulagem e no zero-shot para não virar caixa em cima do Jason.

O zero-shot avalia `yolo11n.pt` e `yolo11s.pt` no `test/`, filtra `[2, 3, 5, 7]`, remapeia e só então calcula mAP, precisão, recall e F1. O mesmo código mede o modelo fine-tuned. `model.val()` nativo roda só depois do fine-tune, como conferência, e não escolhe o campeão: os ids do COCO não são os ids deste `data.yaml`.

P, R e F1 macro usam o limiar de confiança que maximiza a média do F1 das classes com ground truth, em IoU 0.5. O mAP usa 101 pontos de recall. O mAP@0.5:0.95 média os IoU de 0,50 a 0,95. O F1 micro é recalculado com `sklearn.metrics.f1_score` sobre os mesmos TP, FP e FN.

Early stopping olha a validação. A escolha entre YOLO11n e YOLO11s olha o teste, porque a comparação pedida é essa. As duas linhas ficam na tabela; o teste não entra na escolha da época.

## Oclusão do Jason

O personagem parado no centro-inferior, e a base em que se apoia, geram falso positivo e mancha no heatmap. A `static_mask_polygon` cobre essa região.

Na inferência, uma caixa é descartada se o centro cai dentro do polígono ou se a interseção passa de 50% da área da caixa. A fila só conta o ponto-base (centro inferior) dentro de `roi_via_a` ou `roi_via_b`. Veículo parado fora da pista, calçada e outdoor ficam de fora da UCP.

O heatmap acumula o ponto-base, zera o polígono depois do desfoque e devolve os pixels originais do frame nessa região. A máscara não mancha.

O `track_buffer` de 60 frames (cerca de 2 s a 30 fps) segura o id enquanto o veículo atravessa atrás do personagem.

## Semáforo por HSV

De dia a lente ocupa poucos pixels e compete com o céu. De noite a saturação é alta e compete com farol e outdoor. Um detector de objeto nesse alvo oscila. A lente é um retângulo fixo, calibrado no pórtico.

OpenCV usa H em `[0, 179]` e S, V em `[0, 255]`.

| cor | H | perfil |
| --- | --- | --- |
| verde | 35–85 | dia: S e V ≥ 80; noite: S ≥ 60 e V ≥ 70 |
| amarelo | 18–34 de dia, 15–34 de noite | mesmo filtro de S e V |
| vermelho | 0–10 ou 170–179 (noite abre um pouco) | mesmo filtro |

A cor precisa passar de `min_color_ratio` (0,08). Uma janela de 7 frames faz o voto, e o estado estável só troca depois de 4 votos consecutivos do novo estado. A saída é `VERDE_VIA_A`, `AMARELO_VIA_A`, `VERMELHO_VIA_A` e os equivalentes da via B. O log cru e o estado estável vão para `outputs/metrics/frame_log.csv`.

Se a via B não tiver retângulo, o estado dela é o complemento: verde de A implica vermelho de B, amarelo de A implica vermelho de B, vermelho de A implica verde de B. O amarelo da via B não é observado nesse modo. O campo `inferred_b` marca esses frames.

## Plano adaptativo

O ciclo medido é a média dos ciclos fechados pelo próximo verde da via A:

```text
T_ciclo = T_verde_A + T_verde_B + T_transicoes
T_verde_A_adapt = clip(T_verde_total * UCP_A / (UCP_A + UCP_B), T_min, T_max)
T_verde_B_adapt = T_verde_total - T_verde_A_adapt
```

UCP do plano é a média, por ciclo, dos veículos únicos daquele ciclo: moto 0,5, carro 1,0, pesado 2,5. Se o complemento de B sair de `[T_min, T_max]`, os dois verdes são projetados de volta ao intervalo, preservando a soma, e `bounds_adjusted` fica verdadeiro. A memória de cálculo guarda o valor da fórmula e o valor factível.

Verde ocioso medido: a via está verde, a ROI dela tem zero veículos e a via conflitante tem pelo menos um. A estimativa adaptativa trata esse tempo como a cauda do verde e corta a cauda primeiro. Alongar o verde não acrescenta ociosidade nessa conta.

A espera estimada é o UCP médio vezes o tempo em que a via não está verde. A soma dos vermelhos não muda quando só se redistribui o verde; muda o peso de cada via.

Na madrugada, se a UCP média do ciclo fica abaixo de 4, o relatório recomenda modo noturno sob demanda: abrir a via quando houver veículo na ROI, em vez de manter o ciclo fixo. Os segundos do split proporcional continuam na tabela.

## O que a execução de 2026-12-06 mostrou

Os números medidos estão em `docs/03` e `docs/04`. Dois fatos mudam a leitura do desenho acima.

O ground truth é pré-rótulo do YOLO11s COCO, sem revisão caixa a caixa. O mAP zero-shot desse mesmo peso fica alto por construção (0,993 no mAP@0.5:0.95). O campeão usado na rua virtual é o YOLO11s fine-tuned, melhor dos dois modelos treinados.

A leitura HSV fechou ciclo só na madrugada. De dia a lente calibrada não sustentou verde: manhã e meio-dia ficaram desconhecidos, e o fim de tarde oscilou entre amarelo e vermelho. A contagem por ROI e a máscara do Jason rodaram nos quatro turnos. O plano proporcional numérico existe só para a madrugada, com verde proposto de 11,86 s na via A e 6,67 s na via B.
