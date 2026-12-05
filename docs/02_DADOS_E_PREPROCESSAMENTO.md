# Dados e pré-processamento

Gerado por `src/03_prepare_and_audit_data.py` em 2026-12-05 12:52.
Comando: `docker compose run --rm vc-app python src/03_prepare_and_audit_data.py --config config.yaml`.

## O quê

Inventário dos vídeos brutos, dos frames que entraram no dataset YOLO e da auditoria de integridade. As três classes são `0 carro`, `1 moto` e `2 pesado`.

## Como

A extração usa 0.75 fps em train, 0.75 fps em val e 0.75 fps como piscina de candidatos do teste. O teste fica com 18 frames por vídeo, amostrados de forma uniforme. JPEG qualidade 88. A faixa pedida de frames sem veículo é 0.1–0.15, quando o vídeo oferece negativos suficientes. Alvos: 320 frames de treino e 70 de validação.

## Inventário de vídeos brutos

Nenhum MP4 em `data/raw_videos/` neste momento.

## Frames candidatos e frames mantidos

Ainda não existe `data/frames_raw/candidates.csv`. Esse arquivo aparece depois do script 01 e não vai para o Git.

## Instâncias por classe

| split | imagens | background | % background | carro | moto | pesado |
| --- | --- | --- | --- | --- | --- | --- |
| train | 0 | 0 | 0.0% | 0 | 0 | 0 |
| val | 0 | 0 | 0.0% | 0 | 0 | 0 |
| test | 0 | 0 | 0.0% | 0 | 0 | 0 |

Background é um `.txt` vazio e válido. A contagem de classe é o número de caixas, não de imagens.

## Vazamento e integridade

- O dataset ainda não tem imagens. Rode o script 01 depois de colocar os MP4 em `data/raw_videos/`.
- Nenhum problema estrutural encontrado.

O teste de vazamento usa três evidências: o mesmo MD5 de imagem em splits diferentes, o mesmo radical de vídeo no nome do frame e, quando o manifesto existe, a coluna `source_video`.

## ROIs e máscara

Coordenadas normalizadas. Vértice conta o tamanho do polígono; semáforo conta retângulos. O desenho em si está no `config.yaml`.

| turno | origem | vértices máscara | vértices via A | vértices via B | semáforos | alguma forma |
| --- | --- | --- | --- | --- | --- | --- |
| default | próprio | 0 | 0 | 0 | 0 | não |
| manha | herda default | 0 | 0 | 0 | 0 | não |
| meio_dia | herda default | 0 | 0 | 0 | 0 | não |
| fim_tarde | herda default | 0 | 0 | 0 | 0 | não |
| madrugada | herda default | 0 | 0 | 0 | 0 | não |

## Aumentos usados no treino

Registrados aqui para o dataset e o treino ficarem no mesmo documento. O script 04 aplica estes valores.

| parâmetro | valor |
| --- | --- |
| mosaic | 1.0 |
| fliplr | 0.5 |
| hsv_h | 0.015 |
| hsv_s | 0.7 |
| hsv_v | 0.4 |
| degrees | 0.0 |
| translate | 0.1 |
| scale | 0.5 |
| mixup | 0.0 |
| imgsz | 640 |
| epochs | 100 |
| batch | 16 |
| optimizer | AdamW |
| lr0 | 0.0005 |
| seed | 42 |

## Por quê

Separar cruzamentos entre train, val e test evita que o mAP reflita memorização da mesma câmera. A faixa de background existe para o modelo ver pista vazia. A máscara do Jason não entra neste script: ela só filtra a inferência, para não apagar um veículo real do aprendizado se o pré-rótulo tiver errado a região.
