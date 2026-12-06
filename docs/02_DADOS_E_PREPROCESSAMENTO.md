# Dados e pré-processamento

Gerado por `src/03_prepare_and_audit_data.py` em 2026-12-06 20:04.
Comando: `docker compose run --rm vc-app python src/03_prepare_and_audit_data.py --config config.yaml`.

## O quê

Inventário dos vídeos brutos, dos frames que entraram no dataset YOLO e da auditoria de integridade. As três classes são `0 carro`, `1 moto` e `2 pesado`.

## Como

A extração usa 0.75 fps em train, 0.75 fps em val e 0.75 fps como piscina de candidatos do teste. O teste fica com 18 frames por vídeo, amostrados de forma uniforme. JPEG qualidade 88. A faixa pedida de frames sem veículo é 0.1–0.15, quando o vídeo oferece negativos suficientes. Alvos: 320 frames de treino e 70 de validação.

## Inventário de vídeos brutos

| vídeo | fps | frames | duração (s) | resolução | abriu |
| --- | --- | --- | --- | --- | --- |
| test_principal/cruzamento_principal_fim_tarde.mp4 | 59.940 | 17969 | 299.8 | 1920x1080 | sim |
| test_principal/cruzamento_principal_madrugada.mp4 | 59.940 | 17975 | 299.9 | 1920x1080 | sim |
| test_principal/cruzamento_principal_manha.mp4 | 59.940 | 17959 | 299.6 | 1920x1080 | sim |
| test_principal/cruzamento_principal_meio_dia.mp4 | 59.940 | 17977 | 299.9 | 1920x1080 | sim |
| train/treino_01_dia.mp4 | 30.000 | 7986 | 266.2 | 1920x1080 | sim |
| train/treino_02_entardecer.mp4 | 30.000 | 8411 | 280.4 | 1920x1080 | sim |
| train/treino_03_noite.mp4 | 30.000 | 7053 | 235.1 | 1920x1080 | sim |
| train/treino_04_dia.mp4 | 30.000 | 7921 | 264.0 | 1920x1080 | sim |
| val/val_01_cruzamento.mp4 | 30.000 | 8474 | 282.5 | 1920x1080 | sim |

## Frames candidatos e frames mantidos

| split | candidatos | mantidos | negativos mantidos |
| --- | --- | --- | --- |
| test | 900 | 72 | 5 |
| train | 787 | 320 | 2 |
| val | 212 | 70 | 0 |

## Instâncias por classe

| split | imagens | background | % background | carro | moto | pesado |
| --- | --- | --- | --- | --- | --- | --- |
| train | 320 | 2 | 0.6% | 1380 | 5 | 373 |
| val | 70 | 0 | 0.0% | 823 | 2 | 55 |
| test | 72 | 5 | 6.9% | 291 | 0 | 47 |

Background é um `.txt` vazio e válido. A contagem de classe é o número de caixas, não de imagens.

## Vazamento e integridade

- Nenhum problema estrutural encontrado.

O teste de vazamento usa três evidências: o mesmo MD5 de imagem em splits diferentes, o mesmo radical de vídeo no nome do frame e, quando o manifesto existe, a coluna `source_video`.

## ROIs e máscara

Coordenadas normalizadas. Vértice conta o tamanho do polígono; semáforo conta retângulos. O desenho em si está no `config.yaml`.

| turno | origem | vértices máscara | vértices via A | vértices via B | semáforos | alguma forma |
| --- | --- | --- | --- | --- | --- | --- |
| default | próprio | 11 | 4 | 4 | 4 | sim |
| manha | próprio | 11 | 4 | 4 | 4 | sim |
| meio_dia | próprio | 11 | 4 | 4 | 4 | sim |
| fim_tarde | próprio | 11 | 4 | 4 | 4 | sim |
| madrugada | próprio | 11 | 4 | 4 | 4 | sim |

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

## Nota de leitura em 2026-12-06

Os rótulos deste dataset são a pré-anotação automática do YOLO11s com pesos COCO. A faixa de 10% a 15% de frames sem veículo não foi atingida no treino (0,6%) nem na validação (0%): quase todo frame candidato tinha veículo, e o script não descarta positivos só para inflar o fundo. O teste ficou com 5 negativos em 72 imagens (6,9%).

A tabela de ROIs acima foi regravada por este script depois da calibração. Cada turno de teste tem forma própria: 11 vértices de máscara, 4 na via A, 4 na via B e 4 retângulos de semáforo. Manhã e meio-dia diferem do `default`. Fim de tarde e madrugada foram salvos com os mesmos números do `default`. Os vídeos de treino e de validação não recebem ROI: a geometria só é usada na inferência dos quatro clipes de `test_principal`.
