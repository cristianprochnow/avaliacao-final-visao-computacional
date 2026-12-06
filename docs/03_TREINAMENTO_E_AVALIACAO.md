# Treinamento e avaliação

Gerado por `src/04_train_and_eval.py` em 2026-12-06 18:50.
Comando: `docker compose run --rm vc-app python src/04_train_and_eval.py --config config.yaml`.

## O quê

Comparar o YOLO11 com pesos COCO, depois do remapeamento para carro/moto/pesado, com o YOLO11n e o YOLO11s fine-tuned no dataset do cruzamento. O campeão copiado para `models/best.pt` é quem teve o maior mAP@0.5:0.95 no conjunto `test`, pelo critério deste script.

## Como

Hardware visto no container: NVIDIA GeForce RTX 3060 (11.6 GB), CUDA 12.4, torch 2.5.1+cu124.

O zero-shot roda inferência com `classes=[2, 3, 5, 7]` e aplica `{2: 0, 3: 1, 5: 2, 7: 2}` antes da métrica. O fine-tuning usa AdamW com `lr0` explícito, cosseno, early stopping (`patience`) e AMP. A seleção do `best.pt` durante o treino olha a validação. A tabela abaixo olha o teste, com o mesmo código para todos os modelos.

P, R e F1 macro usam um único limiar de confiança: o que maximiza a média do F1 das classes que têm ground truth, com IoU 0.5. O mAP é a área da curva precisão-recall em 101 pontos de recall. O mAP@0.5:0.95 média os limiares de IoU 0.50, 0.55, …, 0.95. O F1 micro é a conferência global, e o scikit-learn recalcula esse F1 a partir dos mesmos TP/FP/FN.

Limiar escolhido por modelo está no JSON `outputs/metrics/detection_comparison.json`.

## Comparativo no teste

| modelo | papel | mAP@0.5 | mAP@0.5:0.95 | P macro | R macro | F1 macro | F1 micro | FPS | ms/frame |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yolo11n COCO | zero-shot | 0.712 | 0.566 | 0.667 | 0.699 | 0.683 | 0.733 | 82.2 | 12.16 |
| yolo11s COCO | zero-shot | 0.995 | 0.993 | 0.970 | 1.000 | 0.985 | 0.981 | 82.1 | 12.18 |
| yolo11n fine-tuned | fine-tuned | 0.652 | 0.508 | 0.707 | 0.601 | 0.632 | 0.670 | 80.5 | 12.42 |
| yolo11s fine-tuned | fine-tuned | 0.702 | 0.577 | 0.648 | 0.672 | 0.627 | 0.711 | 80.5 | 12.42 |

## Por classe

| modelo | classe | GT | predições | P | R | F1 | AP50 | AP50-95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yolo11n COCO | carro | 291 | 10384 | 0.747 | 0.759 | 0.753 | 0.825 | 0.620 |
| yolo11n COCO | moto | 0 | 25 | 0.000 | 0.000 | 0.000 | — | — |
| yolo11n COCO | pesado | 47 | 1842 | 0.588 | 0.638 | 0.612 | 0.600 | 0.513 |
| yolo11s COCO | carro | 291 | 7476 | 0.960 | 1.000 | 0.980 | 0.992 | 0.987 |
| yolo11s COCO | moto | 0 | 14 | 0.000 | 0.000 | 0.000 | — | — |
| yolo11s COCO | pesado | 47 | 854 | 0.979 | 1.000 | 0.989 | 0.999 | 0.999 |
| yolo11n fine-tuned | carro | 291 | 3513 | 0.896 | 0.564 | 0.692 | 0.790 | 0.598 |
| yolo11n fine-tuned | moto | 0 | 2 | 0.000 | 0.000 | 0.000 | — | — |
| yolo11n fine-tuned | pesado | 47 | 1140 | 0.517 | 0.638 | 0.571 | 0.514 | 0.417 |
| yolo11s fine-tuned | carro | 291 | 2175 | 0.923 | 0.663 | 0.772 | 0.826 | 0.676 |
| yolo11s fine-tuned | moto | 0 | 19 | 0.000 | 0.000 | 0.000 | — | — |
| yolo11s fine-tuned | pesado | 47 | 1116 | 0.372 | 0.681 | 0.481 | 0.579 | 0.477 |

## Treino

| modelo | tempo (s) | VRAM de pico (MB) | época do melhor mAP val | box_loss | cls_loss | dfl_loss |
| --- | --- | --- | --- | --- | --- | --- |
| yolo11n fine-tuned | 217.6 | — | 79.0 | 0.578 | 0.524 | 0.836 |
| yolo11s fine-tuned | 167.4 | — | 28.0 | 0.560 | 0.503 | 0.835 |

As losses são as da época de maior mAP@0.5:0.95 de validação registrada em `results.csv`, não as do teste.

## val() nativo do Ultralytics

Estes números vêm de `model.val(split="test")` só nos modelos fine-tuned. Eles não entram na escolha do campeão. Servem para conferir a ordem de grandeza contra a tabela principal. O zero-shot não usa este caminho, porque os ids do COCO não batem com o `data.yaml`.

| modelo | mAP@0.5 | mAP@0.5:0.95 | P | R |
| --- | --- | --- | --- | --- |
| yolo11n fine-tuned | 0.674 | 0.528 | 0.700 | 0.609 |
| yolo11s fine-tuned | 0.723 | 0.592 | 0.656 | 0.656 |

## Matriz de confusão

A matriz é `metrics.confusion_matrix.matrix`. A figura correspondente está em `outputs/metrics/training_plots/`. A última linha e a última coluna são o fundo, quando a biblioteca as inclui.

### yolo11n fine-tuned

| verdadeiro \ predito | carro | moto | pesado | fundo |
| --- | --- | --- | --- | --- |
| carro | 206 | 0 | 11 | 151 |
| moto | 0 | 0 | 0 | 0 |
| pesado | 18 | 0 | 27 | 56 |
| fundo | 67 | 0 | 9 | 0 |
### yolo11s fine-tuned

| verdadeiro \ predito | carro | moto | pesado | fundo |
| --- | --- | --- | --- | --- |
| carro | 215 | 0 | 10 | 91 |
| moto | 0 | 0 | 0 | 0 |
| pesado | 18 | 0 | 29 | 99 |
| fundo | 58 | 0 | 8 | 0 |

## Campeão

`yolo11s fine-tuned`. Pesos: `models/best.pt`. ONNX: `models/best.onnx` (presente, 36.1 MB).

## Falhas

- Nenhuma falha restante. O export ONNX gravou o arquivo direto em `models/best.onnx`; a cópia seguinte era o mesmo arquivo e foi ignorada.

## Por quê

Um `val()` direto do peso COCO contra o `data.yaml` local mediria carro do COCO (id 2) como se fosse pesado (id 2 local). O remapeamento explícito evita essa leitura. O teste fica fora do early stopping para a curva de treino não escolher época olhando o conjunto final; a escolha entre n e s, pedida pela comparação, usa o teste e fica declarada aqui.

## Como ler esta tabela na entrega final

O campeão do protocolo é o **YOLO11s fine-tuned** (mAP@0.5:0.95 = 0,577 contra 0,508 do YOLO11n no mesmo critério). Esse arquivo está em `models/best.pt` e em `models/best.onnx`. A inferência do script 05 e o vídeo demo usam esse peso.

O zero-shot do YOLO11s aparece com mAP@0.5:0.95 = 0,993 e recall macro 1,000. Isso não é uma vitória independente sobre o modelo treinado. O ground truth de `test/` são as caixas que o próprio YOLO11s COCO escreveu na pré-rotulagem, e essas caixas não passaram por revisão humana. Concordar com o próprio pré-rótulo produz um mAP alto por construção. O teste tem 291 carros, 47 pesados e 0 motos. Sem moto no ground truth, a classe não entra no mAP.

Entre os dois modelos treinados, o YOLO11s é o melhor nos dois critérios: o desta tabela (0,577 contra 0,508) e o `val()` nativo do Ultralytics (0,592 contra 0,528). O treino do n parou na época 79 de um máximo de 100; o s, na época 28. Os tempos da tabela (217,6 s e 167,4 s) são o relógio acumulado do `results.csv` na época de melhor mAP de validação. O pico de VRAM não foi registrado nessa releitura.

A primeira execução do script 04 treinou os dois modelos e gravou `runs/detect/finetune_yolo11n/weights/best.pt` e o equivalente do s, mas morreu antes de copiar o campeão: a leitura de `ap_class_index` e dos vetores de precisão tratava um array NumPy como booleano. A avaliação foi refeita com `--skip-train`, sem novo treino, e só então `models/best.pt` passou a existir. O script 05 depende desse arquivo.
