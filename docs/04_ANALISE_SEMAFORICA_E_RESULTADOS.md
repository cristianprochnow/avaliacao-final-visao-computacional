# Análise semafórica e resultados

Gerado por `src/06_generate_visuals_and_demo.py` em 2026-12-05 12:52.
Comando: `docker compose run --rm vc-app python src/06_generate_visuals_and_demo.py --config config.yaml`.

## O quê

Resultados por turno: volume, UCP, verde ocioso, fila residual e a proposta de split. Os gráficos e o vídeo só aparecem quando o insumo correspondente existe.

## Como

UCP: moto 0.5, carro 1.0, pesado 2.5.
Limites do verde adaptativo: 10 s a 60 s.
Limiar do modo noturno: 4.0 UCP por ciclo.

As premissas do plano entram no JSON quando o script 05 roda.

## Resultados por turno

Ainda não há `outputs/metrics/shift_summary.csv`.

Contagens de carro, moto e pesado são veículos únicos no vídeo inteiro cuja base entrou na ROI. UCP/ciclo é a média dos ciclos usados no plano.

## Plano adaptativo

Sem plano calculado.

### Memória de cálculo

Sem fórmula numérica ainda. Ela é gravada pelo script 05 em `shift_summary.csv`.

A redução do verde ocioso aplica a regra da cauda sobre os ciclos observados. A redução da espera é UCP médio vezes a mudança do tempo em que a via não está verde. Não é uma simulação de chegadas veículo a veículo.

## Evidências

- Nenhum arquivo de evidência foi gerado nesta execução.

## Vídeo demo

O vídeo demo não foi gerado nesta execução.

O mosaico é 2×2, na ordem manhã, meio-dia, fim de tarde e madrugada. Os ids do ByteTrack nesse vídeo nascem no trecho exibido. Os ids do `detections.csv` cobrem o vídeo inteiro.

## Limitações

- As imagens vêm do GTA VI. O semáforo e o detector não foram medidos numa câmera de rua.
- A leitura HSV usa a lente calibrada. Se a via B não tem retângulo próprio, o estado dela é o complemento da via A, e o amarelo da via B não aparece.
- O heatmap soma coordenadas normalizadas de todos os turnos sobre um frame de referência. Um deslocamento de câmera entre gravações não é homografado.
- A máscara zera o Jason no heatmap e tira da fila qualquer caixa cujo centro caia nela, ou cuja interseção passe de 50%.
- O modo noturno é uma recomendação quando a demanda média do ciclo fica abaixo do limiar. Ele não substitui os segundos do split proporcional na tabela.

## Insumos em falta

- outputs/metrics/shift_summary.csv (script 05)
- outputs/metrics/detection_comparison.json (script 04)
- outputs/metrics/adaptive_plan.json (script 05)
- outputs/metrics/detections.csv (script 05)
- frame limpo em outputs/metrics/clean_frames/ (script 05)
- outputs/demo_video/demo_final.mp4
- vídeo de teste do turno manha
- vídeo de teste do turno meio_dia
- vídeo de teste do turno fim_tarde
- vídeo de teste do turno madrugada
