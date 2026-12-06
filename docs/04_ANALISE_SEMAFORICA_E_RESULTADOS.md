# Análise semafórica e resultados

Gerado por `src/06_generate_visuals_and_demo.py` em 2026-12-06 20:00.
Comando: `docker compose run --rm vc-app python src/06_generate_visuals_and_demo.py --config config.yaml`.

## Leitura do resultado final

Esta seção foi escrita depois da execução, para a apresentação. Os arquivos pedidos foram todos gerados. O plano semafórico numérico existe só para a madrugada. Os outros três turnos têm contagem de veículos, rejeição da máscara, gráficos, heatmap e participação no vídeo demo, e não têm ciclo semafórico.

O que está pronto para abrir, sem rodar nada:

- este arquivo e os `docs/00` a `docs/03`
- `outputs/charts/` (quatro PNG)
- `outputs/heatmaps/heatmap_geral.png` e `heatmap_pesado.png`
- `outputs/error_analysis/` (32 recortes em cada uma das três pastas)
- `outputs/demo_video/demo_final.mp4` — H.264, yuv420p, 1920×1080, 52,00 s, 13,65 MB, CRF 24
- `models/best.pt` (YOLO11s fine-tuned) e `models/best.onnx`

O script 05 percorreu os quatro MP4 de cerca de 300 s a 59,94 fps. O script 06 só leu as tabelas para os gráficos e voltou aos vídeos no trecho do demo. A apresentação usa esses arquivos já gravados.

### Contagem que vale para os quatro turnos

Veículos únicos cuja base entrou na ROI. UCP única é o volume do turno inteiro, não a média por ciclo.

| turno | carro | moto | pesado | UCP via A | UCP via B | caixas rejeitadas pela máscara |
| --- | --- | --- | --- | --- | --- | --- |
| manhã | 496 | 0 | 210 | 879,5 | 141,5 | 971 |
| meio-dia | 518 | 0 | 312 | 1085,0 | 213,0 | 2490 |
| fim de tarde | 412 | 0 | 148 | 617,5 | 164,5 | 1297 |
| madrugada | 363 | 0 | 40 | 301,0 | 162,0 | 2149 |

A via A concentra a demanda em todos os turnos. Não houve moto rastreada dentro das ROIs. O teste anotado também tem zero motos, então a ausência aqui combina com o ground truth, que por sua vez é pré-rótulo automático.

### Por que o plano só existe na madrugada

Um ciclo começa na borda de subida do verde da via A. O `outputs/metrics/frame_log.csv` dá o estado estável da via A:

| turno | verde | amarelo | vermelho | desconhecido | ciclos fechados |
| --- | --- | --- | --- | --- | --- |
| manhã | 0% | 0% | 0% | 100% | 0 |
| meio-dia | 0% | 0% | 0% | 100% | 0 |
| fim de tarde | 0% | 33,0% | 55,1% | 12,0% | 0 |
| madrugada | 60,4% | 8,0% | 31,5% | 0,1% | 8 |

De manhã e ao meio-dia a lente calibrada não produziu pixels suficientes dentro das faixas HSV com S e V mínimos. O estado permanece desconhecido e o ciclo não abre. No fim de tarde o leitor viu amarelo e vermelho, e nenhum verde, então também não houve a transição que inicia o ciclo. Na madrugada a lâmpada satura e o leitor fecha o ciclo.

Cada turno tem quatro retângulos de semáforo no `config.yaml`. O código lê o retângulo 0 como via A e o retângulo 1 como via B. Os índices 2 e 3 estão salvos e não votam. A via B, quando o retângulo 1 não decide a cor, é inferida como o complemento da via A.

Na madrugada o ciclo médio durou 30,98 s, com verde fixo de 18,16 s na via A e 0,37 s na via B. A demanda média por ciclo foi 33,00 UCP na A e 18,56 UCP na B. O split proposto é 11,86 s e 6,67 s. O verde ocioso medido na A foi 25,2 s no conjunto dos ciclos; a estimativa da cauda reduz isso em 97,3%. A espera estimada em UCP·segundo sobe 9,2% com esse split, porque a via A, mais carregada, perde verde em relação ao ciclo fixo observado (o verde B fixo medido era quase nulo). O modo noturno sob demanda não se aplica: 51,6 UCP por ciclo está acima do limiar de 4.

Os traços na tabela automática mais abaixo são essa ausência de ciclo. Não são zero de fila. Zero apareceria como 0,00. O traço significa "não calculado".

## O quê

Resultados por turno: volume, UCP, verde ocioso, fila residual e a proposta de split. Os gráficos e o vídeo só aparecem quando o insumo correspondente existe.

## Como

UCP: moto 0.5, carro 1.0, pesado 2.5.
Limites do verde adaptativo: 10 s a 60 s.
Limiar do modo noturno: 4.0 UCP por ciclo.

- Verde ocioso medido: via verde, fila da própria via vazia e fila da via conflitante com ao menos um veículo.
- A estimativa adaptativa trata esse verde ocioso como a cauda do verde e remove a cauda primeiro quando o split encurta a fase.
- Alongar o verde não acrescenta ociosidade nessa estimativa.
- A espera estimada é UCP médio do ciclo vezes o tempo em que a via não está verde. A soma dos tempos de vermelho permanece; muda o peso.
- Fila residual é a contagem instantânea na ROI no primeiro frame da transição amarelo para vermelho.
- UCP do plano é a média, nos ciclos, dos veículos únicos daquele ciclo. O mix do turno usa veículos únicos no vídeo inteiro.
- Na madrugada, demanda média total por ciclo abaixo do limiar recomenda modo noturno sob demanda, sem substituir os números do split proporcional.

## Resultados por turno

| turno | vídeo | frames | duração (s) | carro | moto | pesado | UCP/ciclo A | UCP/ciclo B | ocioso A (s) | ocioso B (s) | fila residual A | fila residual B | rejeitados pela máscara |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fim de tarde | cruzamento_principal_fim_tarde.mp4 | 17969 | 299.8 | 412 | 0 | 148 | — | — | — | — | — | — | 1297 |
| Madrugada | cruzamento_principal_madrugada.mp4 | 17975 | 299.9 | 363 | 0 | 40 | 33.00 | 18.56 | 25.2 | 0.0 | 0.50 | 1.00 | 2149 |
| Manhã | cruzamento_principal_manha.mp4 | 17959 | 299.6 | 496 | 0 | 210 | — | — | — | — | — | — | 971 |
| Meio-dia | cruzamento_principal_meio_dia.mp4 | 17977 | 299.9 | 518 | 0 | 312 | — | — | — | — | — | — | 2490 |

Contagens de carro, moto e pesado são veículos únicos no vídeo inteiro cuja base entrou na ROI. UCP/ciclo é a média dos ciclos usados no plano.

## Plano adaptativo

| turno | ciclo (s) | verde A fixo | verde B fixo | verde A adapt. | verde B adapt. | redução do ocioso (%) | redução da espera (%) | modo noturno |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fim de tarde | — | — | — | — | — | — | — | não |
| Madrugada | 30.98 | 18.16 | 0.37 | 11.86 | 6.67 | 97.3 | -9.2 | não |
| Manhã | — | — | — | — | — | — | — | não |
| Meio-dia | — | — | — | — | — | — | — | não |

### Memória de cálculo

- **Madrugada:** T_verde_total=18.533s; UCP_A=33.000; UCP_B=18.562; bruto=11.861; clip_A=11.861; complemento_B=6.672; factível_A=11.861; factível_B=6.672

A redução do verde ocioso aplica a regra da cauda sobre os ciclos observados. A redução da espera é UCP médio vezes a mudança do tempo em que a via não está verde. Não é uma simulação de chegadas veículo a veículo.

## Evidências

- [Mix veicular](../outputs/charts/01_mix_veicular_por_turno.png)
- [Pressão em UCP](../outputs/charts/02_pressao_ucp_por_via.png)
- [Verde ocioso](../outputs/charts/03_verde_ocioso_fixo_vs_adaptativo.png)
- [Métricas de detecção](../outputs/charts/04_metricas_deteccao_zeroshot_vs_finetuned.png)
- [Plano adaptativo](../outputs/metrics/adaptive_plan.json)
- [Detecções](../outputs/metrics/detections.csv)
- [Heatmap geral](../outputs/heatmaps/heatmap_geral.png)
- [Heatmap de pesados](../outputs/heatmaps/heatmap_pesado.png)
- [Recortes low_confidence](../outputs/error_analysis/low_confidence/)
- [Recortes potential_fp](../outputs/error_analysis/potential_fp/)
- [Recortes hard_positives](../outputs/error_analysis/hard_positives/)
- [Vídeo demo](../outputs/demo_video/demo_final.mp4)

## Vídeo demo

`outputs/demo_video/demo_final.mp4`: codec h264, pixel yuv420p, 1920x1080, 52.00 s, 13.65 MB, CRF 24.

O mosaico é 2×2, na ordem manhã, meio-dia, fim de tarde e madrugada. Os ids do ByteTrack nesse vídeo nascem no trecho exibido. Os ids do `detections.csv` cobrem o vídeo inteiro.

## Limitações

- As imagens vêm do GTA VI. O semáforo e o detector não foram medidos numa câmera de rua.
- A leitura HSV usa a lente calibrada. Se a via B não tem retângulo próprio, o estado dela é o complemento da via A, e o amarelo da via B não aparece.
- O heatmap soma coordenadas normalizadas de todos os turnos sobre um frame de referência. Um deslocamento de câmera entre gravações não é homografado.
- A máscara zera o Jason no heatmap e tira da fila qualquer caixa cujo centro caia nela, ou cuja interseção passe de 50%.
- O modo noturno é uma recomendação quando a demanda média do ciclo fica abaixo do limiar. Ele não substitui os segundos do split proporcional na tabela.

## Insumos em falta

- Nenhum arquivo obrigatório em falta. O limite do resultado é de conteúdo: manhã, meio-dia e fim de tarde não tiveram verde estável, então não há plano adaptativo nesses turnos. A seção "Leitura do resultado final" descreve os percentuais medidos no log.
