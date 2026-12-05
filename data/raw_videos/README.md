# Vídeos brutos

Os MP4 ficam só nesta máquina. O `.gitignore` deixa de fora `mp4`, `mov`, `avi`, `mkv` e `webm`. O que segue para o GitHub é o dataset curado em `data/dataset_yolo/`.

Grave no GTA VI, 1080p, e distribua um cruzamento por split. O mesmo vídeo não pode aparecer em dois splits.

```text
data/raw_videos/
├── train/
│   ├── cruzamento_01_dia.mp4
│   ├── cruzamento_01_noite.mp4
│   └── cruzamento_02_dia.mp4
├── val/
│   └── cruzamento_03_dia.mp4
└── test_principal/
    ├── cruzamento_principal_manha.mp4
    ├── cruzamento_principal_meio_dia.mp4
    ├── cruzamento_principal_fim_tarde.mp4
    └── cruzamento_principal_madrugada.mp4
```

O turno do teste é o token no nome do arquivo, isolado por `_`:

- `manha`
- `meio_dia`
- `fim_tarde`
- `madrugada`

`meio_dia` e `fim_tarde` precisam ir inteiros. Um arquivo chamado `amanha.mp4` não é reconhecido como manhã.

Train e val podem ter vários clipes. O teste principal são os quatro clipes do mesmo cruzamento, um por turno, com cerca de 7 minutos cada. A extração usa 0,75 fps e depois corta o conjunto para o alvo do `config.yaml`.
