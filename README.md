# Redes Neurais (PPGIA, 2026.2)

Código e documentos da disciplina de Redes Neurais. São duas entregas:

- **Projeto:** comparação controlada de cinco modelos na previsão diária do fechamento da PETR4. Os modelos são uma GRU de referência, o HDFM (Li et al., 2024) com duas normalizações e o FinGAT (Hsu et al., 2023) em duas versões, a do artigo e a do repositório dos autores. O HDFM também roda com a decomposição da série inteira, para medir o vazamento que ela causa.
- **Seminário (2VA):** três artigos do estado da arte, com a seleção e a rastreabilidade de cada afirmação.

## Por onde começar

| Para saber                                     | Leia                                                                                           |
| ---------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| O que foi decidido (dados, divisão, modelos)   | [`condicoes-do-estudo.md`](redes_neurais_2026_2/condicoes-do-estudo.md)                        |
| Os resultados no teste                         | [`resultados-7.md`](redes_neurais_2026_2/resultados-7.md)                                      |
| Por que a validação e o teste não vazam        | [`validacao.md`](redes_neurais_2026_2/validacao.md)                                            |
| Como cada modelo foi implementado, e por quê   | [`guia-implementacao-projeto.md`](redes_neurais_2026_2/guia-implementacao-projeto.md)          |

## Pastas

### `redes_neurais_2026_2/`: a disciplina

| Arquivo                                                                    | Assunto                                                                                    |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| `guia-implementacao-projeto.md`                                            | Como implementar, validar e executar o projeto; decisões D-NN e limitações L-NN.            |
| `condicoes-do-estudo.md`                                                   | As condições aprovadas da execução final (Etapa 7).                                         |
| `resultados-2b.md`                                                         | Estudo da GRU (Etapa 2b): entrada, janela e arquitetura.                                    |
| `resultados-7.md`                                                          | Resultados da comparação no teste (gerado por `projeto/resultados.py`).                    |
| `validacao.md`                                                             | Como a validação está implementada e a verificação feita nas execuções.                     |
| `layout-relatorio.md`                                                      | Estrutura do relatório em formato de artigo.                                                |
| `selecao-artigos-seminario.md`, `rastreabilidade-artigos-seminario.md`     | Seminário: por que estes três artigos e de onde vem cada número citado.                     |
| `plano-apresentacao.md`                                                    | Roteiro dos slides do seminário.                                                            |

### `redes_neurais_2026_2/projeto/`: o código

| Caminho                    | Conteúdo                                                                                                 |
| -------------------------- | -------------------------------------------------------------------------------------------------------- |
| `rodar.py`                 | Ponto de entrada: treina **um** modelo e grava configuração, log, checkpoints e previsões.               |
| `fila.py`                  | Execução final (Etapa 7): todas as configurações × sementes de `condicoes.json`, cada uma um `rodar.py`. |
| `condicoes.json`           | Configurações e sementes da execução final.                                                              |
| `comum/`                   | Partes compartilhadas: janelas e divisão, bloco GRU, laço de treino, métricas.                           |
| `modelos/`                 | `gru_baseline.py`, `hdfm.py` e `custom_fingat.py` (as duas variantes do FinGAT).                         |
| `dados/`                   | `baixar.py` (download e leitura do snapshot) e `snapshot/` (CSVs e `manifesto.json` com os sha256).      |
| `terceiros/fingat_original/` | Código original dos autores do FinGAT, sem modificação (origem em `ORIGEM.md`). Serve de referência.   |
| `testes/`                  | Testes de unidade e de fumaça (`unittest`).                                                              |
| `resultados.py`            | Gera as tabelas de `resultados-7.md` a partir de `execucoes/`.                                           |
| `figuras.py`               | Figuras do relatório.                                                                                    |
| `verificar_validacao.py`, `validacao.ipynb` | Verificação da lógica de validação (explicada em `validacao.md`).                       |
| `grade_gru.py`, `progresso_2b.py`, `medir_2a.py` | Etapa 2: estudo da GRU, progresso dele e medição de custo por época.               |
| `gru_mais_dados.py`, `figuras_slides.py` | Experimento exploratório (GRU treinada com várias ações) e figuras dos slides.             |

### Outras pastas

| Caminho                                         | Conteúdo                                                                                       |
| ----------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `learning/pytorch/`                             | Notebooks de estudo do PyTorch (tensores, autograd, redes).                                     |
| `learning/pytrendseries/`                       | Exploração da biblioteca `pytrendseries`, base de um gráfico do seminário.                      |
| `metodologia_2026_1/grafico_petr4_candles.py`   | Gráfico de candles da PETR4 com a janela deslizante (slide 2.2 do seminário).                   |
| `metodologia_2026_1/referencias.bib`            | Referências usadas no seminário.                                                                |
| `artigos/`                                      | PDFs dos artigos. **Não versionados** (direitos autorais).                                     |
| `.claude/skills/redacao-trabalhos-relacionados/` | Roteiro seguido na rastreabilidade dos artigos do seminário.                                  |

## Instalação

Requer o [uv](https://docs.astral.sh/uv/). Ele instala o Python e as dependências travadas no `uv.lock`:

```bash
uv sync
```

No Windows, o PyTorch vem do índice com CUDA 13.0. No Linux, vem o pacote do PyPI.

Todos os comandos abaixo rodam **a partir da raiz do repositório**.

## Como rodar

### 1. Testes (~1,5 min em CPU)

```bash
uv run python -m unittest discover -s redes_neurais_2026_2/projeto/testes
```

Os testes não precisam de GPU nem de internet. Usam séries sintéticas e o snapshot da PETR4.

### 2. Um modelo

```bash
# GRU, 3 épocas
uv run python redes_neurais_2026_2/projeto/rodar.py --modelo gru --janela 15 --camadas 64,32 --epocas 3

# configuração da GRU da execução final, em CPU
uv run python redes_neurais_2026_2/projeto/rodar.py --modelo gru --entrada ohlcv --janela 120 --camadas 128 --epocas 100 --dispositivo cpu

# HDFM com decomposição causal: a 1ª vez faz 1.129 decomposições em paralelo
# (13,7 min em 12 núcleos) e guarda em execucoes/cache_hdfm/; as seguintes leem o cache
uv run python redes_neurais_2026_2/projeto/rodar.py --modelo hdfm_diferenca --decomposicao causal --janela 120 --camadas 128 --epocas 3
```

Os modelos disponíveis são `gru`, `hdfm_minmax`, `hdfm_diferenca`, `fingat_artigo` e `fingat_repo`. Os dois FinGAT precisam dos dados das 48 ações (ver [Dados](#dados)). Para ver todas as opções, use `--help`.

A saída vai para `redes_neurais_2026_2/projeto/execucoes/<configuração>/`. Rodar o mesmo comando de novo retoma do último checkpoint. Se a execução já terminou, o comando não faz nada.

### 3. Execução final (Etapa 7)

**Requer GPU NVIDIA**, porque `condicoes.json` fixa `"dispositivo": "cuda"`. Sem GPU, use o `rodar.py` com `--dispositivo cpu`, como no passo 2.

```bash
# ensaio geral: todas as configurações com 1 época, em execucoes/ensaio/
uv run python redes_neurais_2026_2/projeto/fila.py --ensaio
uv run python redes_neurais_2026_2/projeto/resultados.py --ensaio

# execução longa: 6 configurações × 5 sementes (estimativa de ~6 h 30 numa RTX 5060,
# das quais ~6 h são do fingat_repo; ver condicoes-do-estudo.md)
uv run python redes_neurais_2026_2/projeto/fila.py
```

A fila também retoma de onde parou. O log, com a previsão de término, fica em `execucoes/fila.log`.

### 4. Resultados, figuras e verificação (depois da execução longa)

```bash
uv run python redes_neurais_2026_2/projeto/resultados.py            # reescreve redes_neurais_2026_2/resultados-7.md
uv run python redes_neurais_2026_2/projeto/figuras.py               # PNGs em redes_neurais_2026_2/figuras/
uv run python redes_neurais_2026_2/projeto/verificar_validacao.py
```

`resultados.py` sem `--ensaio` **sobrescreve** o `resultados-7.md` versionado. `figuras.py` usa também o `execucoes/grade_gru.csv`, gerado pelo estudo da GRU:

```bash
uv run python redes_neurais_2026_2/projeto/grade_gru.py --grade reduzida --epocas 100 --sementes 0,1,2
```

### 5. Outros scripts

```bash
uv run python redes_neurais_2026_2/projeto/progresso_2b.py                # o que falta do estudo da GRU
uv run python redes_neurais_2026_2/projeto/medir_2a.py                    # custo por época, CPU e GPU
uv run python redes_neurais_2026_2/projeto/gru_mais_dados.py --semente 0  # GRU treinada com as ações do universo
uv run python redes_neurais_2026_2/projeto/modelos/hdfm.py                # conferência da decomposição do HDFM
uv run python metodologia_2026_1/grafico_petr4_candles.py                 # candles do seminário (baixa do Yahoo Finance)
```

O `figuras_slides.py` lê execuções exploratórias da GRU com outras taxas de aprendizado (`execucoes_relatorio/gru_otimizacao/`). Elas foram feitas à mão, sem script no repositório.

## Dados

Nenhum treino acessa a internet. Todos leem o snapshot em `projeto/dados/snapshot/`, e o `carregar()` recusa um CSV cujo sha256 não bata com o do `manifesto.json`.

- **PETR4** (GRU e HDFM): `PETR4.SA.csv` está versionado, com 1.248 pregões de 2021-11-16 a 2026-11-13. Funciona logo depois do `uv sync`.
- **As 48 ações do FinGAT** (e o `gru_mais_dados.py`): **não estão no repositório**. Nem os CSVs, nem o `universo.csv` com as candidatas e os setores. O `manifesto.json` guarda só os sha256 dos arquivos usados no estudo.

### Baixar de novo as 48 ações

Crie `redes_neurais_2026_2/projeto/dados/universo.csv` com as ações e os setores da tabela de [`condicoes-do-estudo.md`](redes_neurais_2026_2/condicoes-do-estudo.md) §2.1:

```bash
cat > redes_neurais_2026_2/projeto/dados/universo.csv <<'EOF'
ticker,setor
PETR4.SA,"Petróleo, Gás e Biocombustíveis"
PETR3.SA,"Petróleo, Gás e Biocombustíveis"
PRIO3.SA,"Petróleo, Gás e Biocombustíveis"
VBBR3.SA,"Petróleo, Gás e Biocombustíveis"
BRAV3.SA,"Petróleo, Gás e Biocombustíveis"
CSAN3.SA,"Petróleo, Gás e Biocombustíveis"
ITUB4.SA,Financeiro
BBDC4.SA,Financeiro
BBAS3.SA,Financeiro
B3SA3.SA,Financeiro
BPAC11.SA,Financeiro
ITSA4.SA,Financeiro
VALE3.SA,Materiais Básicos
SUZB3.SA,Materiais Básicos
GGBR4.SA,Materiais Básicos
CSNA3.SA,Materiais Básicos
USIM5.SA,Materiais Básicos
KLBN11.SA,Materiais Básicos
SBSP3.SA,Utilidade Pública
EQTL3.SA,Utilidade Pública
CMIG4.SA,Utilidade Pública
ENGI11.SA,Utilidade Pública
CPFE3.SA,Utilidade Pública
TAEE11.SA,Utilidade Pública
MGLU3.SA,Consumo Cíclico
RENT3.SA,Consumo Cíclico
LREN3.SA,Consumo Cíclico
CYRE3.SA,Consumo Cíclico
MRVE3.SA,Consumo Cíclico
COGN3.SA,Consumo Cíclico
ABEV3.SA,Consumo não Cíclico
ASAI3.SA,Consumo não Cíclico
BEEF3.SA,Consumo não Cíclico
SLCE3.SA,Consumo não Cíclico
SMTO3.SA,Consumo não Cíclico
PCAR3.SA,Consumo não Cíclico
WEGE3.SA,Bens Industriais
RAIL3.SA,Bens Industriais
VAMO3.SA,Bens Industriais
POMO4.SA,Bens Industriais
ECOR3.SA,Bens Industriais
RAPT4.SA,Bens Industriais
HAPV3.SA,Saúde
RADL3.SA,Saúde
RDOR3.SA,Saúde
HYPE3.SA,Saúde
FLRY3.SA,Saúde
QUAL3.SA,Saúde
EOF
```

Depois baixe as ações (~1 min). O script usa as mesmas datas da PETR4 e pula as que já têm CSV:

```bash
uv run python redes_neurais_2026_2/projeto/dados/baixar.py --universo
```

Cada linha impressa deve mostrar `1248 2021-11-16 2026-11-13`. O download grava os sha256 novos no `manifesto.json`, que aparece como modificado no git. Isso é esperado.

### Limitações dos dados baixados de novo

- **Os preços não são os mesmos do estudo.** O Yahoo Finance reajusta os preços passados a cada provento. Num teste em 2026-11-29, só 4 das 47 ações tiveram o mesmo sha256 do estudo. Por isso os resultados do FinGAT não reproduzem exatamente os de `resultados-7.md`. Os da GRU e do HDFM reproduzem, porque usam só a PETR4 versionada.
- **O `universo.csv` acima tem só as 48 ações escolhidas**, não as 74 candidatas originais. O FinGAT seleciona as mesmas 48. O `gru_mais_dados.py` usa todas as ações completas do universo e treinaria com 48, e não com as 66 do estudo.
- Uma ação que deixar de existir no Yahoo Finance, ou que ficar com menos pregões, sai do universo. Se isso deixar um setor com menos de 6 ações, o setor inteiro sai. Os motivos de exclusão ficam no `config.json` de cada execução.

## O que não está no repositório

| Caminho                                | Por quê                                                     |
| -------------------------------------- | ----------------------------------------------------------- |
| `artigos/*.pdf`                        | Direitos autorais. As referências estão em `referencias.bib`. |
| `projeto/execucoes/`, `execucoes_relatorio/` | Saídas das execuções. São geradas pelos scripts acima.   |
| `redes_neurais_2026_2/figuras/`        | Geradas por `figuras.py` e `figuras_slides.py`.              |
| Snapshots das 48 ações e `universo.csv` | Ver [Dados](#dados).                                        |
