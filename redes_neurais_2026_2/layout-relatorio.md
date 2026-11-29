# Layout do relatório: GRU, FinGAT e HDFM na previsão da PETR4

> **RASCUNHO para revisão (2026-11-29).** O relatório segue o fluxo da [apresentação](https://claude.ai/artifact/WTACu6BfCN8NTRrw2nyYwo), slide a slide, e conta só o que foi apresentado. Cada seção indica de que slides vem, o que diz e de onde saem os números. O que foi analisado, mas não entrou na apresentação, está listado no fim (§ "O que fica de fora") e não entra no relatório.

**Título:** _GRU, FinGAT e HDFM na previsão da PETR4: a arquitetura dos artigos melhora uma GRU básica?_
**Autor:** Arthur Lima Silva (Mestrado, PPGIA/UFRPE). Disciplina de Redes Neurais, 2026.2.

**Formato:** o do template em [`latex/`](../latex/main.tex), com o preâmbulo dele sem mudança. O documento usa A4, Times 12 pt, margens de 2,54 cm e as seções no padrão "1. Título". O bloco de identificação traz título, autor, afiliação e e-mail. O Resumo e o Abstract vêm em itálico, recuados. A bibliografia usa biblatex com o estilo autor-data em maiúsculas. Depois da Conclusão vem a "Declaração do uso de IA", sem número. O relatório fica em `redes_neurais_2026_2/relatorio/`, com `main.tex`, `referencias.bib` e `figuras/`, e compila com `latexmk -pdf main.tex`. A pasta `latex/` é só referência local: está no `.gitignore` e não sobe para o GitHub.

**Identificação:** Arthur Lima Silva, Departamento de Estatística e Informática, Universidade Federal Rural de Pernambuco (UFRPE), Pernambuco, Brasil. E-mail: `arthur.limas@ufrpe.br`.

---

## 0. Resumo e Abstract

Um parágrafo de 10 a 20 linhas, como pede o template. O Abstract é a tradução em inglês. O conteúdo do parágrafo:

- **A pergunta:** o que as arquiteturas de dois artigos (FinGAT e HDFM) acrescentam a uma GRU básica?
- **Como foi feito:** os modelos usam a mesma GRU, os mesmos dados, a mesma divisão e a mesma régua.
- **O resultado:** no teste, nenhum modelo supera a referência ingênua "amanhã = hoje".
- **O passo seguinte:** nem mais treino nem mais dados fizeram a GRU aprender. Com preço e volume dos últimos 120 dias, não há sinal útil para o dia seguinte.

- **Fonte:** slides 1, 2, 8, 9 e 10.

## 1. Ideia central

Apresenta a pergunta do trabalho: os artigos propõem arquiteturas sofisticadas em volta de uma GRU, e quanto disso se paga? Para isolar o efeito da arquitetura, o estudo trava todo o resto. Os três pontos do slide viram três parágrafos curtos:

- **A mesma GRU em todos:** 1 camada de 128 unidades. Muda só o que cada artigo põe em volta dela.
- **Os mesmos dados:** PETR4 diária, 1.248 pregões (nov/2021 a nov/2026). A divisão é por data, com 80 % para treino, 10 % para validação e 10 % para teste, e a janela é de 120 dias.
- **A mesma régua:** 5 sementes por modelo e até 100 épocas, com a época escolhida pela validação. Todos são comparados com o ingênuo "amanhã = hoje".

- **Fonte:** slide 2 e as notas dele.

## 2. Modelos utilizados

### 2.1. Visão geral

A tabela do slide 3 tem cinco linhas: a GRU, as duas versões do FinGAT e as duas do HDFM. As colunas são o artigo de origem, o que o modelo acrescenta à GRU e o número de parâmetros. Uma frase explica a diferença de tarefa: GRU e HDFM preveem o preço do dia seguinte, enquanto o FinGAT prevê alta ou baixa de 48 ações da B3 e por isso só entra na comparação de direção.

É aqui que entram os **trabalhos relacionados**: cada artigo é citado ao apresentar o modelo que vem dele (Cho et al., 2014; Hsu et al., 2023; Li et al., 2024; Haryono et al., 2023).

- **Fonte:** slide 3.

### 2.2. Por que duas versões do FinGAT

O código que os autores publicaram não é o modelo descrito no artigo. Uma tabela mostra os cinco pontos em que os dois divergem:

| Ponto               | Código dos autores            | Texto do artigo               |
| ------------------- | ----------------------------- | ----------------------------- |
| Perda               | MAE + BCE + ranking           | ranking + BCE (δ = 0,01) + L2 |
| Longo prazo         | só atenção sobre as semanas   | GRU com atenção               |
| Taxa de aprendizado | 0,05, fora da busca do artigo | 0,001                         |
| Passo de treino     | 1 dia por passo               | lote de 128 dias              |
| Atenção no grafo    | a ação atende a si mesma      | só às outras ações            |

Como não dá para saber qual das duas os autores usaram nos resultados, as duas viraram modelos. O que elas têm em comum: as 48 ações da B3 (8 setores × 6), a GAT escrita à mão no lugar do PyTorch Geometric e a padronização feita só com os dados do treino. O código original padroniza com a série inteira, e isso vaza o teste.

- **Fonte:** slide 4 e as notas dele.

### 2.3. Por que duas versões do HDFM

O HDFM decompõe o preço em 12 subséries (CEEMDAN, entropia amostral, K-means e VMD), prevê cada uma com uma GRU e soma as previsões. A normalização do artigo é um min-max por subsérie (Eq. 20), e ela falha na PETR4. Ajustado no treino, que vai de R$ 7,72 a ~32, o min-max não cobre a validação (até ~47) nem o teste (até 59,68), e uma GRU não extrapola o nível.

- **A:** min-max, a leitura literal do artigo.
- **B:** diferença por janela, a mesma ideia da GRU, adaptada às subséries.

As duas usam a decomposição **causal**, em que cada dia só vê o próprio passado.

- **Fonte:** slide 5 e as notas dele.

### 2.4. Por que não o TEGRU

O terceiro artigo (Haryono et al., 2023) combina um encoder Transformer com uma GRU, alimentados por um indicador de sentimento de notícias indonésias (IndoBERT com aprendizado ativo). Não há fonte de notícias para a PETR4. Sem ela, sobraria só uma arquitetura quase sem hiperparâmetros informados, e a contribuição principal do artigo não seria avaliada. No lugar dele entraram as duas versões de FinGAT e de HDFM: 5 modelos de 2 artigos, em vez de 4 de 3. O TEGRU continua citado como fonte de duas métricas: a acurácia de direção para quem prevê preço e o AcMAPE.

- **Fonte:** slide 6 e as notas dele.

## 3. Escolha da GRU principal

Antes de comparar os modelos, foi escolhida a GRU que vai dentro de todos. A grade cruzou 2 entradas, 6 janelas, 9 arquiteturas e 3 sementes, o que deu 324 treinos. A escolha foi feita só na validação, com o mesmo protocolo da comparação final e sem tocar no teste.

- **Tabela:** RMSE de validação das 9 arquiteturas na entrada e na janela escolhidas, mais o ingênuo. É a tabela do slide 7.
- **Resultado:** a escolhida foi OHLCV, janela de 120 dias e 1 camada de 128 unidades, com RMSE de validação de 0,688 contra 0,712 do ingênuo. É só 3,4 % melhor, dentro do ruído entre sementes, e a grade inteira fica praticamente empatada. A acurácia de direção ficou em torno de 0,66 em todas, igual à do ingênuo. Este ponto prepara o §5.

- **Fonte:** slide 7 e as notas dele. Os números estão em `resultados-2b.md`.

## 4. Comparação entre os 5 modelos

Os resultados no teste: 125 dias, de 19/05 a 13/11/2026, com 5 sementes por modelo.

- **Tabela:** a do slide 8. As linhas são os 5 modelos e o ingênuo, e as colunas são RMSE, MAE, MAPE, R² e direção com o intervalo de Wilson de 95 %.
- **Leitura**, um parágrafo:
  - a GRU fica colada no ingênuo, um pouco pior (RMSE de 1,045 contra 1,031);
  - o HDFM B fica um pouco pior que a GRU (1,298), e o A bem pior (2,747), como a faixa de preços do §2.3 fazia esperar;
  - os dois FinGAT dão exatamente a acurácia de direção do ingênuo (0,536), com desvio zero entre sementes, o que já indica um problema;
  - os intervalos de Wilson de todos se sobrepõem e incluem 50 %.

- **Fonte:** slide 8 e as notas dele. Os números estão em `resultados-7.md` §5.1.

## 5. Um passo para trás: tentar melhorar a GRU

### 5.1. O problema

Nenhum modelo aprendeu mais que o ingênuo:

- **FinGAT:** os dois colapsaram. A probabilidade de alta fica em torno de 0,51 todo dia, então eles dizem "alta" sempre, e a acurácia é só a fração de dias de alta do período.
- **GRU:** treino e validação ficam planos desde a terceira época, no nível de prever variação zero. A época escolhida pela validação é só uma oscilação de ruído.

Uma frase diz que a implementação da validação foi conferida e não é a causa. A pergunta seguinte foi: a GRU não aprende por falta de treino ou por falta de dados?

- **Fonte:** slide 9 e as notas dele.

### 5.2. Mais treino: 1.000 épocas e três taxas de aprendizado

Com lr 0,001, a rede finalmente aprende o treino, até decorá-lo, e a validação faz a curva em U. O melhor ponto continua antes da época 100, no mesmo nível de antes. Com lr 0,01 e 0,1, o treino fica instável. Conclusão: o problema não é a taxa de aprendizado nem o número de épocas.

- **Figura:** a perda por época com lr 0,001 (`figuras/slide_perda_gru_otimizacao.png`). Entra um placeholder genérico, e você troca pela imagem da máquina do estudo.
- **Fonte:** slide 10, à esquerda.

### 5.3. Mais dados: 66 ações no treino

O treino passou a juntar 66 ações da B3, 66 vezes mais amostras, com a época escolhida pela validação da PETR4. A rede não consegue nem ficar abaixo do nível de prever variação zero no treino. Na PETR4, o RMSE de validação fica praticamente igual: 0,681, contra 0,686 antes. Conclusão: o problema não é falta de dados.

- **Figura:** a perda por época com 66 ações (`figuras/slide_perda_gru_mais_dados.png`). Também entra como placeholder, para trocar depois.
- **Fonte:** slide 10, à direita.

## 6. Conclusão

Responde à pergunta do título: no mesmo protocolo, nem o FinGAT nem o HDFM melhoram a GRU, e nenhum deles supera o ingênuo.

As duas tentativas apontam a causa. Com 120 dias de preço e volume como entrada, não há sinal útil para o retorno do dia seguinte: ou falta informação na entrada, ou o alvo é praticamente imprevisível.

Trabalhos futuros: entradas externas (petróleo, câmbio, Ibovespa, notícias) e alvos de prazo mais longo.

- **Fonte:** notas dos slides 9 e 10.

## Declaração do uso de IA

Seção sem número, exigida pelo template. O texto do `latex/main.tex` não serve aqui, porque diz que a IA não foi usada para gerar ou analisar dados nem para produzir resultados.

**Rascunho**, para você revisar antes da entrega. Os trechos entre colchetes são os que eu não tenho como confirmar:

> Este trabalho utilizou a ferramenta de inteligência artificial generativa Claude Code (Anthropic, [modelo]) como assistente, entre [mês] e novembro de 2026. A ferramenta foi usada em quatro frentes:
>
> 1. ler os artigos-fonte e manter o registro de rastreabilidade que associa cada afirmação da seleção dos artigos e da apresentação ao trecho do artigo de origem;
> 2. escrever e revisar o código dos modelos, do treino, da avaliação e dos testes, a partir das decisões registradas no guia de implementação;
> 3. conferir as execuções e a lógica de validação;
> 4. montar os slides da apresentação e redigir a primeira versão deste relatório.
>
> As perguntas do estudo, a escolha dos artigos, as decisões de protocolo (dados, divisão, métricas e configurações) e a interpretação dos resultados foram definidas ou aprovadas pelo autor. O autor também [revisou o código e] revisou o texto, e conferiu os números nos arquivos gerados pelas execuções. Os resultados vêm da execução do código e não foram produzidos pela ferramenta. A responsabilidade pelo conteúdo é integralmente do autor.

## 7. Referências

As seis do slide 11, geradas pelo biblatex a partir do `referencias.bib`:

- Brown, Cai e DasGupta (2001)
- Cho et al. (2014)
- Haryono et al. (2023)
- Hsu et al. (2023)
- Li et al. (2024)
- Wilson (1927)

---

## O que fica de fora

Os pontos abaixo foram analisados, mas não entraram na apresentação. Os documentos do repositório continuam a registrá-los.

| Assunto                                                                                     | Onde está                                            |
| ------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| Fundamentação teórica: portas da GRU, GAT, CEEMDAN, VMD, entropia amostral                  | guia, Etapas 3 e 4                                   |
| Detalhes do protocolo: alvos alinhados entre janelas (D-17), normalização por janela (D-20) | `condicoes-do-estudo.md`, guia §6.1                  |
| Vazamento da decomposição da série inteira no HDFM                                          | `resultados-7.md` §5.2                               |
| FinGAT nas 48 ações (a ACC do artigo)                                                       | `resultados-7.md` §5.3                               |
| Custo computacional: tempo por época, VRAM, época escolhida                                 | `resultados-7.md` §5.5                               |
| Figuras do relatório antigo: previsto × real, vazamento, faixa do treino, estudo da GRU     | `projeto/figuras.py`                                 |
| Lista de limitações (L-NN), desvios dos artigos e as 15 modificações no código do FinGAT    | guia §6.3, `condicoes-do-estudo.md` §10, `ORIGEM.md` |
| Verificação detalhada da validação                                                          | `validacao.md`                                       |
| Apêndices: hiperparâmetros, resultados por semente, grade completa da GRU                   | `condicoes-do-estudo.md` §3, `resultados-2b.md`      |
