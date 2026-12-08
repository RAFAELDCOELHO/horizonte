# Sinais ex-ante do corte do ONS no NE: pesquisa de fontes (candidatas a H81)

Escrito em 2026-10-22. **Pesquisa de fontes, sem pré-registro e sem código de modelo.** A única medição é uma checagem descritiva no período de desenvolvimento (2025-01..2026-10), já visto por dezenas de estudos: ela serve para ordenar as candidatas e não tem poder de veredito.

## Por que procurar fora da meteorologia

- A H78 mostrou que o gargalo é a retenção. A solar em duas etapas perde da produção (CRPS −2,78 %), mas o oráculo da retenção daria +40,4 %.
- A logística de risco de corte (`curtailment_risk.md`) não bate a taxa móvel de 30 dias: BSS +0,043, IC −0,025 a +0,110.
- A H74 (faixa por tercil do P(corte)) e o torneio do corte (`curtailment_tournament.md`, `potential_target.md`) também não passaram.
- Todas essas tentativas usam o mesmo tipo de informação: NWP, calendário e o corte realizado até D-1. Falta um sinal do **sistema** (carga, programação do operador, preço).
- Na Cacimbas, o motivo dominante é o ENE (razão energética): ~48 % das horas de dia, contra CNF ~10 % e REL ~5 % (`cacimbas_cut_drivers.md`).

## Como o ONS decide o corte ENE

Fonte: NT-ONS DOP 0022/2025, "Critérios para Gestão de Excedentes Energéticos".

- O ENE é **controle de frequência em carga leve**. Historicamente cai em sábados, domingos e feriados. Cada vez mais cai também em dias úteis, porque a carga líquida diurna fica baixa com a FV centralizada e a MMGD.
- Ordem de redução do excedente:
  1. hidro sem vertimento;
  2. térmicas fora do mérito;
  3. hidro com vertimento;
  4. só então eólica e solar.
- A execução é um **rateio no SIN inteiro**, proporcional ao ponto de partida de cada usina. Só é ajustada onde há limite de transmissão.
- O corte é **previsto na programação diária** por submercado e fonte e executado em tempo real.
- Na apuração, o REL prevalece; entre CNF e ENE, vale o motivo de maior duração (item 7.1).
- Consequência para o modelo: o sinal certo é **sistêmico** (carga do SIN, corte programado do SIN inteiro), não a meteorologia local de uma usina.
- Regulação: a REN ANEEL 1.030/2022 criou REL, CNF e ENE. Segundo fontes secundárias, só o REL é ressarcido. A Lei 15.269/2025 ampliou a compensação, e a ANEEL suspendeu os ressarcimentos por 90 dias em 2026-01-20. O status atual não foi confirmado e o texto da REN não foi lido (a ANEEL respondeu 403).

## Fontes avaliadas

Horário em BRT (UTC-3). "Point-in-time" quer dizer que dá para reconstruir o que se sabia em D às 13:00. A emissão D+1 é às 13:00 de D.

| fonte | URL | horário de publicação (evidência) | histórico | acesso/licença | point-in-time? | campos úteis | nota (1–5) |
|---|---|---|---|---|---|---|---|
| **Previsão × programado do ONS** (`programacao_x_previsao`) | `ons-aws-prod-opendata.s3.amazonaws.com/dataset/programacao_x_previsao/PROGRAMACAO_X_PREVISAO_AAAA_MM_DD.csv` | O arquivo do dia X sai ~17–21 h de X−1 (S3 `Last-Modified`: o de 22/10 às 17:55 de 21/10; a H68 mediu 19:01–19:47). Às 13:00 de D já existe o **plano de D**; o de D+1 ainda não | 2024-10-01 em diante (~750 arquivos; cache local em `data/raw/ons_programacao/xprev/`) | aberto, sem login | **quase**: o histórico é o consolidado e o ONS pode regravar. A cópia ao vivo é arquivada desde 2026-10-18 (`data/ons_forecast/`, com `Last-Modified` e sha256) | `val_previsao` e `val_programado` por `cod_usinapdp` e por meia hora (~630 pontos do SIN). `previsão − programado` = corte planejado | **5** como plano de D (lag 1); o plano de D+1 só às ~19 h (já explorado pela H68) |
| PDO por usina (`programacao_diaria`) | `.../dataset/programacao_diaria/PROGRAMACAO_DIARIA_AAAA_MM_DD.csv` | igual ao anterior (~17–21 h de D−1) | 2024-10-01 em diante | aberto | quase, como acima | `val_geracaoprogramada`, `val_disponibilidade`, `val_razaoeletrica`, `val_ordemmerito`, `val_inflexibilidade`, `val_exportacao` | 3: mais rico que o anterior; o mesmo lag |
| **Carga programada** | `apicarga.ons.org.br/prd/cargaprogramada?dat_inicio=&dat_fim=&cod_areacarga=NE` | D+1 já disponível às 09:54 de D (testado em 22/10: pedindo 23/10 voltaram 48 meias horas; pedindo 24/10, nenhuma). A hora da primeira publicação não foi medida | desde 2022 (o início não foi bisseccionado) | aberto, sem token | **não confirmado**: a API devolve só o valor atual, sem carimbo de versão. Precisa de arquivo diário próprio | `val_cargaglobalprogramada` (MWmed por meia hora). MAPE contra a carga verificada em 20/10: 1,48 % (um dia só) | 4: a carga leve é o mecanismo do ENE |
| Intercâmbio NE–N/SE (`intercambio_nacional_ho`) | `dados.ons.org.br/dataset/intercambio-nacional` | 12:00 e 19:00, só até D−1 | 2000 em diante | CC-BY | não (consolidado) | `val_intercambiomwmed`, `val_intercambioprogmwmed` | 2: só como defasagem |
| Limites de exportação do NE (RNE, EXPNE, FNS, FNESE) | nenhum dataset | — | — | — | — | não existe nos 94 prefixos do S3 | 1 |
| Fluxo controlado (`programacao_fluxo_controlado`) | S3, mesmo padrão | ~17–21 h de D−1 | 2024-10 em diante | aberto | quase | 40 elementos, nenhum é limite do NE | 1 |
| Balanço DESSEM de D+1 (`balanco_dessem_geral`, `balanco_dessem_detalhe`) | S3, mesmo padrão | mediana 16:26 de D; faixa 13:13–21:49 em 52 dias (S3 `LastModified`); **nenhum antes das 13:00** | 2025-05-23 em diante (cache local em `data/raw/ons_programacao/dessem/`) | aberto | fraco: 13 % dos últimos 60 arquivos foram regravados | demanda, eólica, FV, MMGD, hidro e térmica por subsistema; o corte já vem aplicado (eólica do NE de 22/10: 8,6 GW ao meio-dia contra 21,2 GW à noite) | 4 como conteúdo; só serviria a uma emissão depois das ~16:30 |
| CMO semi-horário (`cmo-semi-horario`, S3 `dataset/cmo_tm/`) | `dados.ons.org.br/dataset/cmo-semi-horario` | "12 h e 19 h" (página); o arquivo das 19:00 de 21/10 já trazia 22/10 inteiro. Às 13:00 de D há o CMO de D | 2020 em diante | aberto | incerto ("verificações de consistência") | `val_cmo` por subsistema e meia hora; pode ser zero ou negativo, enquanto o PLD tem piso | 3 |
| PLD horário (CCEE) | `dadosabertos.ccee.org.br/dataset/pld_horario` (já em `src/data/sources/ccee_pld.py`) | o CSV das ~13:00 de 22/10 tinha o dia 22 inteiro (R$ 57,31, o piso, nos quatro submercados) e nada de 23/10. A regra mira a publicação de D+1 até as 20:00 (monitor da CCEE de fev/2021: "Publicado até 20h" em 10 de 10 dias); a hora real de 2026 não foi medida | 2021 em diante | CC-BY 4.0; o Akamai bloqueia o curl | não: um arquivo anual sem versão | PLD do NE no piso, desacoplamento NE/SE | 2 |
| Decks do DESSEM (entrada e saída) | SINtegre | o ONS entrega o deck até as 16:00 de D (GT Abraceel/ONS, 2023-11-06, p. 5); os decks diários são públicos "no dia seguinte" | desde 2018–2019 | login de agente | não serve ex-ante | carga, renováveis, intercâmbio, restrições | 2 |
| PDO no SINtegre (PDI, RDE, PDF) | SINtegre | prazo 21 h, até 23 h (apresentação da Abraceel de 2024) | — | restrito aos agentes | — | restrição prevista por submercado e fonte | 1 de acesso (seria 5 de conteúdo) |
| Intervenções em linhas (SGI) | — | não há dataset aberto de intervenções futuras | — | cadastro dos agentes | — | explicaria CNF/REL | 1 |
| IPDO e BDO | `ons.org.br/paginas/resultados-da-operacao/boletins-da-operacao`, `sdro.ons.org.br` | o IPDO não guarda histórico; o BDO sai "a partir das 15:00" | só o BDO tem arquivo | aberto | consolidado | corte do dia por subsistema, eventos | 1 a 2 |
| Hidrologia do São Francisco (ANA SAR, ONS) | `ana.gov.br/sar0/MedicaoSin`, `dados-hidrologicos-res` | não confirmado | longo | aberto | provavelmente revisado | defluência de Sobradinho e Xingó | 1: piso quase constante na faixa Normal; a NT põe a hidro **antes** do corte renovável |

## Checagem descritiva: o plano de D antecipa o corte de D+1?

Script de rascunho, fora do repo, nada versionado. Alvo: corte relevante da usina em D+1, isto é, mais de 5 % da energia potencial, todos os motivos (`curtailment_daily_<usina>.parquet`, coluna `y`).

O que já se sabe às 13:00 de D:
- `y_lag2`: o corte realizado de D−1;
- `trail30`: a taxa móvel de 30 dias até D−1;
- `pl_D`: o corte planejado de D **na própria usina**, `Σ(previsão − programado)⁺ / Σ previsão`, do cache `data/operational/ons_forecast/`;
- `ne_D`: o mesmo, somado em **todos os ~630 pontos do SIN**, dos arquivos `xprev`.

Para comparação há o teto `pl_T`, o plano do próprio D+1, que só sai depois da emissão.

Logística walk-forward com refit mensal (C = 0,3, como a de produção), base = `logit(trail30)` + `y_lag2` + fim de semana. A base de 2025-01-02..2026-10-12 tem 645 dias; a parte walk-forward (2025-04..2026-10) tem 560. IC: bootstrap de blocos de 7 dias, 2000 réplicas.

| usina | AUC `y_lag2` | AUC `trail30` | AUC `pl_D` | AUC `ne_D` | AUC `pl_T` (teto) | BSS de +`pl_D` sobre a base | BSS de +`ne_D` sobre a base | BSS do teto +`pl_T` |
|---|---|---|---|---|---|---|---|---|
| Cacimbas | 0,602 | 0,600 | 0,691 | 0,701 | 0,775 | +0,011 [+0,007; +0,015] | **+0,017 [+0,011; +0,022]** | +0,018 [+0,013; +0,023] |
| Malhadinha | 0,650 | 0,699 | 0,690 | 0,700 | 0,788 | +0,004 [+0,002; +0,007] | **+0,008 [+0,004; +0,013]** | +0,012 [+0,008; +0,015] |

Correlação de Spearman com os MWh de ENE de D+1 na Cacimbas: `pl_D` +0,33, `ne_D` +0,26, `y_lag2` +0,13 e `pl_T` +0,58.

Leitura:
- O plano de D, sobretudo o do **SIN inteiro**, já carrega informação que o corte realizado de D−1 e a taxa de 30 dias não têm. A AUC sobe de ~0,60 para ~0,70 na Cacimbas.
- Na forma diária e linear, o `ne_D` chega perto do teto `pl_T`. Isso é coerente com o rateio nacional do ENE: o regime de excedente persiste de um dia para o outro.
- O BSS é pequeno porque a forma é fraca (um número por dia, entrando de forma linear). Onde isso deve pesar é na **retenção horária** da H78, que tem +40 % de espaço.

Ressalvas:
- O histórico é o consolidado, e o plano pode ter sido regravado.
- A janela é a de desenvolvimento.
- O alvo é "qualquer motivo", não só ENE.
- O IC dos blocos de 7 dias pode ser estreito demais para uma razão de Brier.

## Ranking das candidatas a H81

1. **Corte planejado do ONS para D (plano publicado em D−1 ~19 h), do SIN e da usina, como estado do corte com defasagem 1.**
   - Por que é a primeira:
     - é o sinal mais forte disponível às 13:00;
     - tem o mecanismo documentado (rateio nacional);
     - o histórico desde 2024-10 já está em cache;
     - a cópia ao vivo point-in-time é gravada desde 2026-10-18 por `archive-ensembles.yml`: o arquivo de D+1 gravado às 20:30 de D é exatamente o plano que a emissão do dia seguinte vai ler.
   - Uso natural:
     - como coluna da retenção horária da H78: retenção planejada da mesma hora em D, mais a média diurna do SIN;
     - como coluna do risco de corte da H18;
     - como estado do corte das usinas, no lugar do realizado de D−1 ou somado a ele.
   - Risco a pré-registrar: a diferença entre o consolidado e a cópia ao vivo, medida antes de qualquer veredito, como na H68.
2. **Carga líquida programada de D+1: carga programada do ONS menos a nossa própria q50 eólica e solar do NE das 13:00.**
   - O mecanismo do ENE é a carga leve, e a carga de D+1 está publicada antes das 10:00 de D.
   - Falta, antes de qualquer número:
     - começar um arquivo diário próprio, porque a API não guarda versões;
     - confirmar se `cod_areacarga` aceita o SIN e os outros subsistemas, porque o ENE é rateado no país inteiro.
   - O histórico de 2022 em diante serve para desenvolvimento; a validação de revisões só vem do arquivo prospectivo.
3. **CMO semi-horário do NE em D, com defasagem 1 (o PLD fica de fora).**
   - Nenhum preço de D+1 existe às 13:00.
   - Na checagem descritiva da pesquisa da CCEE (Cacimbas; ENE por meia hora; treino em 2025, teste em 2026-01..10; logística com hora do dia e fim de semana), o CMO do mesmo dia somou algo: AUC de 0,928 para 0,947, e de 0,715 para 0,779 só nas 9–16 h.
   - O PLD no piso não somou: a AUC caiu de 0,717 para 0,616 nas 9–16 h. O piso é frequente demais para separar os dias.
   - Esses números usam o preço **do próprio dia-alvo**. Às 13:00 só existe o CMO de D, então o ganho real é menor e ainda não foi medido.
   - Fica em terceiro, provavelmente redundante com a candidata 1, que vem do mesmo processo de programação.

Emissão intermediária, sem candidata a H81 por enquanto: o balanço DESSEM de D+1 sai por volta de 16:30 (mediana) com o corte já aplicado por subsistema. É informação de primeira ordem 3 horas antes do plano por usina das ~19 h. Só vale estudar se o produto aceitar uma emissão às ~17 h.

Descartadas para as 13:00:
- limites de intercâmbio: não há dataset;
- SGI: não é aberto;
- PDO do SINtegre: restrito e tardio;
- IPDO e BDO: sem histórico ou tardios;
- hidrologia do São Francisco: piso constante e sem ligação documentada com o ENE.

Se a emissão pudesse sair depois das ~19 h, o plano de D+1 seria o sinal ideal: na Cacimbas, ~90 % das meias horas com corte programado acima de 1 MW tiveram ENE (50 dias, só concordância). Mas isso já é a H68 (reemissão da noite), em que a Cacimbas falhou por pouco.

## O que a literatura e o mercado dizem

Não achamos artigo que reporte a skill da previsão day-ahead do corte em CAISO, ERCOT, NEM, Chile ou China, nem estudo acadêmico que preveja o constrained-off do NE.

| referência | região | alvo | preditores | resultado |
|---|---|---|---|---|
| Acun et al. (2024), arXiv:2405.18526 | EUA, nodal | corte definido como LMP abaixo de um limiar | LMP, demanda e geração, intercâmbio, restrições de transmissão, GFS | posicionamento, sem métrica |
| Shams et al. (2021), Energy Convers. Manag. 250:114892 | CAISO | volume de corte eólico e solar | carga, geração por fonte, importações | random forest melhor no CV (lido só o resumo) |
| Titz, Pütz, Witthaut (2023), arXiv:2307.12636 | Alemanha | volume de redispatch | vento, hidro, comércio transfronteiriço | XAI, sem métrica no resumo |
| Kaur, Aujla, Mahmud (2023), IEEE SmartGridComm | Austrália do Sul | preço negativo | saldo demanda-geração, bateria, FCAS | LightGBM quantílico (só resumo) |
| Okamura, PSR (2026-04-21), "Analysis of Curtailment in Brazil: A Perspective Using PSR Tools", no site da PSR (psr-inc.com) | Brasil | corte horário de médio e longo prazo | demanda, mix, hidrologia, interligação | não é D+1; o NE chegou a 15 % do potencial num mês de 2024 |

O consenso conceitual é carga líquida, exportação contra o limite e preço baixo. No Brasil, a parcela energética cresceu: 54 % das reduções eólicas e 69 % das solares (Cenário Energia/BTG, 2026-01-05). O corte eólico médio no 4º tri/2025 foi de 33,7 % no RN e 30,5 % no CE (mesma fonte).

## Pendente

- A hora real de publicação do PLD de D+1 em 2026. Medir exige sondar o CSV a cada 10 min entre 16:00 e 21:00 por 5 dias, a partir de um host que o Akamai não bloqueie.
- Se o `LastModified` do S3 marca a primeira gravação ou a última regravação. Até a cópia ao vivo (`data/ons_forecast/`) acumular, os números do histórico consolidado são otimistas: na pesquisa da CCEE, 5 % dos arquivos do plano dos últimos 60 dias foram regravados depois de começado o dia-alvo.
- O corte planejado mistura ENE e CNF; não separamos.
- A taxa de ENE: 27 % das meias horas na pesquisa da CCEE (dia inteiro) contra ~48 % das horas de dia em `cacimbas_cut_drivers.md` (06–17 h, hora com qualquer meia hora cortada). A diferença parece vir do denominador; não foi reconciliada.
- O prazo oficial do PDO no Submódulo 4.5 não foi lido: o servidor do ONS recusou a conexão.
- A hora da primeira publicação da carga programada de D+1, e se ela é revisada ao longo do dia.
- Achado lateral, já corrigido em 2026-10-22: o docstring de `src/data/sources/ons_curtailment.py` trocava os rótulos de CNF e REL. No dicionário do ONS, REL = indisponibilidade externa e CNF = requisitos de confiabilidade; a troca era só de rótulo, sem efeito numérico. O CSV de corte sai por volta de 12:07; a página do ONS diz "às 12h e 19h".
