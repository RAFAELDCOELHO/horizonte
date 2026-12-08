# Referências externas da previsão D+1 eólica e solar, ao lado do serviço

Escrito em 2026-10-24. **É descritivo**: não é hipótese, não tem veredito e não promove nada. O objetivo é pôr os números do serviço ao lado do que operadores e literatura publicam sobre o erro da previsão day-ahead, sempre na mesma definição, e dizer com franqueza onde estamos.

**Regras deste documento**

- Uma referência só entra na tabela 1 se a fonte primária foi aberta e o número foi lido nela.
- "Texto/tabela" quer dizer que o número está escrito na fonte.
- "Gráfico" quer dizer que o número foi lido de um gráfico renderizado da página. A precisão é de cerca de ±0,2 p.p. e a definição da métrica foi conferida no texto.
- As fontes não verificadas aparecem na lista 1b, sem número.
- Os nossos números vêm de `docs/results/standard_metrics.md` (H89), que está no main, e de `data/processed/standard_metrics/results.json`, gerado na mesma execução. Quando um número vem de outra fonte, isso está dito ao lado dele.

## 1. Referências verificadas

| # | Fonte | Local exato | Métrica e normalizador | Horizonte e resolução | Agregado e capacidade | Período | Valor publicado | Corte no alvo | Leitura |
|---|---|---|---|---|---|---|---|---|---|
| R1 | Kazmi, H.; Tao, Z. (2022). *How good are TSO load and renewable generation forecasts: Learning curves, challenges, and the road ahead*. Applied Energy 323, 119565. DOI 10.1016/j.apenergy.2022.119565. Versão do autor: https://lirias.kuleuven.be/retrieve/672627 | Tab. 2 (eólica, p. 18 da versão do autor), Tab. 3 (solar, p. 24), Eqs. 3–5 (p. 9) | WAPE = 100·Σ\|y−ŷ\|/Σ\|y\| (normalizado pela geração **média**); rMAE = MAE_TSO/MAE da "daily persistence"; MAE em MW | Day-ahead dos TSOs na ENTSO-E Transparency Platform. A hora de emissão varia e não é declarada ("às vezes 36 a 40 h", §2.3.2). Dados reduzidos a passo horário | Nacional, 16 países. A tabela não traz capacidade | 2017–2021 | **Eólica** (WAPE % / rMAE): DE 10,1 / 0,20; ES 7,3 / 0,19; FR 11,5 / 0,24; DK 12,2 / 0,21; PL 12,3 / 0,22; PT 14,1 / 0,25; SE 5,9 / 0,14; IT 18,4 / 0,36; BE 19 / 0,29; AT 24,6 / 0,3; MAE DE 1343 MW. **Solar** (WAPE % / rMAE): DE 7,0 / 0,31; ES 8,4 / 0,45; IT 9,6 / 0,59; GR 9,3 / 0,49; FR 21,6 / 1,2; PL 22,8 / 0,91. Os autores apontam dados duvidosos para NL e CH | Não declarado | Texto/tabela |
| R2 | Hodge, B.-M. et al. (2012). *Wind Power Forecasting Error Distributions: An International Comparison*. NREL/CP-5500-56130. https://digital.library.unt.edu/ark:/67531/metadc841381/ (PDF do registro) | Tab. I (p. 8 do PDF da UNT) e legendas das Figs. 1–9 (pp. 4–7) | μ e σ do erro (previsão − realizado) dividido pela **capacidade instalada**. O artigo não traz MAE | Day-ahead. Prazos: DE 12–48 h, ES 1–48 h, DK 12–36 h, SE 16–40 h, FI 12–36 h, IE 6–144 h, ERCOT 8–32 h | DE 26 000 MW, ES 19 300, ERCOT 9 000, DK 3 871, SE 2 899, IE 1 557, FI 102 | 2010–2011 | σ/cap: DE 4,50 %, ES 5,14 %, DK 5,34 %, SE 6,03 %, FI 7,51 %, IE 8,27 %, ERCOT 11,87 %. μ/cap: DE +0,92 %, ES +1,62 %, ERCOT +1,17 % | Não declarado. O realizado de DE é extrapolado de parques de referência (~25 % da capacidade) | Texto/tabela |
| R3 | ONS (2018). *NT 151/2018 – Desenvolvimento Metodológico para Previsão de Geração de Fonte Eólica*. https://www.gov.br/mme/pt-br/arquivos/nota-t-cnica-ons-151-2018-desenvolvimento-metodol-gico-para-previs-o-de-gera-o-de-fonte-e-lica.pdf/@@download/file | Eq. 7.6 (p. 90); Fig. 129 (p. 113), curva "Combinado" | NMAPE_Pinst = 100·(1/N)·Σ\|P_verif − P_prev\|/P_inst, com a capacidade **evolutiva**, a da época (pp. 111–112). Equivale ao nosso NMAE % cap | Previsão eólica do ONS para a Programação Diária ("o alvo é o dia seguinte", p. 37; previsão D+1 desde jan/2017, p. 121). Passo de meia hora | Subsistema NE. A capacidade da época não aparece no texto lido | jan/2017–nov/2018 | Mensal de ≈ 3,9 % (set/2017) a ≈ 6,5 % (jan/2018); a maioria dos meses fica entre 4,5 % e 5,5 % | Geração verificada. Em 2017–18 o corte era raro, mas a NT não declara isso | Definição no texto; valores do gráfico |
| R4 | CAISO (2020). *Market Performance and Planning Forum*, março de 2020. https://www.caiso.com/documents/presentation-marketperformance-planningforum-march2020.pdf | Slides 40 ("Day-ahead wind forecast") e 41 ("Day-ahead solar forecast") | "MAPE = abs(Forecast – Actual)/Capacity", que é um NMAE % cap. Média mensal. O slide não diz se a solar inclui a noite | Day-ahead do CAISO | Frota do CAISO. O slide não traz capacidade | 2018, 2019, jan–fev/2020 | Eólica, mensal: 2018 de 3,7 % a 6,2 %, 2019 de 3,45 % a 6,55 %. A média aritmética das 12 barras dá ≈ 5,0 % nos dois anos (média calculada aqui, não publicada). Solar, mensal: 2018 de 3,4 % a 5,55 %, 2019 de 3,0 % a 5,95 % (média ≈ 4,2 %), jan–fev/2020 de 2,55 % a 3,2 % | Rodapé: "The 2017 generation data used for accuracy calculation contains the economically dispatched MW" | Definição no texto; valores do gráfico |
| R5 | Miettinen, J.; Holttinen, H. (2017). *Characteristics of day-ahead wind power forecast errors in Nordic countries and benefits of aggregation*. Wind Energy 20(6), 959–972. DOI 10.1002/we.2073. Resumo em https://cris.vtt.fi/en/publications/characteristics-of-day-ahead-wind-power-forecast-errors-in-nordic/ | Resumo (lido só o resumo) | MAE / capacidade instalada | Day-ahead | Regiões de quatro países nórdicos e o agregado nórdico | Não declarado no resumo | MAE médio das regiões 5,7 %; áreas pequenas acima de 8 %; agregado nórdico 2,5 %. A queda é forte até áreas de ~50 000 km² | Não declarado | Texto (resumo) |
| R6 | Browell, J. et al. (2025). *The Hybrid Renewable Energy Forecasting and Trading Competition 2024*. arXiv 2507.01579 | §3 (p. 10), Tab. 2 (p. 13), Tab. 4 (p. 28) | Pinball médio dos quantis de 10 % a 90 % (9 níveis), em MWh por meia hora, sem normalizar. É o score do GEFCom2014 | Day-ahead, envio até 09:20 UTC de D para as meias horas de D+1 | Hornsea 1 (1,2 GW) + solar do East England (~2,4 GW) = 3,6 GW | 20/02–19/05/2024 | SVK 22,18 (1º; dia 30,88, noite 13,48); UI BUD 23,18; Rnt 24,64; "quantopia" (referência forte dos organizadores) 25,38; Benchmark 53,58 (o benchmark ignorou a falha do cabo de exportação, p. 12) | Sim: a falha do cabo limitou a exportação e houve 37 h de parada por preço negativo (pp. 10–11) | Texto/tabela |
| R7 | Previsão oficial do ONS no NE (`val_previsao`, `val_programado`). Comparação já feita no repositório | `standard_metrics.md` (H89), `ons_compare_ne.md` (H61), `ons_compare.md` (H08–H10) | NMAE e NRMSE % cap, nas mesmas linhas da nossa previsão | O ONS publica ~19 h de D−1, cerca de 6 h depois da nossa emissão. O `val_programado` já traz o corte previsto | NE eólica, NE solar, Cacimbas, Malhadinha | 2025-01..2026-10 | Seções 2 e 3 | O realizado inclui o corte | Dado próprio |
| R8 | Hong, T.; Pinson, P.; Fan, S.; Zareipour, H.; Troccoli, A.; Hyndman, R.J. (2016). *Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond*. IJF 32(3), 896–913. Versão aberta: https://robjhyndman.com/papers/gefcom2014.pdf. Placar: suplemento do artigo (Appendix A), https://ars.els-cdn.com/content/image/1-s2.0-S0169207016000133-mmc1.zip, arquivo `GEFCom2014 Data/Provisional_Leaderboard_V2.xlsx` | Artigo: §3.2 (p. 900, pinball), §3.3 (p. 901, rating), Tab. 3 (p. 901), §6.1 (pp. 906–908, eólica), §7.1 (p. 908, solar). Placar: abas `W-score-0` e `S-score-0` (pinball semanal), `W-score-3`/`S-score-3` (rating) | Pinball médio sobre os quantis 1 a 99, "averaged over all target quantiles for all time periods over the forecast horizon and for all zones" (p. 900). Eólica: "All power measurements were normalized by the nominal capacity of the wind farm" (p. 908), logo o pinball está em fração da capacidade. Solar: **o normalizador não é declarado** no artigo nem no `Instructions.txt`; a solução da tarefa 15 vai de 0 a 0,74 nas três usinas, o que sugere fração da capacidade (inferido, não declarado) | Emissão diária à meia-noite, horária, "out to 24 h ahead" (p. 907): prazos de 1 a 24 h. NWP do ECMWF dado pela competição | Eólica: 10 parques na Austrália, um por zona, capacidade não divulgada. Solar: 3 usinas numa região da Austrália | Avaliação de 12 semanas (14/09 a 06/12/2014, p. 900), uma tarefa mensal por semana. Pelas datas dos arquivos: eólica jan–dez/2013 (tarefas 4 a 15); solar jul/2013–jun/2014 | **Eólica**, pinball semanal (fração da cap.): benchmark de 0,07389 a 0,11871; kPower (1º) de 0,03069 a 0,04168; dmlab (2º) de 0,03151 a 0,04181. Médias simples das semanas, calculadas aqui: benchmark 0,0867; kPower 0,0371 (11 semanas: a semana 2 está vazia em `W-score-0`, e a aba `Notes` registra um arquivo sem cabeçalho nessa semana); dmlab 0,0383; E.S. Mangalova 0,0383. Rating = % pela qual bate o benchmark: kPower 56,6 %, dmlab 55,9 % (Tab. 3). **Solar**, pinball semanal: benchmark de 0,02849 a 0,04788; Gang-gang (1º) de 0,00823 a 0,01621. Médias calculadas aqui: benchmark 0,0376; Gang-gang 0,0121; dmlab 0,0123. Rating Gang-gang 68,1 % (Tab. 3) | Não declarado | Texto/tabela (artigo e planilha) |
| R9 | NESO / National Grid ESO. *RIIO-2 Business Plan Incentives Reports*, métrica 1C ("Wind forecasting accuracy"). (a) Relatório de ago/2021, publicado em 23/09/2021: https://www.neso.energy/document/210901/download. (b) Relatório de ago/2023, publicado em 25/09/2023: https://www.neso.energy/document/288986/download. (c) Relatório de nov/2024: https://www.neso.energy/document/350301/download. (d) *February 2023-24 Incentives Report*: https://www.neso.energy/document/308851/download. (e) *End-Scheme Incentives Report, Annex A: Role 1* (BP2 2023-25, maio/2025): https://www.neso.energy/document/360386/download. O site devolve 403 (Cloudflare); lidos pelas cópias do Wayback (`web.archive.org/web/2025id_/<url>`, e `20250518202315id_` para o (c)) | (a) p. 15 do PDF, Tab. 4. (b) p. 16 do PDF, Tab. 3. (c) pp. 21–22 do PDF (definição pós-out/2024). (d) p. 17 do PDF, Tab. 5. (e) p. 65 (definição), p. 66 (tabelas pelo método novo e pelo ESORI), p. 67 (texto de mar/2025) | "average absolute percentage error (APE) between day-ahead forecast (between 09:00 and 10:00 [...]) and outturn wind generation (settlement metering [...]) for each half hour period **as a percentage of capacity for BM wind units only**". "The data will only be taken for sites that did not have a bid-offer acceptance (BOA) during the relevant settlement period" (b, p. 16). Desde out/2024 também exclui as usinas que redeclararam disponibilidade zero e usa o settlement inicial (c, p. 21). É um NMAE % cap. O documento não diz se a % é do agregado ou a média por unidade | Previsão emitida entre 09:00 e 10:00 de D−1 para as meias horas de D: prazos de ~14 a ~38 h, supondo que o alvo é o dia seguinte inteiro (o texto diz só "day-ahead"). Passo de meia hora | Unidades eólicas do Balancing Mechanism na GB (transmissão; não inclui a eólica embutida na distribuição). Capacidade não declarada nos trechos lidos | 2021-22 (abr–ago), 2023-24 (abr/2023–fev/2024), 2024-25 (abr/2024–mar/2025) | APE mensal (%): **2021-22** abr 3,5; mai 4,0; jun 4,4; jul 3,2; ago 3,2 (benchmark 2021-22 "Full Year" 5,0). **2023-24** (d), abr a fev: 4,69; 4,08; 4,50; 6,34; 5,90; 7,23; 6,48; 5,16; 5,61; 6,82; 5,08 (mar/2024 não lido). **2024-25** (e), abr a mar, método novo: 4,64; 3,60; 4,72; 4,24; 4,15; 5,04; 4,70; 3,63; 3,86; 4,40; 3,97; 5,19. Pelo método ESORI: 5,14; 3,61; 4,89; 4,30; 4,60; 4,98; 4,77; 3,51; 3,83; 4,50; 4,05; 5,28. Médias simples dos meses, calculadas aqui (o relatório não publica o valor anual): 2024-25 4,34 % (ESORI 4,46 %); 2023-24, 11 meses, 5,63 %. O nov/2024 foi revisado de 3,55 (c) para 3,63 (e). Os benchmarks são a média dos 5 anos anteriores menos 5 % (4,34 a 5,44 em 2024-25) | **Não**: as meias horas com BOA de cada usina (corte ou redespacho) saem da conta | Texto/tabela |
| R10 | ERCOT, Operations Planning Staff. *Wind Generation Operations: Challenges and Expectations* (deck de treinamento da Texas RE/ERCOT, 2016). https://www.texasre.org/Documents/Reliability%20Services/Weatherization%20Presenations/Texas%20RE%20and%20ERCOT%20Wind%20Operations%20Issues%20-%202016.pdf | Slide 11 ("Wind Forecast Errors", gráfico com eixo "Monthly Mean Absolute Percent Error of Installed Capacity") e slide 12 ("Day Ahead Wind Forecast Performance", rótulos de 2016 escritos no gráfico) | MAPE "of Installed Capacity" (slide 11), ou seja NMAE % cap. O slide 12 diz só "MAPE = MEAN ABSOLUTE %ERROR", mas os rótulos de 2016 coincidem com a curva "Day-Ahead 1430 STWPF" do slide 11 de jan a jul/2016 (6,0 / 5,7 / 6,7 / 6,0 / 6,9 / 5,2 / 5,6), por isso tomo o mesmo normalizador. O alvo (geração real ou não cortada estimada) não é declarado; o slide 11 põe a "Monthly Mean Estimated Uncurtailed Power Output" ao lado | "Day-Ahead 1430": previsão do STWPF (P50 horário) das 14:30 do dia anterior, pela leitura do nome (o horário de emissão não é definido no deck). Horária | ERCOT inteiro (system-wide). Capacidade não escrita nos slides lidos | jan–out/2016 (slide 12); jul/2015–jul/2016 (slide 11) | Slide 12, 2016, mensal (texto no gráfico): jan 6,0; fev 5,7; mar 6,7; abr 6,0; mai 6,9; jun 5,2; jul 5,6; ago 5,8; set 5,1; out 4,0 %. Slide 11, curva DA 1430 STWPF, lida no gráfico: de ≈ 4,4 % (ago/2015) a ≈ 7,2 % (dez/2015) | Não declarado | Rótulos do gráfico (slide 12); gráfico (slide 11) |
| R11 | Koivisto, M.; Kanellas, P.; Murcia, J.P. (DTU Wind, dez/2022). *MOG II System Integration – 2022 update*, relatório técnico anexado pela Elia à consulta pública de 20/11/2023 (Princess Elisabeth Zone). https://www.elia.be/-/media/project/elia/elia-site/public-consultations/2023/20231120_public-consultation-task-force-princess-elisabeth-zone/20231120_annex---elia---mog-ii-system-integration---2022-update_final.pdf (403 direto; lido pela cópia do Wayback de 2023) | §5.3, pp. 35–36; Tab. 17, p. 37 | Erro e = medido − previsão da Elia, em geração padronizada, "1 = full installed capacity" (p. 26). RMSE, MAE, média, SD e percentis | Day-ahead da ferramenta da Elia; o horário de emissão não é dado no trecho. Passo de 15 min | Frota eólica offshore belga, caso de 0,9 GW | "July 2017 to 2019" para as previsões; a validação vale para 2018–2019 (p. 36) | Medido: RMSE 0,118, **MAE 0,080**, média −0,013, SD 0,117, P5 −0,210, P95 0,177 (fração da capacidade). Intraday: MAE 0,066 (Tab. 18) | Não declarado | Texto/tabela |

### 1b. Fontes lidas mas não usadas, e fontes não verificadas (sem número)

- **Lidas, fora do critério D+1 ou sem definição:**
  - MISO, *2024 State of the Market Report* (Potomac Economics), Tab. 8, p. 46. O erro é de **2 h à frente** e o normalizador não é declarado.
  - NYISO, *Operations Performance Metrics* de mar/2024 (anexo NYSRC 7.3.2), p. 8. Erro **hour-ahead**.
  - ISO-NE, *Wind Power Forecast Error Statistics* de jul/2025, p. 1. A curva vai até 168 h, mas o **normalizador não é declarado** na página, e a janela é de 30 dias de verão.
- **Não verificadas:**
  - GEFCom2014 (Hong et al. 2016, IJF 32(3), 896–913): sem cópia aberta; ScienceDirect devolveu 403.
  - ERCOT: o site bloqueia acesso automatizado; o SOM ERCOT 2024 não traz erro day-ahead.
  - NESO (GB): os documentos não abriram.
  - AEMO, SPP, PJM, Elia, REE, Energinet: não achei relatório primário legível.
  - Gouveia et al. 2018 (Energies) e Jacondino et al. 2021 (Energy, Parazinho/RN): só trechos de busca.
  - Sweeney et al. 2020 e Hong et al. 2020: abertos, mas sem número day-ahead.
  - Fornecedores comerciais (Solcast, Vaisala, DNV, UL): nenhuma metodologia de validação lida.

### 1c. Segunda rodada (R8–R11, 2026-10-24, noite)

Lidas na fonte primária com navegador e Wayback; os números do GEFCom2014 (médias semanais do pinball: eólica benchmark 0,0867 e vencedor kPower 0,0371; solar benchmark 0,0376 e vencedor Gang-gang 0,0121) e da NESO (APE mensal 2024-25 de 3,60 a 5,19 %, média 4,34 %) foram recalculados pelo orquestrador a partir dos arquivos baixados. O normalizador do R10 (ERCOT, slide 12) é inferido pela coincidência com o slide 11: decisão em aberto, tratar como leitura de gráfico.

#### Como comparar cada uma com os nossos números (`standard_metrics.md`, H89)

- **R8, GEFCom2014.** É a mesma métrica que o nosso "pinball 99 níveis / cap", que usa a grade de quantis da GEFCom. Os valores comparáveis são os de **usina**: Cacimbas 5,68 % (5,73 % sem corte) e Malhadinha 5,82 % (6,01 % sem corte), contra 3,7 % do vencedor e 8,7 % do benchmark ingênuo na média de 10 parques. O NE eólico (1,78 %) é um agregado e não se compara em nível. Diferenças que importam: (i) o horizonte da GEFCom é de 1 a 24 h a partir da meia-noite; o nosso D+1 sai às 13:00 e vai de 11 a 34 h; (ii) a GEFCom usa um NWP do ECMWF dado pelos organizadores e não tem corte no alvo; (iii) são parques australianos de 2013, com capacidade não divulgada. Na solar, o nosso NE "todas as horas" tem 1,22 %, contra 1,21 % do vencedor, mas a comparação **não vale em nível**: o NE soma ~55 conjuntos e a GEFCom são usinas isoladas, e o normalizador da solar da GEFCom não é declarado. As médias semanais foram calculadas aqui. O placar oficial é o rating ponderado, não essas médias.
- **R9, NESO métrica 1C.** É um NMAE % cap, do D−1 de manhã, por meia hora, **sem as meias horas com BOA**. Por isso a linha comparável é a do **NE eólico sem corte**, com NMAE de 5,64 % [5,33; 5,99]; o `val_previsao` do ONS tem 4,43 %. A GB tem de 3,2 a 7,2 % por mês em 2021–2025. Em 2024-25, a faixa foi de 3,60 a 5,19 %, com média dos meses de 4,34 %; em 2023-24, de 4,08 a 7,23 %, com média de 5,63 %. O nosso recorte "sem corte" tira as horas com corte do NE (> 1 % da capacidade). O da NESO tira cada usina que teve BOA, o que é mais fino. O horizonte da NESO (~14–38 h, supondo que o alvo é o dia seguinte inteiro) é parecido com o nosso (11–34 h). A resolução é outra: meia hora lá, uma hora aqui. O nosso agregado sem corte (5,64 %, período inteiro) fica no nível de 2023-24 da GB (5,63 %) e acima de 2024-25 (4,34 %).
- **R10, ERCOT 2016.** É um NMAE % da capacidade instalada, do sistema inteiro, com emissão às 14:30 do dia anterior (pela leitura do nome da série). Comparável ao **NE eólico, todas as horas**: 5,08 % [4,85; 5,35]. A faixa mensal do NE é de 3,90 a 6,53 % (seção 3 do external_benchmark). A do ERCOT foi de 4,0 a 6,9 % em jan–out/2016. Ressalvas: não está claro se o alvo do ERCOT é a geração real ou a não cortada estimada, e a frota e o clima do ERCOT são outros.
- **R11, Elia offshore.** NMAE = 8,0 % e NRMSE = 11,8 % da capacidade, para a frota offshore belga de 0,9 GW, com passo de 15 min. O tamanho fica entre as nossas usinas (Cacimbas 15,98 %, Malhadinha 16,35 %) e o NE (5,08 %). Não há caso nosso equivalente. Serve para situar a escala: uma frota offshore de ~1 GW erra 8 %, e as nossas usinas isoladas erram o dobro.

#### Releitura de dois números por fonte (feita antes de entregar)

- **R8:** aba `W-score-0`, linha `('Benchmark - Wind', 0.07536, 0.07389, ...)` e linha `('kPower', 0.03562, None, 0.03888, ...)`. Aba `S-score-0`: `('Gang-gang', 0.01292, 0.01621, ...)`. A aba `W-score-3` dá ao kPower o rating 0,566, que bate com os 56,6 % da Tab. 3 do artigo, p. 901.
- **R9:** (b) p. 16: "APE (%) 4.69 4.08 4.50 6.34 5.90". (c) p. 21: "APE (%) 4.64 3.60 4.72 4.24 4.15 5.04 4.70 3.55". (e) p. 66: "APE (%) 4.64 3.60 4.72 4.24 4.15 5.04 4.70 3.63 3.86 4.40 3.97 5.19"; p. 67: "is currently reported as 5.20% against the corresponding monthly benchmark of 5.05%" (mar/2025; a tabela traz 5,19). (d) p. 17: "APE (%) 4.69 4.08 4.50 6.34 5.90 7.23 6.48 5.16 5.61 6.82 5.08". (a) p. 15: "APE (%) 3.5 4.0 4.4 3.2 3.2".
- **R10:** o texto extraído do slide 12 traz "6.0% 5.7% 6.7% 6.0% 6.9% 5.2% 5.6% 5.8% 5.1% 4.0%"; o eixo do slide 11 traz "Monthly Mean Absolute Percent Error of Installed Capacity".
- **R11:** p. 37: "Measured 0.118 0.080 -0.013 0.117 ..."; p. 26: "All generation data are in standardised generation (1 = full installed capacity)".

### 1b. Lidas, mas fora do critério (sem número na tabela)

- **ERCOT, *Monthly Operational Overview* de mar/2022** (`https://www.ercot.com/files/docs/2022/04/25/ERCOT_Monthly_Operational_Overview_202203.pdf`, cópia do Wayback de 14/05/2022), pp. 9–10. Traz as curvas "Day-Ahead 1430 Mean STWPF (%)" (eólica) e "STPPF (%)" (solar) de mar/2020 a mar/2022. O eixo diz só "Mean Absolute Percent Error", **sem o normalizador**. A capacidade aparece na p. 12 (35 644 MW eólica, 10 178 MW solar, em 31/03/2022), mas sem ligação explícita com a métrica. O nome da série é o mesmo do R10, o que sugere % da capacidade, mas o documento não declara. A edição de jan/2020 tem o mesmo problema.
- **ERCOT, Pengwei Du, *Solar Forecast at ERCOT: Overview and Challenges*, DOE Solar Forecasting Workshop, 05/05/2021** (https://www.energy.gov/sites/default/files/2021-06/DOE%20Solar%20Forecasting%20Workshop%20-%20Day%201%20-%20ISO%20Panel%20-%20ERCOT.pdf), slide 6. Traz o MAPE mensal do PVGR, DA e 1 h à frente, de 2018 a 2020, com a legenda "MAPE = MEAN ABSOLUTE %ERROR" e **sem normalizador**. Os slides 7–8 são dispersões em MW, sem métrica.
- **AEMO, *Intermittent Generator Forum*, sessão 1, 30/11/2020** (https://www.aemo.com.au/-/media/files/stakeholder_consultation/working_groups/other_meetings/awefs-asefs/2020/intermittent-generator-forum---session-1---aemo-presentation-slides---30-november-2020.pdf), p. 19. Só traz a melhora **relativa** dos modelos de pre-dispatch/ST PASA do AWEFS com o vento a 100 m: N-RMSE de 1,7 a 3,0 % e N-MAE de 1,5 a 2,4 %, em média entre os parques. Não há erro absoluto.
- **AEMO, *Semi-Scheduled Generation Dispatch Self-Forecast – Assessment Procedure* (SO_FD_04, 07/08/2023)**, p. 10. Define MAE e RMSE só para o horizonte de **5 min**, sem números.

### Continuam não verificadas, e por quê

- **AEMO (AWEFS/ASEFS) no day-ahead:** nenhum número absoluto público achado.
  - A página do AEMO devolve 403 ao WebFetch.
  - O *Forecast Accuracy Report* anual (lista de PDFs de 2015–2024 no Wayback, snapshot 20251124164505) trata de demanda e do ESOO. O PDF de 2024 voltou como HTML pelo Wayback. O de 2021, direto, também voltou como HTML.
  - Os relatórios finais do ARENA *Short-Term Forecasting* não foram abertos: só apareceram em busca.
- **REE (Espanha):** nenhum documento da REE com erro da previsão eólica D+1.
  - `https://www.ree.es/es/datos/publicaciones` (200) não lista nada sobre previsão.
  - `.../informe-anual-del-sistema-electrico` devolveu 404.
  - As buscas por SIPREOLICO, "error de previsión eólica", P.O. 3.7 e IEA Wind Task 36 só trouxeram artigos que não são da REE.
  - O ESIOS (esios.ree.es) tem as séries de previsão e de medido, mas não publica um erro já calculado, e não foi tentado.
- **Energinet (Dinamarca):** nenhum documento próprio.
  - `https://www.energinet.dk/el/elmarkedet/` (200) não tem links de prognose.
  - Cinco buscas, em inglês e dinamarquês (prognosefejl, prognosekvalitet), só trouxeram artigos de terceiros que usam a previsão da Energinet, por exemplo arXiv 1907.07580.
  - Calcular o erro pelos dados day-ahead da ENTSO-E já está coberto pela R1 (DK, WAPE 12,2 %).
- **Elia, eólica total (onshore + offshore):** não achei relatório. A R11 cobre só a offshore. O Open Data (opendata.elia.be) tem as séries, mas não publica um erro calculado, e não foi baixado.
- **ERCOT, IMM (Potomac Economics):** a busca não achou um SOM com erro day-ahead de eólica ou solar normalizado.
  - `https://www.potomaceconomics.com/document/2020-state-of-the-market-report-for-the-ercot-electricity-markets/` devolveu 404 nesse caminho.
  - O SOM de 2024, segundo a rodada anterior, não traz o erro day-ahead.
  - O ercot.com devolve 403 (Incapsula) ao curl e ao navegador headless do gstack. As edições do *Monthly Operational Overview* de ago/2022 e de jan/2018 não vieram pelo Wayback: a primeira deu 404 e a segunda veio truncada.
- **GEFCom2014, artigos dos vencedores** (Landry et al. 2016; Nagy et al. 2016): sem cópia aberta. Não foram necessários, porque o placar do suplemento traz os scores.
- **NESO, lacunas:**
  - mar/2024 não foi lido.
  - 2021-22 só foi lido de abr a ago.
  - 2025-26 está no esquema novo ("Reported Metric 3", BP3). Os números de abr/2025 em diante só apareceram em busca (por exemplo, abr/2025 3,81 %; mar/2026 4,20 %); os PDFs não foram abertos e a definição não foi conferida.
  - A capacidade eólica BM coberta não aparece nos relatórios.


## 2. Nossos números nas mesmas definições

Período de desenvolvimento: emissões de 2025-01-01 a 2026-10-12, já visto. O alvo é o realizado do ONS, **com corte**. A capacidade é a do momento (ANEEL SIGA; para as usinas, `config/plants.toml`). Os intervalos são IC 95 % por blocos de 7 dias.

| Série | Definição | Nossa | ONS `prev` | ONS `prog` | Origem |
|---|---|---|---|---|---|
| NE eólica | NMAE % cap, todas as horas | **5,08 [4,85; 5,35]** | 5,71 | 3,61 | standard_metrics.md, resumo |
| NE eólica | NMAE % cap, horas sem corte | 5,64 [5,33; 5,99] | 4,43 | 4,40 | idem |
| NE eólica | NRMSE % cap, todas as horas | 6,61 [6,30; 6,96] | 8,12 | 4,75 | idem |
| NE eólica | σ/cap = √(NRMSE² − (viés/cap)²) | ≈ 6,36 (viés +578 MW = +1,81 % cap) | — | — | calculado aqui a partir de standard_metrics.md (NE eólica, todas as horas) |
| NE eólica | WAPE = "NMAE % média" | 13,57 | 15,26 | 9,65 | standard_metrics.md |
| NE eólica | rMAE contra persistência de 48 h | 5,08 / 7,88 = **0,645** | — | — | razão calculada aqui com os NMAE de standard_metrics.md |
| NE eólica | rMAE contra persistência de 24 h, y(t − 24 h)* | **0,83** | — | — | **fora de standard_metrics.md**: script fora do repositório, mesmas fontes (`operational_d1_preds_eol_b_mnwp`, `ons_hourly`), 15 438 h; não é reproduzível só com o repo |
| NE eólica | pinball de 9 níveis / cap | 1,917 % | — | — | standard_metrics.md |
| NE solar | NMAE % cap, horas de sol | **6,71 [6,41; 7,05]** | 12,67 | 5,96 | standard_metrics.md |
| NE solar | NMAE % cap, horas de sol sem corte | 4,45 [3,99; 4,83] | 3,95 | 4,02 | idem |
| NE solar | NMAE % cap, todas as horas (inclui a noite) | 3,40 [3,23; 3,56] | 6,39 | 3,02 | idem |
| NE solar | WAPE, todas as horas | 16,65 | — | — | idem ("% média") |
| NE solar | rMAE contra persistência de 48 h, todas as horas | 3,40 / 5,71 = **0,595** | — | — | razão calculada aqui |
| NE solar | rMAE contra persistência de 24 h, todas as horas* | **0,72** | — | — | fora de standard_metrics.md, como acima |
| Cacimbas | NMAE % cap, todas as horas | **15,98 [15,45; 16,56]** | 17,33 | 16,44 | standard_metrics.md |
| Cacimbas | NMAE % cap, sem corte | 16,01 [15,54; 16,58] | 16,22 | 16,41 | idem |
| Cacimbas | NRMSE % cap (≈ σ, viés ≈ 0) | 20,44 | 22,88 | 21,76 | idem |
| Malhadinha | NMAE % cap, todas as horas | **16,35 [15,65; 17,24]** | 19,48 | 18,61 | idem |
| Malhadinha | NRMSE % cap | 21,02 | 24,98 | 24,21 | idem |

\* A persistência de 24 h é a "daily persistence" de R1. **Ela não existe na hora da nossa emissão**: às 13:00 de D ainda faltam as horas de D depois das 13:00. Entra aqui só para comparar com R1. A referência honesta para nós é a de 48 h. Vale registrar que a R1 diz que, em R1, essa mesma referência é otimista (§2.3.2).

Recomendação: somar a persistência de 24 h e o σ/cap ao `scripts/experiments/standard_metrics.py`. Assim as duas linhas marcadas "fora de standard_metrics.md" passam a sair do código versionado.

## 3. NMAE % cap mensal do ONS hoje, ao lado da NT 151/2018 (NE eólica)

Fonte: `data/processed/standard_metrics/results.json`, chave `ne_eol.phases.dev.todas.por_month`. O arquivo foi gerado na execução que produziu `standard_metrics.md` (sha256 `c4f663570d584a0c679b30aea80fe725d7ed5d3b56de1812001af67d9acf5f79`, cópia no worktree `agent-a35205916a62cb96b`; `scripts/experiments/standard_metrics.py` é idêntico ao do main). São todas as horas, com corte, passo horário. A capacidade é a ANEEL SIGA do momento.

| mês | horas | nossa | ONS `prev` | ONS `prog` |
|---|---|---|---|---|
| 2025-01 | 720 | 6,49 | 4,35 | 4,10 |
| 2025-02 | 648 | 6,53 | 8,19 | 3,34 |
| 2025-03 | 720 | 5,20 | 4,70 | 3,73 |
| 2025-04 | 720 | 6,28 | 4,04 | 4,05 |
| 2025-05 | 744 | 4,88 | 5,79 | 3,20 |
| 2025-06 | 720 | 4,56 | 4,81 | 2,99 |
| 2025-07 | 744 | 4,83 | 5,17 | 2,81 |
| 2025-08 | 744 | 4,94 | 6,10 | 2,79 |
| 2025-09 | 720 | 3,90 | 5,82 | 2,85 |
| 2025-10 | 744 | 4,60 | 7,61 | 3,20 |
| 2025-11 | 720 | 6,22 | 5,54 | 4,28 |
| 2025-12 | 744 | 4,89 | 4,83 | 4,63 |
| 2026-01 | 744 | 4,54 | 4,60 | 3,89 |
| 2026-02 | 672 | 5,84 | 4,30 | 4,20 |
| 2026-03 | 744 | 5,00 | 4,21 | 4,03 |
| 2026-04 | 558 | 4,67 | 4,45 | 3,70 |
| 2026-05 | 744 | 4,89 | 6,34 | 4,42 |
| 2026-06 | 720 | 4,41 | 6,28 | 4,25 |
| 2026-07 | 744 | 5,51 | 6,22 | 3,31 |
| 2026-08 | 744 | 4,49 | 7,92 | 3,20 |
| 2026-09 | 720 | 4,40 | 7,69 | 3,09 |
| 2026-10 (até dia 12) | 288 | 4,77 | 7,31 | 3,05 |
| **faixa (mediana) dos 22 meses** | | **3,90–6,53 (4,88)** | **4,04–8,19 (5,67)** | **2,79–4,63 (3,52)** |
| **NT 151/2018, Fig. 129, "Combinado", jan/2017–nov/2018** | | | **≈ 3,9–6,5** (a maioria entre 4,5 e 5,5) | |

**O que se pode ler daqui:**

- Mês a mês, a nossa faixa de 2025–26 (3,9 a 6,5 %, mediana 4,9 %) é praticamente a mesma do ONS em 2017–18.
- Hoje o `val_programado` do ONS é melhor que nós em **todos os 22 meses**. A menor diferença foi de 0,15 p.p., em 2026-06 (antes do arredondamento).
- O `val_previsao` de hoje (mediana 5,7 %) erra mais que a NT 151 de 2017–18. Mas ele parece prever a geração **potencial** (`ons_compare.md`), e o alvo atual tem corte em ~70 % das horas. Por isso, a comparação mais justa com a NT 151 é a das **horas sem corte**: `prev` 4,43 %, `prog` 4,40 % e nós 5,64 % (seção 2). Ali o ONS de hoje fica no meio da faixa da NT 151 e nós ficamos acima dela.

**Por que a comparação com a NT 151 não é exata:**

- A NT 151 usa passo de meia hora; a média horária tende a reduzir um pouco o erro.
- A capacidade do NE era cerca de 2,5 vezes menor naquela época. A NT não informa a capacidade no trecho lido.
- Na NT 151 o realizado praticamente não tinha corte.
- Os números da NT 151 foram lidos do gráfico.

## 3b. Mesmo horário de informação: a atualização da noite contra o `val_programado` do ONS

A emissão das 13:00 sai de 3 a 7 h antes do `val_programado` do ONS (~19:47 de D); a comparação justa de horário é a atualização da noite (H68, `night_blend`, 20:30 de D, emitida todo dia desde 2026-10-20, fora do site e do digest), que combina a D+1 das 13:00 com o `val_previsao` e o `val_programado` por pesos convexos fixados com 2025. Abaixo, só os dias de emissão de **2026** (fora da escolha dos pesos), NMAE em % da capacidade no momento, na solar só as horas de sol, IC 95 % por bootstrap de blocos de 7 dias de emissão. Gerado por `scripts/experiments/night_vs_ons.py` (q0.5 da semente `data/operational/night/seed_ne_<tech>.parquet`, ONS e corte de `standard_metrics.ne_ons`). Descritivo, sem veredito; o veredito da noite continua o prospectivo (n ≥ 90).

| série | horas | n | 13:00 (P) | noite (C) | ONS prog | noite − prog (pp) [IC 95 %] |
|---|---|---|---|---|---|---|
| eol | todas | 6654 | 4.86 | 3.63 | 3.76 | -0.13 [-0.21; -0.05] |
| eol | sem corte | 2177 | 5.78 | 4.53 | 4.61 | -0.08 [-0.28; +0.11] |
| eol | com corte | 4477 | 4.41 | 3.20 | 3.35 | -0.15 [-0.23; -0.08] |
| sol | todas | 3321 | 6.30 | 5.18 | 5.54 | -0.36 [-0.60; -0.14] |
| sol | sem corte | 953 | 4.24 | 3.86 | 3.79 | +0.07 [-0.07; +0.22] |
| sol | com corte | 2368 | 7.13 | 5.71 | 6.25 | -0.54 [-0.87; -0.23] |

Leitura: no mesmo horário, a nossa atualização da noite erra menos que o `val_programado` do ONS no total das horas das duas séries (eólica −0,13 pp, solar −0,36 pp, IC abaixo de 0), e o ganho vem das horas com corte; nas horas sem corte fica empatada (IC com 0). Ela é uma combinação que inclui o próprio ONS, então isto mede o produto combinado, não um modelo meteorológico melhor que o do ONS.

## 4. Leitura honesta, série por série

### NE eólica (≈ 32 GW)

**No nível das referências:**
- ONS 2017–18 (R3).
- CAISO 2018–19, ≈ 5,0 % (R4).
- Uma região nórdica média, 5,7 % (R5). Nós: 5,08 %.

**Atrás, e por quanto:**
- **ONS `val_programado` de hoje:** +1,47 p.p. de NMAE [+1,22; +1,75] e +1,86 p.p. de NRMSE (standard_metrics.md). Nas horas sem corte, também ficamos atrás do `val_previsao`: +1,21 p.p. [+0,86; +1,61].
- **Grandes sistemas europeus de 2010, pelo σ/cap (R2):** ≈ 6,4 % contra DE 4,5 % (≈ +1,9 p.p.), ES 5,1 % e DK 5,3 %.
- **Agregado nórdico (R5):** 2,5 %, cerca de metade do nosso.
- **WAPE (R1):** 13,6 % contra DE 10,1 %, ES 7,3 %, FR 11,5 %. Ficamos no nível de DK, PL e PT (12–14 %).
- **rMAE contra a persistência de 24 h (R1):** 0,83 contra 0,14–0,36. É a maior distância.

**Ressalvas que mudam a leitura:**
- **Corte.** O alvo tem corte em ~70 % das horas, e o corte não é previsto pelo tempo (H61, H65).
- **Persistência forte.** A persistência no NE é muito boa: NMAE de 7,88 % já com 48 h, por causa do ciclo diário regular e do corte que se repete. Isso derruba qualquer rMAE. **O rMAE não se transfere entre climas.**
- **Fator de capacidade.** O FC de 37 % deixa o WAPE do NE menor do que seria com o mesmo NMAE num FC europeu (~20 %). Pelo WAPE, portanto, a distância para DE é maior do que parece.
- **Dados antigos.** As referências europeias são de 2010 e de 2017–21.
- **Viés.** O nosso viés é de +1,8 % cap, contra +0,9 % em DE.

### NE solar (≈ 11,6 GW centralizada, sem MMGD)

**Sem conclusão contra o CAISO (R4).** O CAISO tem ≈ 4,2 % e nós 3,40 % (todas as horas) ou 6,71 % (horas de sol). O slide não diz se a noite entra.

**Atrás, com clareza:**
- **WAPE (R1):** 16,7 % contra DE 7,0 %, ES 8,4 %, IT 9,6 %, GR 9,3 %. É cerca do dobro.
- **rMAE contra 24 h (R1):** 0,72 contra ES 0,45 e DE 0,31.
- **ONS `val_programado`:** 5,96 % contra 6,71 % nas horas de sol.
- **Horas de sol sem corte:** ficamos atrás do `prev` (3,95 %) e do `prog` (4,02 %), com 4,45 %.

A Espanha é o melhor análogo, porque também tem solar centralizada.

**Ressalvas:**
- Há corte em ~38 % das horas.
- São só ~55 conjuntos, com pouca suavização espacial. A solar de DE é distribuída e muito suavizada.
- O normalizador do WAPE inclui a noite nos dois lados.

### Cacimbas (86,1 MW) e Malhadinha (23,1 MW)

**Contra o ONS nas mesmas usinas:**
- Ganhamos do ONS: Cacimbas 15,98 % contra `prev` 17,33 % e `prog` 16,44 %; Malhadinha 16,35 % contra 19,48 % e 18,61 %.
- Sem corte, a vantagem em Cacimbas fica pequena: NRMSE −0,59 p.p. [−1,08; −0,12] contra o `prev`.

**Contra referências externas:**
- Este documento **não tem nenhuma referência externa verificada de parque individual no D+1.** As mais próximas são sistemas pequenos com vários sítios: FI, 102 MW, σ 7,5 % (R2), e as "áreas pequenas acima de 8 %" de R5.
- O nosso σ/cap de ≈ 20 % fica 2 a 3 vezes acima delas.
- Como o ONS erra 16 a 19 % nas mesmas usinas, a dificuldade é em boa parte do local, não só do modelo: terreno complexo da Ibiapaba, corte em ~33 % das horas e um agregado mínimo, sem nenhuma suavização.
- Ainda assim, **não dá para afirmar que um parque de 86 MW em outro lugar teria 16 %**.

### Probabilístico

O único número verificado na mesma métrica é o do HEFTcom24 (R6). O vencedor tem 22,18 / (3600 MW × 0,5 h) ≈ 1,23 % da capacidade por meia hora. O nosso pinball de 9 níveis / cap é de 1,92 % (NE eólica) por hora. **A comparação não é válida em nível**: é outra carteira, com a exportação limitada pelo cabo, e o denominador efetivo é menor que 3,6 GW. Vale só a relação dentro da competição: SVK fica 12,6 % abaixo da referência forte quantopia, e a mistura de modelos vence.

## 5. Métodos das referências de topo e o ledger

Ledger: `docs/results/hypothesis_ledger.md`. A coluna "Onde aparece" diz onde está escrito que a referência usa o método.

| Método | Onde aparece | No ledger | O que seria diferente |
|---|---|---|---|
| Combinar vários NWP e vários fornecedores | TSOs alemães: "based on combinations of power forecasts from different providers and on different NWP models" (R2, p. 6). ONS: "Combinado" de CPTEC, GFS, ECMWF1/2 e BAM (R3, Tab. 1 e Fig. 129). SVK: um CatBoost por NWP (R6, p. 12) | H11 e H15 passaram e estão em produção (colunas de três NWP num modelo só) | **Um modelo por NWP, com as saídas combinadas** (como o SVK e o ONS), contra as colunas empilhadas. Não foi testado |
| NWP por conjunto (EPS) | SVK: +8 % de pinball ao somar o MEPS (R6, p. 13) | H76: IFS ENS no vento, passou por pouco, candidata à sombra `ne_ens`. H87: IFS ENS na solar, não vale. H82: IFS ENS + plano do ONS, sombra pendente | Não repetir o IFS ENS na solar. Só teria outro resultado com um EPS regional ou de IA (por exemplo, AIFS ENS), se houver histórico gratuito, o que não foi checado |
| Gradient boosting quantílico com seleção de features | Top 10 do HEFTcom (R6, p. 13) | É a produção (LightGBM; H33, H34, H37) | Nada |
| Combinar vários modelos | HEFTcom (R6, p. 13) | H25 (usinas, produção) e H56 (NE) passaram. H77 (BOA online) não vale. **H29 (50/50 LightGBM + EMOS) venceu na validação e no teste e nunca foi implementada**. Adendo de 2026-11-03: o comparador da H29 era o LightGBM sozinho, substituído pela H25; contra a produção atual o EMOS perde (H77). Motivo completo em `sota_tournament_b.md`, seção 8 | ~~Pré-registrar a sombra da H29~~ Não declarar a sombra. Reabrir só com uma hipótese nova pré-registrada contra a produção atual |
| Modelar cada fonte à parte e depois agregar | 75 % das equipes do HEFTcom (R6, p. 13) | Já é o desenho do serviço | — |
| NWP local de alta resolução | ONS: Eta 5 km e quadrículas por estado (R3, Figs. 26–29) | H58: IFS 9 km em Cacimbas, inconclusiva por buracos nos dados. H50: pontos regionais, sombra `ne_points`. H53 e H55: pontos solares, sombra `sol_points` | **Eta/BRAMS do CPTEC/INPE**, usados pelo ONS, se houver histórico público e gratuito de 1 a 2 anos. Não foi testado |
| Modelos de tempo de IA | Rnt: embeddings de modelos de IA (R6, p. 13) | H12: AIFS não elegível. H38: AIFS como 4º NWP, sombra `ne_aifs` | Usar campos ou embeddings da IA como features, e não só o vento no ponto. Não foi avaliado |
| SCADA ou medição recente | No tempo real da MISO, por persistência (MISO SOM, p. 47) | H75: vento medido do ONS, não vale. H04: manhã | No D+1 das 13:00 o valor da medição se perde. Não repetir |
| Previsão do corte separada do potencial | No HEFTcom, o cabo e o preço negativo dominaram o erro (R6, pp. 10–13). CAISO: "economically dispatched MW" (R4) | H16 e H17 (alvo potencial). H18 (risco de corte, produção). H65. **H78 (solar em duas etapas), não vale: o gargalo é prever a retenção.** H81 (plano de corte do ONS) passou na NE eólica, sombra a partir de ~11-17 | Não repetir a H78. Aplicar o plano do ONS (H81) à NE solar como hipótese própria |
| Pós-processamento estatístico (EMOS, AnEn, conformal) | Prática padrão | H21, H27 e H28 perdem sozinhos. H02, H39, H48, H59 e H83 (calibração). H88 não vale | Nada, sem motivo novo |
| Usar a previsão do operador | ONS `prog` (R7) | H68: `night_blend` das 20:30, já emitido | O D+1 das 13:00 não pode usar a `prog`, que sai ~19:47. A H81 cobre o plano anterior |
| Agregação de baixo para cima | Ganho da agregação, de 5,7 % a 2,5 % (R5). ONS por estado (R3, Figs. 106–110) | **H93 (2026-10-24, depois da 1ª versão desta tabela): testado por estado.** O portão G93 vale (U contra P, CRPS completo +13,93 % [+9,50; +18,11]), mas o ganho é dos pontos e não da soma: U contra A (o modelo direto com os mesmos pontos) +1,70 % [−0,14; +3,51], IC inclui 0 (`ne_bottom_up.md`). O H50 soma pontos como features, mas não soma previsões | A soma **por conjunto** (`fator-capacidade-2` como alvo) segue sem teste. Por estado, não repetir sem motivo novo |

## Proveniência

- **Fontes externas:** acessadas em 2026-10-24. Os PDFs foram baixados e o texto extraído com pypdf. As páginas que só têm gráfico (NT 151 p. 113, CAISO slides 40–41) foram renderizadas e lidas na imagem.
- **Três números relidos na fonte antes de fechar:**
  - Kazmi e Tao, Tab. 2: "Germany DE .88 -77 1343 10.1 .2".
  - Hodge 2012: "German system. μ = 0.0092; σ = 0.0450".
  - HEFTcom, Tab. 2: "SVK 22.18 30.88 13.48"; Tab. 4: "Benchmark 53.58 82.23".
- **Nossos números:** `docs/results/standard_metrics.md`, com HEAD de execução `912db1f` e protocolo sha256 `9431a542…`, e o `results.json` da mesma execução (sha256 acima).
- **Fora do código versionado:** só a rMAE contra a persistência de 24 h.
- **Rede:** nenhuma chamada ao Open-Meteo.
