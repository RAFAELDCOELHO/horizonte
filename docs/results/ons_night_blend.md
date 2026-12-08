# Atualização da noite: a nossa D+1 combinada com a previsão do ONS publicada às 19h (H68, produto `night_blend`)

## Pré-registro

Escrito em 2026-10-19 **antes** de qualquer código desta hipótese: nenhuma previsão, erro, RMSE, CRPS, viés ou cobertura da combinação C (definida abaixo), nem de qualquer outra combinação da nossa D+1 com `val_previsao` ou `val_programado`, foi calculada antes do congelamento deste texto, e os parâmetros livres (os pesos, abaixo) **não** foram escolhidos. Tudo o que for medido no período 2025-01-01..2026-10-12 vale como evidência de **desenvolvimento** e **não tem poder de veredito** (`config/eval_protocol.toml` v3, `holdout.development`, `usable_for_promotion = false`; política do ledger de 2026-10-18, itens 1, 2, 6 e 7). O veredito só pode vir do arquivo **prospectivo** do ONS (`data/ons_forecast/`, cópia ao vivo com `Last-Modified` e sha256), com dias de emissão a partir de 2026-10-20 e n ≥ 90 dias. Este documento entra num commit **sozinho** (item 7 da política), antes do código.

### Origem da hipótese, e o que ela já viu

O ONS publica a previsão de D+1 (`val_previsao`, que chamamos **O**, e `val_programado`, **G**, por usina, `cod_usinapdp`, em meias horas) por volta das 19h BRT de D (`Last-Modified` medido: 19:01 a 19:47 BRT). A nossa emissão sai às 13h BRT de D, de 3 a 7 horas **antes**. Os estudos de desenvolvimento já olhados, todos sobre as mesmas datas, mostram um quadro misto:

- **H61** (`ons_compare_ne.md`): no NE, ganhamos de O (eólica +0,191, solar +0,511 de skill de RMSE) e perdemos de G (eólica −0,388, solar −0,132). O ganho sobre O vem do corte (O é geração potencial, o realizado tem corte); sem corte o ONS erra menos que nós nas duas.
- **H65** (`ons_potential_ne.md`): somar o corte à nossa q50 não reverte o quadro; a versão implantável (corte de D-1) empata na eólica e perde na solar.
- `ons_compare.md` e `cacimbas_vs_ons.md`: nas usinas, a produção ganha de O em todas as horas (Cacimbas +10,7 %, Malhadinha +15,9 %) e de G (Cacimbas +6,1 %, Malhadinha +13,1 %); sem corte, Cacimbas +2,9 % sobre O (IC 95 % de +0,4 a +5,2 %) e o déficit que sobra está nas horas 06 a 11. `cacimbas_ramps.md` (parte 2) mostra que o corte se concentra nessas horas (65 % delas têm corte).

Portanto o ONS publica, 3 a 7 h depois de nós, duas coisas que a nossa D+1 não tem às 13h: uma previsão do tempo mais recente e o **corte esperado** (G). A hipótese é que a nossa previsão e a do ONS têm erros só parcialmente correlacionados, e que uma combinação convexa simples, com pesos escolhidos no treino, aproveita os dois. A ideia nasceu de ver P, O e G lado a lado em 2025-01-01..2026-10-12, exatamente o recorte em que o portão abaixo será lido. Portanto: (i) o portão, medido nesse recorte já visto, é **necessário mas não suficiente**; ele só decide a entrada de cada série na família de Holm, nunca o veredito; (ii) a ideia nasceu de dados de desenvolvimento e **não é evidência confirmatória**; (iii) o veredito vem **somente** do prospectivo de 90 dias. Nenhuma combinação foi calculada antes deste registro; o que já se sabe de P contra O e G são os números acima, por série e por recorte, nunca uma combinação.

### Hipótese

Uma reemissão da noite, **C**, que combina a nossa D+1 das 13h (**P**) com O e G do dia seguinte, com pesos por série e por bloco de 6 horas-alvo escolhidos só no treino de 2025, tem **menor RMSE do q50** e **menor CRPS completo** que P, e menor RMSE do q50 que O e que G, com a cobertura do intervalo de 80 % mantida em 0,80 ± 0,03. A leitura é de **valor de produto** (uma atualização da noite com mais informação do que a das 13h), não de disputa de modelos em igualdade de informação: contra P, C tem a vantagem de informação do ONS; contra O e G, C tem informação que **contém** a deles (nossa previsão das 13h mais a deles), de modo que a comparação com O e G é a que mede se acrescentamos algo.

### Séries e prioridade

Quatro séries, nesta **ordem de prioridade** (fixa, não muda com o resultado):

1. **Cacimbas** (`cacimbas`, `ons_pdp_code` IYCBS): a série prioritária; o rótulo do estudo é o dela.
2. **Malhadinha** (`malhadinha`, MLEMAU): **nunca pode piorar**. A grade inclui o ponto "só P" (C = P) e esse é o padrão (item 4 da "Escolha dos pesos"); a reemissão **não aparece no site, no digest nem em nenhum produto** antes da leitura final e de decisão do Tier 1, e tem regra de parada própria (abandono, item 4).
3. **NE eólica** (`ne_eol`).
4. **NE solar** (`ne_sol`).

A ordem fixa (i) a ordem de leitura e de relato de todas as tabelas, (ii) a série cujo resultado dá o rótulo do estudo ("candidata a produto" é, primeiro, uma afirmação sobre a Cacimbas), (iii) a ordem de atenção da fase de código. **Não** é um procedimento sequencial de teste: a correção de multiplicidade é o Holm da família abaixo, sobre o conjunto.

### O produto (a reemissão da noite)

- **Quando.** Às 20:30 BRT de D (23:30 UTC), depois da cópia ao vivo do ONS (`scripts/archive_ons_forecast.py`, que roda às 20:30 e às 21:30 BRT). Tentativas até 23:00 BRT de D; passado o prazo, o dia **não tem** reemissão (nada é gravado, nunca se preenche com P).
- **O que usa, e só isto.** (a) O log **travado das 13h** de D (`data/forecasts/D+1_<D>.parquet` para o NE e `data/forecasts/plants/D+1_<D>.parquet` para as usinas), lido sem alterá-lo; (b) a cópia ao vivo do ONS do dia de programação D+1 (`data/ons_forecast/<D+1>.csv.xz`) com `Last-Modified` anterior ao `issued_at` da reemissão e anterior ao início de D+1 em BRT (arquivo reescrito depois da publicação não vale); (c) os pesos congelados. **Nenhum NWP novo, nenhuma observação nova**: o corte de observações do conformal é o das 13h (`obs_cutoff(D)`, D-1 23:00), de modo que toda a diferença entre C e P vem de O e G.
- **O que grava.** Um log **novo e write-once**, `data/forecasts/night/D+1_<D>.parquet`, uma linha por (série, hora-alvo), com `issued_at`, os pesos usados, `o_mw` e `g_mw`, a q10/q50/q90 de P copiada do log das 13h, a q10/q50/q90 de C, `raw_q10`/`raw_q90` de C, o sha256 do arquivo do log das 13h lido, o sha256 e o `Last-Modified` do arquivo do ONS e o sha do código. O `issued_at` tem de ser anterior à primeira hora-alvo (00:00 BRT de D+1).
- **O que nunca faz.** **Nunca** abre, reescreve, sobrescreve ou apaga o log travado das 13h nem o `MANIFEST.sha256`; a emissão das 13h, o site, o digest e o placar de produção não leem o log da noite. O dia em que o arquivo do ONS, o log das 13h ou o mapeamento faltar simplesmente não tem linha da noite.

### Braços e a combinação

Por série `s`, dia de emissão `D` e hora-alvo `h` (D+1, 00 a 23 h BRT):

- **P** = a nossa D+1 das 13h: no log, `q50`, `raw_q10`, `raw_q90` e as entregues `q10`/`q90`; no retrospectivo, o q0.5 da semente de produção (`data/operational/calib_seed_{eol,sol}.parquet`, `data/operational/plants/calib_seed_<id>.parquet`) e a distribuição que a maquinaria de produção entrega ao reproduzi-la (`dense_walk_forward`, como o placar e a H67).
- **O** = `val_previsao` e **G** = `val_programado` do ONS, em MW, da hora BRT = média dos dois patamares de meia hora da hora (patamar 1 = 00:00 a 00:30, o alinhamento de `ons_compare.md`). Usinas: o `cod_usinapdp` de `config/plants.toml`. NE: a soma dos pontos mapeados para a tecnologia, com o **mapeamento da H61** (`data/processed/ons_compare_ne/mapping.csv`) **congelado** como está, copiado para o git (`config/ons_ne_mapping.csv`) com o sha256 gravado em "Resultado" antes do primeiro dia prospectivo: pontos que apareçam depois não entram. Hora com um dos patamares ausente sai.
- **C** = `w_P · P + w_O · O + w_G · G`, com `w_P + w_O + w_G = 1`, pesos ≥ 0 (combinação **convexa**, sem extrapolar), aplicada ao q0.5 de P, recortada em [0, capacidade] (a combinação convexa já fica no intervalo; o recorte só protege contra dado ruim). Os pesos dependem da **série** e do **bloco** de 6 horas-alvo (`bloco = h // 6`, 4 blocos; o mesmo bloco da H60 e da H67).

**Escolha dos pesos (único ajuste desta hipótese; grade pequena declarada).**

1. **Grade:** `(w_P, w_O, w_G)` com cada peso em {0; 0,25; 0,5; 0,75; 1} e soma 1: **15 pontos** por bloco. Isso dá 15 × 4 blocos × 4 séries = **240 pontuações de seleção** para o ledger (menos nos blocos da solar sem hora de sol), sem teste.
2. **Treino:** as linhas (série, hora-alvo) dos dias de emissão **2025-01-01 a 2025-12-31** com realizado, P, O e G todos finitos (buraco nunca preenchido); na solar, só as horas com `clearsky_ghi > 0` (a máscara do protocolo). 2025 antecede o recorte fora da seleção (2026-01-01..2026-10-12) e o prospectivo.
3. **Critério:** menor **RMSE do q50 (MW)** da combinação nas linhas de treino do bloco.
4. **Padrão "só P" e desempate:** o ponto `(1, 0, 0)` (C = P) vence a menos que outro ponto tenha RMSE de treino **pelo menos 1,0 % menor** que o dele no mesmo bloco; entre pontos que cumprem isso, vale o de menor RMSE; empate, o de maior `w_P`, depois o de maior `w_G`. Bloco sem linha de treino (noite da solar): `(1, 0, 0)`. Os 1,0 % **não** são ajustados.
5. **Por que esta forma.** A combinação convexa em grade grossa tem poucos graus de liberdade (até 2 por bloco e série), tem pesos legíveis (um peso de 0,5 em G na Cacimbas das 06 às 11 h diz exatamente o que o ONS acrescenta) e não extrapola, o que protege a Malhadinha. Os blocos de 6 h existem porque o que o ONS sabe a mais, o corte esperado, se concentra em horas específicas (06 a 11 h na Cacimbas). Uma regressão livre, pesos por hora ou por nível de corte, ou combinação em quantis, seriam parâmetros demais para 365 dias de treino e outra hipótese.
6. Os pesos escolhidos são gravados na seção "Resultado" **antes** de qualquer avaliação fora do treino e copiados para `config/night_blend.toml`; a partir daí não mudam. Dia sem O ou G válido: sem reemissão (não há peso de reserva).

### Calibração da faixa de 80 % da combinação

O intervalo de C **não** é o de P deslocado: passa pelo **calibrador de produção da própria série** (o mesmo `calibrator` do log das 13h: `MondrianMedian` com a janela, o α e o ACI de produção; NE e usinas cada um com o seu), sobre os **resíduos de C**.

1. **Entrada crua de C.** O deslocamento `d = q0.5(C) − q0.5(P)` é somado ao `q0.1`, ao `q0.5` e ao `q0.9` **crus** de P (a entrada do calibrador de produção; no log das 13h, `q50`, `raw_q10`, `raw_q90`), recortado em [0, capacidade] e reordenado, como na H67.
2. **Histórico de calibração.** A semente de C: C calculada, com os pesos congelados, para todos os dias de emissão de 2025-01-01 a 2026-10-12 e passada pela maquinaria de produção em ordem (`conformalize`/`dense_walk_forward`, só resíduos de alvos já observados em `obs_cutoff(D)`); nos dias prospectivos, o histórico passa a incluir o log da noite (o `y` quando observado). Dias entre 2026-10-13 e o início da reemissão ficam de fora do histórico, sem preencher (a janela de 60 resíduos por hora absorve o buraco).
3. **Ressalva declarada.** Os pesos saem do treino de 2025, então os resíduos de C em 2025 são **dentro da amostra** e, nas primeiras semanas de 2026, a janela do calibrador ainda carrega alguns deles (faixa um pouco estreita demais no começo do recorte retrospectivo). Isso é medido (cobertura por trimestre) e não é corrigido.
4. **Distribuição densa e CRPS.** A grade de 99 níveis alinhada ao entregue (`aligned`) vem da mesma `dense_walk_forward`; q10/q90 entregues e q50 de C são os dela.
5. **O e G** são previsões pontuais sem distribuição: o CRPS delas é `|y − x|` (o protocolo, `[report]`). Isso **favorece C** na comparação de CRPS contra um ponto (C é uma distribuição); por isso o RMSE do q50 contra O e contra G é a comparação justa e **exigida em todos os critérios**; o CRPS de C contra O e G é reportado e exigido, mas não carrega informação independente.

### Alvo, escala e janela

Alvo = a **geração realizada com corte**, como no placar: NE de `data/operational/ons_hourly.parquet` (`ne_eol`, `ne_sol`, MW), usinas de `load_plant_series` (MW). Timestamps UTC-3 (Fortaleza). Só dias com as 24 horas e todas as colunas; os mesmos dias e horas para P, O, G e C (comparação pareada). Solar: só `clearsky_ghi > 0`. As métricas absolutas são em MW; o CRPS e a largura vêm normalizados pela capacidade como no protocolo.

### Dados históricos, o risco de vazamento e como medi-lo

O histórico de O e G vem do conjunto `programacao_x_previsao` do ONS (cache `data/raw/ons_programacao/` para o NE; `data/operational/ons_forecast/<usina>.parquet` para as usinas), que é a versão **consolidada**: o ONS avisa que o arquivo pode ser regravado depois da publicação (`ons_compare_ne.md`, "Arquivo consolidado contra ao vivo"). Se G foi reescrito com informação do dia (por exemplo o programa realmente despachado), os pesos treinados em 2025 sobreestimam G e o portão no retrospectivo sai **otimista**. O prospectivo não sofre disso: os pesos são congelados e O e G vêm da cópia ao vivo; um erro de peso por vazamento só pode **piorar** C no prospectivo.

**Como medir.** Existem cópias ao vivo desde 2026-10-18 (`data/ons_forecast/`, `Last-Modified`, ETag e sha256). Nas datas em que há cópia ao vivo, compara-se com o histórico consolidado **do mesmo dia**, de duas maneiras: (a) o arquivo do cache usado no retrospectivo; (b) um arquivo **rebaixado do ONS no dia da leitura**. Por série (as quatro) e por tipo (O e G): fração de arquivos idênticos, diferença absoluta média em MW e em % do nível médio, e o RMSE de O e de G contra o realizado com a versão ao vivo e com a versão consolidada nos mesmos dias. **Rótulo "vazamento material"** (por série e por tipo): a versão consolidada tem RMSE contra o realizado menor que a ao vivo em mais de 3 %, ou a diferença absoluta média passa de 2 % do nível médio. A medida só é avaliada com ≥ 30 dias de sobreposição; antes, só os números. Se houver vazamento material em G de uma série, o retrospectivo dela fica marcado "contaminado" e o portão G68 dela é lido só como descrição (não entra na família). **Em nenhum caso o consolidado entra no veredito**: o veredito usa só a cópia ao vivo.

### Recorte retrospectivo e o portão G68 (política do ledger, item 6)

Dias de emissão **2026-01-01..2026-10-12** (fora da seleção dos pesos), os mesmos dias e horas para os quatro braços. Execução `scripts/experiments/ons_night_blend.py --stage describe` (a criar depois do commit deste registro; só caches locais, nenhuma chamada à rede). Métricas por série: RMSE do q50 (MW) e CRPS completo (grade de 99 níveis alinhada, `dense_walk_forward`) de P, O, G e C, com o ganho de C sobre cada um e IC 95 % de bloco móvel de **7 dias** (`models.d1.block_bootstrap_skill` para o RMSE; `ne_scale_const.crps_block_skill` para o CRPS).

**Portão G68, por série** (necessário, **nunca suficiente**): C contra P, contra O e contra G, ao mesmo tempo, o ganho do RMSE do q50 **e** o ganho do CRPS completo têm limite inferior do IC > 0 (seis condições). Uma série cujo portão vale entra na família de Holm abaixo; uma série cujo portão não vale (ou cujo G esteja marcado "contaminado") fica **descritiva**: é emitida e mostrada, sem célula e sem p de veredito. Todas as séries são emitidas de qualquer modo (a coleta é barata e só o prospectivo vale). O resultado de G68 é gravado em "Resultado" por commit **antes** de qualquer leitura prospectiva e a pertença à família não depende de nenhum dia prospectivo. Esta é mais uma hipótese lida no mesmo recorte já visto (H61, H65, H60, H66, H67 entre outras) e o portão não corrige essa multiplicidade; é mais uma razão para ele ser só condição de entrada.

**Descrição adicional (sem veredito).** Por ano (2025 in-sample dos pesos; 2026 fora da seleção) e por mês: viés, P(y ≤ q50), cobertura de 80 %, por bloco de hora, por estado de corte (`cut_frac` ≤ 1 % contra > 1 %, quando o arquivo de corte cobrir), e a referência **M = (P + G) / 2** (média simples, sem pesos) para mostrar se a escolha dos pesos acrescenta algo à média cega.

### A família de Holm própria: "produto da noite"

**Decisão e justificativa pela política.** As células desta hipótese formam uma família **própria**, de **produto**, **fora** das duas famílias do protocolo v3 (promoção, m = 11; descritiva): o protocolo não é editado (v3 congelado, sha256 `9431a542…f896c` no ledger), e uma versão futura pode incorporá-la.

1. **Não é promoção.** A família de promoção julga "candidato contra incumbente" para **substituir o modelo servido às 13h**. A reemissão da noite não substitui nada: nasce 7 horas depois, com informação do ONS que o modelo das 13h não pode ter, e o log das 13h segue intacto e servido. Não existe sombra incumbente equivalente (item 6): os incumbentes naturais são justamente O e G, que não são modelos nossos nem entram na tabela de sombras. Colocá-la no Holm de promoção mudaria o m das 11 células já pré-registradas (que perderiam potência) por uma pergunta de outro tipo.
2. **Não é só descritiva.** A família descritiva é "modelo contra referências", informativa, sem regra de leitura nem n mínimo; aqui há uma decisão (oferecer ou não um produto novo) que exige controle de erro familiar, n ≥ 90 dias e critério mecânico.
3. **Herda a disciplina da política.** Itens 1 (nenhum veredito do desenvolvimento), 2 e 7 (pré-registro em commit sozinho antes do código), 6 (portão no recorte fora da seleção, com IC > 0 em CRPS e RMSE, antes de uma série entrar na família) e 3 (a hipótese entra no ledger antes de rodar).
4. **Tamanho.** m = o número de séries cujo portão G68 valeu (de 0 a 4); m = 0 significa que nada tem célula e tudo é descritivo. O m é gravado em "Resultado" antes de qualquer leitura prospectiva. Cada célula é uma série. **Nada nesta família promove nada**: o rótulo máximo é "candidata a produto" e oferecer a reemissão (site, digest, contrato) é decisão do Tier 1.

### Comparação PRIMÁRIA (prospectiva, a única com poder de veredito)

Dias de emissão **a partir de `max(2026-10-20, início declarado em config/night_blend.toml)`**, gravados antes da primeira hora-alvo, com as 24 horas-alvo publicadas (solar: as horas de sol), dias em que a série tem log das 13h, cópia ao vivo do ONS válida (sem reescrita; `Last-Modified` anterior ao `issued_at`) e reemissão da noite. Dias sem reemissão **nunca são preenchidos**; replay e backfill reproduzem o log mas não acrescentam dias. O ONS **nunca** é lido do histórico consolidado nesta etapa.

Por série `s` com célula, três testes DM-HLN (variância HAC, lag de 6 dias, correção HLN, diferença média diária, como `config/eval_protocol.toml`):

- **C contra P:** perda = **CRPS completo** (a métrica do protocolo, as duas pontas distribuições);
- **C contra O** e **C contra G:** perda = **erro quadrático do q50** (as duas pontas pontuais; é a comparação justa, ver a nota do CRPS de um ponto).

O p da célula é o **máximo** dos três p bilaterais (teste de interseção-união: a série só rejeita se rejeitar os três) **e** só vale se a diferença média de perda for < 0 nos três (senão, p = 1). **Holm** sobre a família (m do portão). Ordem de relato: Cacimbas, Malhadinha, NE eólica, NE solar.

**Critério de aceitação** (mecânico, na leitura, n ≥ 90 dias de emissão **da série**), por série, todos ao mesmo tempo:

1. a célula: diferença média < 0 nos três testes e p Holm da família < 0,05;
2. ganho de **RMSE do q50** de C contra P, contra O e contra G, todos com IC 95 % de bloco de 7 dias com limite inferior > 0;
3. ganho de **CRPS completo** de C contra P com IC 95 % de bloco de 7 dias com limite inferior > 0 (contra O e G é reportado, ver nota);
4. cobertura do intervalo de 80 % em 0,80 ± 0,03;
5. P(y ≤ q50 entregue) em 0,50 ± 0,05.

Rótulos por série: 1 a 5 → **candidata a produto** (na Cacimbas, é o rótulo do estudo; nada vira produto por este estudo). C vence P mas não vence G (condição 2 falha em G) → **o programado do ONS basta**. C não vence P → **a nossa D+1 basta** (o ONS não acrescenta). CRPS ou RMSE de C significativamente pior que o de P (diferença > 0, p Holm < 0,05) → **rejeitada**. Parada pelas regras de abandono → **abandonada**. O resto → **inconclusiva**. Série fora da família (portão não valeu ou contaminado): o máximo é "candidata a sombra descritiva" e os itens 1 a 5 são lidos como descrição. Enquanto n < 90, nada rotula.

**Data mínima de leitura:** com a primeira emissão em 2026-10-20, o 90º dia de emissão é 2027-01-17; os alvos de D+1 saem do ONS com atraso, então a **primeira leitura é em 2027-01-19**, e a data desliza um dia a cada dia sem reemissão válida (e para cada dia de atraso do início). Ler antes não dá veredito.

### Métricas secundárias (descrevem; fora da família de Holm; nenhuma decide)

RMSE, MAE e viés do q50 (MW) de P, O, G, C e da referência M = (P + G) / 2; P(y ≤ q50) no total, por bloco de 6 h e por trimestre; pinball do q10 e do q90, largura média e cobertura por trimestre; Winkler de α = 0,2; ganho de C sobre P, O e G por bloco de hora, por mês e por estado de corte; o desempenho nas rampas (decil superior de |Δy| em 3 h, `ramp_quantile` do protocolo); dias vencidos (fração dos dias em que C erra menos que cada braço); os pesos realizados; as razões média(O)/média(y) e média(G)/média(y) por mês (no desenvolvimento: eólica NE 1,08 e 1,00, solar NE 1,24 e 1,03); a comparação de O e G ao vivo contra o consolidado (item de vazamento); a latência real (hora de publicação do ONS, hora da reemissão). DM-HLN sobre a perda de pinball do q50, reportado sem ajuste.

### Critérios de abandono (leitura semanal, só para parar; não são veredito)

Uma série é **retirada** da reemissão (os logs ficam), ou a reemissão **para** inteira, se, em qualquer leitura:

1. **dados (para a emissão toda):** mais de 15 % dos últimos 30 dias sem reemissão válida, com pelo menos 30 dias de janela;
2. **cobertura (por série):** com pelo menos 60 dias de emissão, cobertura do intervalo de 80 % de C fora de 0,80 ± 0,06;
3. **acurácia (por série):** com pelo menos 60 dias, ganho de RMSE do q50 de C sobre P ≤ −3 % e limite superior do IC 95 % de bloco de 7 dias < 0 (pior que P com significância);
4. **Malhadinha (regra própria, "nunca pode piorar"):** com pelo menos 30 dias, o limite superior do IC 95 % de bloco de 7 dias do ganho de RMSE do q50 **ou** do ganho de CRPS completo de C sobre P < 0 → Malhadinha retirada;
5. **viés trocado (por série):** com pelo menos 60 dias, P(y ≤ q50 entregue) fora de [0,40; 0,60];
6. **mapeamento do NE defasado:** média de 30 dias de G ao vivo sobre y (soma NE) fora de [0,85; 1,15] numa das séries do NE (no desenvolvimento, 1,00 na eólica e 1,03 na solar) → séries do NE retiradas;
7. **suplantada ou quebrada:** a receita de P de uma série muda (outro modelo ou outro calibrador servido às 13h), o formato do arquivo do ONS muda, ou a cópia ao vivo some, e a emissão não é recuperada em 5 dias. Quando a receita de P muda, a célula daquela série fecha no dia da mudança e a série precisa de novo registro.

Parar não muda o que já foi emitido: a leitura final usa os dias emitidos, e com n < 90 nada rotula.

### O que NÃO conta como evidência

- **Qualquer métrica de 2025-01-01..2026-10-12**, inclusive o portão G68: o desenvolvimento serve ao portão e à descrição e **não dá veredito**. Os pesos saem de 2025 (dentro da amostra), e P contra O e G já foi visto nesse recorte por vários estudos.
- **Qualquer cálculo com O ou G do histórico consolidado** dentro do prospectivo, e qualquer dia prospectivo sem cópia ao vivo válida do ONS (arquivo ausente, reescrito, com `Last-Modified` posterior ao `issued_at`): o dia **não conta**, não é substituído.
- Dias de 2026-10-13 até o início, replay e backfill do log da noite, e a semente do conformal.
- Leituras com n < 90, leituras semanais (só servem ao abandono) e qualquer p-valor delas.
- Ganho de C sobre P **sozinho**: C tem mais informação que P por construção; o que decide é vencer também O e G (rótulos "o programado do ONS basta" e "a nossa D+1 basta").
- O CRPS de C contra um ponto (O, G) como argumento: a comparação que decide, contra pontos, é o RMSE do q50.
- Hora, bloco, mês, estado de corte, nível e qualquer outro recorte: descrevem, não decidem, e não são corrigidos por Holm.
- Ganho em uma série para justificar outra (Cacimbas não empresta evidência à Malhadinha nem ao NE).
- Qualquer variante derivada depois de ver resultado: outra grade, outros blocos, pesos por hora ou por nível de corte, mais um braço (DESSEM, por exemplo), peso fora do simplex, outro recorte do 1,0 %. É outro nome e outro registro.

### Produção intacta

A reemissão só **lê** o log travado das 13h, a cópia ao vivo do ONS e os pesos, e grava em `data/forecasts/night/D+1_<D>.parquet`, write-once. Nada de `src/`, de `scripts/forecast_daily.py`, de `scripts/forecast_plants.py`, de `data/forecasts/D+1_*.parquet`, de `data/forecasts/plants/` ou do `MANIFEST.sha256` muda; os testes provam o bit a bit dos arquivos das 13h antes e depois da reemissão e o replay exato do log da noite. Esta hipótese não toca em `web/`, em `src/api` nem em `tests/api`.

### Fora do escopo

Mudar o modelo servido às 13h; usar NWP novo, observações do dia D ou o DESSEM na reemissão; combinar em quantis ou por hora; reajustar a grade, os blocos ou o 1,0 % depois de ver resultado; mostrar a reemissão no site ou no digest; mudar `config/eval_protocol.toml`. Se o desenho falhar, **não se reajusta**: vira outro nome e outro registro.

### Como rodar (a criar depois do commit deste registro)

```
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/ons_night_blend.py --stage train      # pesos de 2025
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/ons_night_blend.py --stage leak       # ao vivo contra consolidado
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/ons_night_blend.py --stage describe   # portão G68
.venv/bin/python -m pytest -q --no-cov tests/experiments/test_ons_night_blend.py
```

O congelamento é a extração `awk '/^## Pré-registro/{f=1} /^## Resultado/{f=0} f' docs/results/ons_night_blend.md | perl -0pe 's/\s+\z//' | shasum -a 256` (da linha "## Pré-registro" até antes de "## Resultado", sem as quebras de linha finais).

## Resultado

**Portão G68: vale em 2 de 4 séries (NE eólica e NE solar); não vale na Cacimbas nem na Malhadinha.** m da família de produto = **2**. Calculado em 2026-10-19, desenvolvimento, **sem poder de veredito**. Pré-registro commitado sozinho em `3475b21` (o sha256 abaixo confere nesse commit); nada da seção "Pré-registro" foi alterado. O m = 11 da família de promoção não muda.

### Pesos congelados (treino, dias de emissão de 2025-01-01 a 2025-12-31)

Escolhidos pela regra do pré-registro, uma única passada de `scripts/experiments/ons_night_blend.py --stage train`, gravados em `config/night_blend.toml` (write-once) **antes** de qualquer avaliação fora de 2025. Linhas de treino: 8 712 por usina e na eólica NE (363 dias de emissão), 4 415 na solar NE (só `clearsky_ghi > 0`). Pesos (P, O, G) por bloco de 6 h-alvo:

| série | 00-05 h | 06-11 h | 12-17 h | 18-23 h |
|---|---|---|---|---|
| Cacimbas | P só (1; 0; 0) | (0,75; 0; 0,25) | (0,5; 0; 0,5) | P só |
| Malhadinha | P só | (0,5; 0; 0,5) | (0,5; 0; 0,5) | P só |
| NE eólica | (0,25; 0; 0,75) | (0,25; 0; 0,75) | (0; 0; 1) | (0,25; 0; 0,75) |
| NE solar | (0,5; 0,5; 0) | (0,5; 0; 0,5) | (0,25; 0; 0,75) | sem linhas: P só |

RMSE de treino do q50 (MW; P, O, G, C): Cacimbas 19,82 / 21,54 / 21,51 / 19,82 (bloco 0), 22,47 / 28,41 / 24,66 / 21,99 (1), 12,70 / 13,00 / 12,56 / 12,24 (2), 17,86 / 18,16 / 18,27 / 17,86 (3). Malhadinha 5,50 / 6,85 / 6,84 / 5,50 (0), 5,88 / 6,81 / 6,16 / 5,71 (1), 3,70 / 3,94 / 3,81 / 3,61 (2), 5,30 / 6,55 / 6,58 / 5,30 (3). NE eólica 2 048 / 1 858 / 1 576 / 1 520 (0), 2 318 / 3 488 / 1 342 / 1 279 (1), 2 112 / 2 207 / 1 299 / 1 299 (2), 2 114 / 2 060 / 1 595 / 1 555 (3). NE solar 102,8 / 97,5 / 101,5 / 89,4 (0), 952 / 2 148 / 889 / 836 (1), 854 / 1 354 / 729 / 705 (2). Todos dentro da amostra de 2025. O peso de O (`val_previsao`) só aparece num bloco da solar NE; em todo o resto o treino prefere G a O.

Mapeamento do NE da H61 copiado para o git: `config/ons_ne_mapping.csv`, sha256 `0bfa84f8f48efc26f0015722ff9c81e3172858cd25087ba52b10bed83622c6f3` (idêntico a `data/processed/ons_compare_ne/mapping.csv`); gravado antes do primeiro dia prospectivo e fixo daí em diante.

### Congelamento

| passo | quando | o quê |
|---|---|---|
| pré-registro | 2026-10-19 14:42:33 UTC | texto da seção "Pré-registro" congelado antes de qualquer código ou métrica da combinação; sha256 `9da19decd3f7acc8b91c843855e336a8bceb253f8c4d64f3e36f3fb6e9c67f94` (de "## Pré-registro" até antes de "## Resultado", sem as quebras de linha finais); commit `3475b21`, sozinho, só o texto |
| código e testes | depois do commit | `tests/experiments/test_ons_night_blend.py` (13 testes, escritos antes do script) e `scripts/experiments/ons_night_blend.py` |
| treino | depois do código | `--stage train`, uma única passada, pesos acima |
| leitura de vazamento | depois do treino | `--stage leak --refetch`: 2 dias de sobreposição, insuficiente pela regra dos 30 dias (abaixo) |
| descrição e portão | depois do treino | `--stage describe`: uma passada, só caches locais; nenhum peso, regra ou critério mudou |

Reproduzir: `PYTHONPATH=src:scripts:scripts/experiments .venv/bin/python scripts/experiments/ons_night_blend.py --stage {train,leak,describe}`; o hash: `awk '/^## Pré-registro/{f=1} /^## Resultado/{f=0} f' docs/results/ons_night_blend.md | perl -0pe 's/\s+\z//' | shasum -a 256`. Testes: `tests/experiments/test_ons_night_blend.py`.

### Vazamento do histórico consolidado (ao vivo contra consolidado): **insuficiente**

Há 2 dias de cópia ao vivo (2026-10-18 e 2026-10-19; `Last-Modified` 2026-10-17 22:18:07 e 2026-10-18 22:01:49 GMT). Contra o cache consolidado do dia 2026-10-18 e contra um arquivo rebaixado do ONS na leitura (2026-10-19), nos dois dias e nos 629 pontos: **100 % dos pontos iguais**, diferença absoluta média de **0 MW** em O e em G nas quatro séries, e o arquivo rebaixado tem o mesmo sha256 da cópia ao vivo. O cache não tem o dia 2026-10-19 (publicado depois do download). O RMSE contra o realizado não existe (o `ons_hourly` não cobre esses dias). Com 2 dias de sobreposição (< 30), o rótulo "vazamento material" **não é avaliado**: isto só diz que, 1 a 2 dias depois, o ONS ainda não tinha reescrito os arquivos; não diz nada sobre arquivos de meses atrás, que são os que treinaram os pesos. **O portão G68 vale ou não vale sem a medida de vazamento**, e as duas séries que passaram dependem de G, que é onde um vazamento mais pesaria. A leitura fica pendente até haver 30 dias de sobreposição.

### Avaliação: P, O, G e C em 2026-01-01..2026-10-12, fora da seleção dos pesos

P = a nossa D+1 das 13h (a semente de produção com o conformal de produção reproduzido), O = `val_previsao`, G = `val_programado`, C = a combinação com os pesos congelados; as mesmas horas elegíveis nos quatro braços (realizado, P, O, G e C finitos; intervalo finito; solar só com `clearsky_ghi > 0`). Cobertura de 80 %: só P e C têm intervalo. O CRPS de O e de G é `|y − x|` e **favorece C** na comparação; o RMSE do q50 é a comparação justa contra O e G. Viés = Σ(q50 − y) / Σy.

#### Cacimbas (n = 6678 horas, 2026-01-01..2026-10-12)

| braço | RMSE do q50 (MW) | CRPS completo (MW) | cobertura de 80 % | viés % | P(y ≤ q50) |
|---|---|---|---|---|---|
| P | 16,253 | 8,997 | 0,808 | -1,26 | 0,510 |
| O | 17,809 | 13,763 | n/a | 1,15 | 0,527 |
| G | 17,310 | 13,256 | n/a | -5,94 | 0,476 |
| C | 16,125 | 8,910 | 0,805 | -2,53 | 0,504 |

Ganho de C, IC 95 % de bloco móvel de 7 dias (positivo = C melhor):

* C contra P: RMSE do q50 +0,79 % [-0,09; +1,46]; CRPS completo +0,97 % [+0,22; +1,62]
* C contra O: RMSE do q50 +9,46 % [+5,94; +13,04]; CRPS completo +35,27 % [+32,82; +37,89] (CRPS contra um ponto, favorece C)
* C contra G: RMSE do q50 +6,85 % [+4,03; +10,35]; CRPS completo +32,79 % [+30,64; +35,23] (CRPS contra um ponto, favorece C)

* Informativo, C contra M = (P+G)/2 (média cega): RMSE do q50 +0,67 % [-0,49; +2,12]

**G68 Cacimbas: NÃO VALE**

#### Malhadinha (n = 6678 horas, 2026-01-01..2026-10-12)

| braço | RMSE do q50 (MW) | CRPS completo (MW) | cobertura de 80 % | viés % | P(y ≤ q50) |
|---|---|---|---|---|---|
| P | 4,427 | 2,441 | 0,828 | -1,16 | 0,503 |
| O | 5,222 | 4,099 | n/a | -4,86 | 0,475 |
| G | 5,062 | 3,929 | n/a | -10,35 | 0,443 |
| C | 4,430 | 2,436 | 0,825 | -3,04 | 0,492 |

Ganho de C, IC 95 % de bloco móvel de 7 dias (positivo = C melhor):

* C contra P: RMSE do q50 -0,08 % [-1,18; +1,00]; CRPS completo +0,20 % [-0,79; +1,02]
* C contra O: RMSE do q50 +15,16 % [+11,91; +18,32]; CRPS completo +40,56 % [+38,20; +42,75] (CRPS contra um ponto, favorece C)
* C contra G: RMSE do q50 +12,48 % [+9,54; +15,71]; CRPS completo +37,99 % [+35,82; +40,34] (CRPS contra um ponto, favorece C)

* Informativo, C contra M = (P+G)/2 (média cega): RMSE do q50 +2,57 % [+1,17; +4,03]

**G68 Malhadinha: NÃO VALE**

#### NE eólica (n = 6654 horas, 2026-01-01..2026-10-12)

| braço | RMSE do q50 (MW) | CRPS completo (MW) | cobertura de 80 % | viés % | P(y ≤ q50) |
|---|---|---|---|---|---|
| P | 2051,4 | 1078,0 | 0,813 | 5,87 | 0,649 |
| O | 2741,8 | 1918,5 | n/a | 9,20 | 0,679 |
| G | 1599,6 | 1222,1 | n/a | 1,42 | 0,570 |
| C | 1545,5 | 830,5 | 0,816 | 1,97 | 0,589 |

Ganho de C, IC 95 % de bloco móvel de 7 dias (positivo = C melhor):

* C contra P: RMSE do q50 +24,66 % [+19,53; +28,47]; CRPS completo +22,96 % [+18,10; +26,04]
* C contra O: RMSE do q50 +43,63 % [+34,28; +50,25]; CRPS completo +56,71 % [+50,36; +61,37] (CRPS contra um ponto, favorece C)
* C contra G: RMSE do q50 +3,39 % [+1,77; +5,40]; CRPS completo +32,04 % [+30,31; +34,02] (CRPS contra um ponto, favorece C)

* Informativo, C contra M = (P+G)/2 (média cega): RMSE do q50 +3,85 % [+0,97; +6,09]

**G68 NE eólica: VALE**

#### NE solar (n = 3299 horas, 2026-01-01..2026-10-12)

| braço | RMSE do q50 (MW) | CRPS completo (MW) | cobertura de 80 % | viés % | P(y ≤ q50) |
|---|---|---|---|---|---|
| P | 994,3 | 521,3 | 0,773 | 1,44 | 0,490 |
| O | 2113,8 | 1454,0 | n/a | 25,47 | 0,707 |
| G | 876,5 | 649,5 | n/a | 3,83 | 0,564 |
| C | 811,3 | 428,1 | 0,790 | 2,13 | 0,522 |

Ganho de C, IC 95 % de bloco móvel de 7 dias (positivo = C melhor):

* C contra P: RMSE do q50 +18,40 % [+12,66; +23,29]; CRPS completo +17,88 % [+13,20; +21,66]
* C contra O: RMSE do q50 +61,62 % [+54,38; +65,78]; CRPS completo +70,56 % [+64,77; +73,94] (CRPS contra um ponto, favorece C)
* C contra G: RMSE do q50 +7,44 % [+3,54; +10,83]; CRPS completo +34,08 % [+31,24; +36,70] (CRPS contra um ponto, favorece C)

* Informativo, C contra M = (P+G)/2 (média cega): RMSE do q50 +0,85 % [-0,38; +2,06]

**G68 NE solar: VALE**

### Leitura (descritiva, não é veredito)

1. **NE eólica e NE solar: C melhora tudo, e ganha de G com margem.** Na eólica NE, C tem RMSE 1 545 MW contra 2 051 (P) e 1 600 (G); o ganho sobre G é +3,39 % [+1,77; +5,40] no RMSE e a nossa D+1 sozinha perde de G por −28 %. Na solar NE, C ganha de G em +7,44 % [+3,54; +10,83]. A maior parte do ganho sobre P vem de G (que traz o corte esperado, 71,6 % das horas da eólica NE tinham corte na H61): C contra a média cega M = (P + G) / 2 é +3,85 % [+0,97; +6,09] na eólica e +0,85 % [−0,38; +2,06] na solar, então na solar a escolha dos pesos pouco acrescenta à média cega. Cobertura 0,816 e 0,790 (P 0,813 e 0,773); P(y ≤ q50) 0,589 na eólica (fora de 0,50 ± 0,05, herdado do viés de P, 0,649) e 0,522 na solar.
2. **Cacimbas: C não perde em nada e ganha de O e G, mas o ganho sobre P é pequeno.** RMSE +0,79 % [−0,09; +1,46] sobre P (limite inferior abaixo de 0 por 0,09 ponto) e CRPS +0,97 % [+0,22; +1,62]. É o **único** dos seis limites que falhou na Cacimbas, e por pouco: **o portão G68 da Cacimbas não vale**. Por política ela fica descritiva (sem célula), embora seja a série prioritária; os pesos só mexem nos blocos 06-11 h (0,75 P, 0,25 G) e 12-17 h (0,5 P, 0,5 G), e nesses blocos o ganho de RMSE sobre P é +2,9 % e −0,5 %. No desenvolvimento total (informativo) o ganho sobre P é +1,07 % [+0,51; +1,73].
3. **Malhadinha: nada piora, nada melhora.** C contra P: RMSE −0,08 % [−1,18; +1,00], CRPS +0,20 % [−0,79; +1,02]. É o ponto "só P" nas horas noturnas e quase P nas diurnas (viés de C −3,0 % contra −1,2 % de P, cobertura 0,825 contra 0,828): o portão G68 **não vale**; a Malhadinha não piorou, o que o desenho queria.
4. O que isso autoriza: a família de produto da noite nasce com **m = 2** (NE eólica e NE solar), Cacimbas e Malhadinha ficam **descritivas** (emitidas, mostradas sem p). O ganho sobre G na NE é a evidência de produto; a condição "vencer P, O e G" na Cacimbas não foi demonstrada fora da seleção, só quase.
5. Não é veredito: 2026 é recorte já visto por P contra O e G (H61, H65, `ons_compare.md`), os pesos vêm de 2025 e o vazamento do histórico consolidado de G não foi medido (acima). O veredito vem só do prospectivo com `data/ons_forecast/`, a partir de 2026-10-20, com n ≥ 90 dias (primeira leitura em 2027-01-19).

**m da família de produto = 2** (NE eólica e NE solar), gravado antes de qualquer leitura prospectiva. Decisão sobre emissão, workflow, watchdog e placar: do Tier 1 (a fase de emissão não foi iniciada).

### Emissão (fase 2, código; sem efeito sobre o pré-registro)

Decisão do Tier 1 (2026-10-19, depois do portão): emitir as 4 séries a partir de 2026-10-20, com a família de produto m = 2 (NE eólica, NE solar) e Cacimbas e Malhadinha descritivas, fora do site e do digest.

- `scripts/forecast_night.py`: lê só o log travado das 13h de D, a cópia ao vivo do ONS de D+1, `config/night_blend.toml` e `config/ons_ne_mapping.csv`; grava `data/forecasts/night/D+1_<D>.parquet` (write-once, com os pesos, o sha256 e o `Last-Modified` do arquivo do ONS, o sha do log das 13h lido). Sem arquivo do ONS, com arquivo regravado depois da publicação, sem log das 13h, antes de `[emission] start` (2026-10-20) ou depois das 23:00 BRT: nada é gravado e o código de saída avisa. `--replay` reconstrói o log e confere a diferença (0).
- Semente de C (calibração da faixa): `data/operational/night/seed_<série>.parquet`, gerada uma vez por `ons_night_blend.py --stage seed` (C com os pesos congelados nos dias de emissão de 2025-01-01 a 2026-10-12, 15 366 a 15 390 linhas por série); versionada porque a CI não tem o cache do ONS.
- `config/night_blend.toml` ganhou `[emission] start` e `[family] members` (m = 2); os pesos não mudaram.
- Agendamento: um passo do job `archive-ons` de `archive-ensembles.yml`, depois do arquivo do ONS (disparos de 20:30 e 21:30 BRT do cron e os do Worker e do launchd), `continue-on-error`, com alerta próprio; o commit inclui `data/forecasts/night` e o `MANIFEST.sha256`.
- Vigia: `scripts/ops_watchdog.py` avisa, a partir de 22:00 BRT, se faltar o log da noite de D quando o arquivo do ONS de D+1 existir.
- Placar: `scripts/night_scoreboard.py` grava `data/forecasts/night/scoreboard.md`; "acumulando N de 90" abaixo de 90 dias; fora do site, do digest e de `shadow.py`.

### Parada (2026-11-23): regra 1 de abandono

Decisão do autor de 2026-11-23 ("as decisões estou de acordo", sobre o resumo de decisões da coordenação): a reemissão **para** inteira pela regra 1 dos critérios de abandono ("dados", acima), como o texto manda. Rótulo: **abandonada**. São 27 dias emitidos e 23 pontuados por série, abaixo de 90, então nada mais rotula.

- A regra disparou na primeira leitura com 30 dias de janela, em 2026-11-19 (6 de 30 dias sem reemissão válida, 20 %), e estava em 7 de 30 (23,3 %) na janela até 2026-11-22. A noite ainda emitiu em 21 e 22/11, porque o mecanismo só avisava (`scripts/weekly_digest.py`, `::warning::`).
- Os dias sem reemissão desde 2026-10-20 são 02, 08, 11, 17, 18, 19 e 20/11 (27 de 34 emitidos). As 7 faltas são de infraestrutura, não do ONS:
  - 02/11: as reservas não arquivaram o ONS de 03/11;
  - 08/11: o log das 13h saiu em último recurso, depois da última passada;
  - 11/11 e 17 a 20/11: a reserva do Mac contou como feita uma rodada só de `archive` (o defeito C1, corrigido no PR #30, que não estava mesclado em 2026-11-23).
- O placar provisório da noite (n = 23) estava publicado quando a decisão foi tomada. A decisão segue o texto da regra, não esses números.
- A H128 (`ne_points_night.md`) perde o seu comparador: N0 é esta noite na eólica do NE, e a comparação primária dela só conta os dias com os dois logs.
- **Mecanismo.** `[emission] stop = "2026-11-23"` em `config/night_blend.toml` marca o primeiro dia sem reemissão; os pesos não mudaram.
  - `scripts/forecast_night.py` sai com `stopped` (código 0) a partir desse dia.
  - O vigia não cobra mais a noite.
  - O digest mostra uma linha "parada" e não lê mais as regras, que só servem para parar.
  - O placar da noite rotula "abandonada" e segue pontuando os dias emitidos.
  - O passo `pre` de `archive-ensembles.yml` conta a noite como feita, e o passo dela é pulado.
  - Os logs ficam. Os emitidos antes da chave `stop` gravam o sha256 do arquivo sem ela (histórico do git).
- **Novo registro (H68b), se a noite ainda interessar:** só depois do PR #30, com os mesmos pesos congelados, um início novo e n ≥ 90 contados de novo. Os dias de 2026-10-20 a 2026-11-22 não entram nele.
