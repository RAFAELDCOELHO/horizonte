# Tolerâncias da guarda de skew por estação: o histórico decide? (H141, estudo e proposta)

## Pré-registro

Escrito em 2026-11-06 (BRT) **antes** de qualquer código deste estudo e de qualquer número de diferença entre o ao vivo e o arquivo. Antes do congelamento, só leitura de código: `scripts/ops/skew_guard.sh`, `scripts/skew_verdict.py`, `tests/data/test_train_serve_skew.py` (`_nwp_features`, `_with_live_holes`, `_ifs_skew`, `_extra_skew`, as tolerâncias e os comentários com as medições de 10-14, 10-18 e 10-22) e o formato dos snapshots de entrada (`data/forecasts/inputs/<D>_{ne,plants}.parquet`, `scripts/replay_inputs.py`).

A checagem de viabilidade contou só o volume de dados, sem nenhuma diferença:

- logs do GitHub Actions desde 2026-10-13: 118 execuções de `forecast-daily.yml`, 75 de `forecast-morning.yml` e 8 de `refit-monthly.yml`;
- 20 dias com snapshot de entrada (2026-10-17..2026-11-06);
- o cache local do previous-runs (`data/raw/open_meteo/<modelo>/<sítio>/2026.parquet`) termina entre 2026-10-25 e 2026-10-27, conforme o sítio.

**É estudo e proposta, nada mais.** Nenhuma tolerância, teste, workflow ou arquivo de produção muda aqui. A proposta sai como texto (um diff), para o autor decidir. Este registro não tem poder de promoção.

### Pergunta

A guarda compara o NWP ao vivo (Single Runs) com o do arquivo (previous-runs) que treina os modelos. Há dois tipos de checagem:

- **Exatas** (|diff| ≤ 1e-6): GFS e ICON em toda hora, e o IFS nos passos nativos de vento, temperatura e nuvem. As duas fontes têm de guardar o mesmo valor da mesma rodada. Uma diferença ali é outra rodada ou uma hora deslocada, e isso não depende de estação. **Ficam fora do estudo.** Nunca se propõe afrouxá-las.
- **Medidas** (os limites que cresceram "com a estação seca"):
  - o shortwave do IFS nos passos nativos (`IFS_NATIVE_SHORTWAVE_ATOL` + `RTOL`);
  - as médias das horas interpoladas do IFS (`IFS_INTERP_MEAN_TOL`);
  - as tolerâncias da semana e da manhã (`WEEK_EXTRA_TOL`).

  Desde 2026-10-25, por decisão do autor, as duas primeiras só avisam. Em `WEEK_EXTRA_TOL`, a média e o máximo nos passos nativos do IFS bloqueiam.

Pergunta: **por estação, qual limite das checagens medidas teria mantido todo positivo verdadeiro do histórico e tirado os falsos alarmes? E quanto ele arrisca de falso negativo?**

### Estações (fixadas aqui)

Trimestres meteorológicos pela data de emissão: DJF, MAM, JJA e SON. A viabilidade já mostra que todo o histórico cai em SON (2026-10-13..2026-11-06). Para DJF, MAM e JJA, o resultado já se sabe: **não há dados, não há proposta**. Isso fica registrado como resultado, não como omissão.

### Dados

1. **Histórico de veredictos (logs do Actions, só leitura, via `gh`).** Cada execução da guarda em `forecast-daily`, `forecast-morning` e `refit-monthly`. De cada uma se extraem:
   - o veredicto (`real=true|false`) e o código de saída;
   - cada `::warning::` da guarda, com coluna, estatística e valor;
   - cada falha de asserção, com coluna e valor;
   - o resultado da reconferência em D−8.

   Os trechos extraídos ficam num arquivo versionado junto do script, com o id de cada execução. O GitHub não é o Open-Meteo, e nenhuma chamada ao Open-Meteo é feita.
2. **Replay offline (o mesmo cálculo da guarda).** Para cada dia de emissão D em que existe o snapshot e o cache local cobre D 00:00..D+1 23:00 sem buraco, compara-se o NWP ao vivo do snapshot (o que a emissão usou às 13:00) com o do arquivo. A comparação usa as próprias funções do teste (`_with_live_holes`, `_nwp_features`, `_ifs_skew`), importadas sem mudança. O IFS e os seus limites medidos são o objeto. GFS e ICON entram só como conferência de que o replay reproduz a checagem exata (diferença ≤ 1e-6 esperada). Se não reproduzir, o replay é descartado e isso é dito.

### Classificação dos eventos (fixada antes)

- **Positivo verdadeiro:** uma falha de asserção com `real=true` confirmada pela reconferência em D−8, ou que levou a um commit de correção citado na mensagem.
- **Falso alarme:** um `::warning::` de checagem medida, ou um `real=true` que a reconferência em D−8 não confirmou (falha do arquivo daquele dia).
- **Rede:** `real=false` com código de saída ≠ 0 (ConnectTimeout, 503, 429). Não entra na escolha de limite; é contado à parte.

### Controles positivos (o risco de falso negativo)

Sobre os dias do replay, para cada coluna do IFS de cada caso, aplicam-se duas falhas reais conhecidas ao lado ao vivo:

- **PC1, uma hora deslocada:** os valores ao vivo deslocados em +1 h (o desalinhamento que o comentário de 10-18 diz dar centenas de W/m²);
- **PC2, outra rodada:** a versão k+1 do arquivo no lugar da versão k (uma rodada anterior servida como a atual).

A taxa de detecção de um limite é a fração dos casos (dia × caso × coluna) que a checagem, aplicada como a guarda aplica, marca.

### Limite candidato e portão (fixados antes)

Para cada limite medido e para SON: **candidato = máx(limite atual; 1,5 × o maior valor da estatística observado em SON** nos falsos alarmes do histórico e nos valores do replay**)**. O fator 1,5 é a convenção que o próprio arquivo de testes usa. O candidato nunca fica abaixo do atual.

A proposta para SON só sai se valerem as três condições:

- **G1, volume:** ≥ 20 datas de emissão distintas em SON com veredicto nos logs, e ≥ 5 dias de replay para os controles positivos.
- **G2, nenhum positivo verdadeiro perdido:** todo positivo verdadeiro do histórico continua marcado com o candidato.
- **G3, falso negativo:** para cada variável e cada controle (PC1, PC2), a taxa de detecção com o candidato é ≥ 0,95 × a taxa com o limite atual.

Se G1 falhar: **"histórico insuficiente para SON"**, sem proposta. Se G2 ou G3 falhar: sem proposta para aquela variável, e o documento diz qual condição falhou. Para DJF, MAM e JJA: sem dados, sem proposta.

### Leitura (fixada antes)

- **Proposta para SON:** um diff de texto, com o limite por estação nas checagens medidas e os valores atuais fora de SON. O risco de falso negativo é dado pelas taxas de PC1/PC2. Aplicar depende do autor, porque toca a guarda que protege o servido.
- **Sem proposta:** o documento diz por quê (volume, positivo perdido ou detecção). Diz também o que faria a pergunta ter resposta: quantos dias de quais estações, e se o arquivo de veredictos tem de ser gravado pela própria guarda.
- **Em qualquer caso:** os limites que só avisam não podem deixar passar um skew real para o servido, porque não bloqueiam. Afrouxá-los só tira avisos. Os que bloqueiam (`WEEK_EXTRA_TOL`) são os únicos em que um limite mais largo aumenta o risco para o servido, e isso é dito por limite.

### O que NÃO conta como evidência

Outro fator que não 1,5, outra definição de estação, outros controles positivos, ou um limite escolhido para caber num caso visto. Qualquer um desses é outro registro.

### O que esta hipótese nunca faz

Não muda `tests/`, `src/`, `scripts/ops/`, `config/` nem workflows. Não chama o Open-Meteo (o replay só lê caches; o script recusa rodar sem `NEML_NWP_OFFLINE=1`). Não grava nada fora de `docs/results/` e do seu arquivo de eventos.

### Como rodar (a criar depois do commit deste registro)

```
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:tests/data nice -n 15 \
    .venv/bin/python scripts/experiments/skew_season_tolerance.py [--harvest]
```

`--harvest` relê os logs do Actions com `gh` e regrava o arquivo de eventos. Sem ele, o script usa o arquivo versionado.

## Resultado

Gerado por `scripts/experiments/skew_season_tolerance.py` (sem rede ao Open-Meteo; o histórico vem de `skew_season_tolerance_events.json`, colhido com `gh`). Carga da máquina (1, 5, 15 min) no início [21.94, 24.62, 28.11] e no fim [23.26, 24.75, 28.07].

### Volume (G1)

| estação | datas de emissão com veredicto nos logs | dias de replay |
|---|---|---|
| DJF | 0 | 0 |
| MAM | 0 | 0 |
| JJA | 0 | 0 |
| SON | 23 | 5 |

Etapas da guarda lidas: 104, com datas de emissão (D−7) de 2026-10-06 a 2026-10-30. Na checagem de D−7, 47 passaram, 33 tiveram asserção, 22 falharam só na rede, 1 tiveram buraco no arquivo e 1 não teve linha de resultado. Houve 24 etapas com falha de checagem exata (fora do estudo) e 18 em que a reconferência de D−8 liberou o dia.
Replay: 15 casos (dia × caso) com o snapshot e o arquivo completos, nos dias 2026-10-17, 2026-10-19, 2026-10-20, 2026-10-21, 2026-10-23; GFS e ICON idênticos ao arquivo (≤ 1e−6) em 15 de 15, ou seja, o replay reproduz a checagem exata; 47 (dia × caso) sem o modelo no snapshot ou sem o arquivo local (que termina em 25 a 27/10).

### SON: candidato e portão

| limite | atual | pior valor de SON (falsos alarmes e replay) | candidato (1,5 ×) | positivos verdadeiros | execuções com positivo verdadeiro perdido pelo candidato (G2) | PC1 atual → candidato | PC2 atual → candidato | G3 | guarda inteira com o candidato, PC1 / PC2 | proposta |
|---|---|---|---|---|---|---|---|---|---|---|
| shortwave nos passos nativos (`IFS_NATIVE_SHORTWAVE_ATOL`, com o RTOL de 3 % mantido) | 12,00 | 76,00 | 114,00 | 2026-10-18 shortwave_radiation_caetite 76,00 | 2 (G2 falha) | 1,000 → 1,000 | 0,743 → 0,029 | falha | 1,000 / 0,171 | não |
| média das horas interpoladas, vento a 100 m (km/h) | 2,00 | 2,62 | 3,93 | nenhum | 0  | 0,457 → 0,029 | 0,514 → 0,086 | falha | 1,000 / 1,000 | não |
| média das horas interpoladas, temperatura (°C) | 0,80 | 0,65 | 0,98 | nenhum | 0  | 0,829 → 0,686 | 0,171 → 0,171 | falha | 1,000 / 1,000 | não |
| média das horas interpoladas, shortwave (W/m²) | 20,00 | 28,94 | 43,41 | nenhum | 0  | 1,000 → 1,000 | 0,171 → 0,029 | falha | 1,000 / 0,743 | não |
| média das horas interpoladas, nuvem (%) | 12,00 | 12,50 | 18,75 | 2026-10-17 cloud_cover_mossoro 12,38 | 5 (G2 falha) | 0,229 → 0,143 | 0,771 → 0,486 | falha | 1,000 / 1,000 | não |

PC1 = os valores ao vivo uma hora atrasados; PC2 = a versão k+1 (uma rodada anterior) no lugar da k. A taxa é a fração dos casos (dia × caso × coluna do IFS daquela variável) que a checagem do limite marca; "guarda inteira" soma a checagem exata dos passos nativos (vento, temperatura e nuvem) e todas as checagens medidas, com o candidato no lugar do limite atual (descritivo, fora do portão).

### Semana e manhã (`WEEK_EXTRA_TOL`, só nos logs)

| variável | estatística | tipo | classe | n | máximo |
|---|---|---|---|---|---|
| temperature_2m | extra-max | blocked | fa | 2 | 1,200 |
| temperature_2m | extra-max | warned | fa | 6 | 1,200 |
| temperature_2m | extra-mean | blocked | fa | 2 | 0,146 |

Sem replay da semana e da manhã (os snapshots guardam só a D+1), G3 não se mede para `WEEK_EXTRA_TOL`: pela regra, nenhuma proposta para esses limites, que são os únicos medidos que bloqueiam.

### Outras estações

DJF, MAM e JJA: nenhuma data de emissão nos logs e nenhum dia de replay. Sem dados, sem proposta.

## Leitura

Escrita à mão depois do resultado; os números são os das tabelas acima. Nenhuma tolerância, teste ou workflow muda.

**Resultado: nenhuma tolerância por estação é proposta.** O histórico tem volume para SON (G1 vale: 23 datas de emissão com veredicto e 5 dias de replay), mas nenhum dos cinco limites medidos da D+1 passa no portão. DJF, MAM e JJA não têm nenhum dado. A pergunta "qual limite por estação" não tem resposta honesta com o histórico de hoje, nem para SON.

**Por que SON não passa:**

- **O shortwave nativo é o limite que mais importa, e não pode subir.** O candidato (1,5 × 76 = 114 W/m²) perderia o positivo verdadeiro de 18/10 em Caetité (76 W/m², confirmado pela reconferência de D−8; G2 falha). Também deixaria de pegar uma rodada trocada nas colunas de shortwave: a detecção de PC2 por esse limite cai de 0,743 para 0,029 (G3 falha). No shortwave não existe checagem exata nos passos nativos, então é esse limite que olha a coluna de shortwave. Com o candidato, só 0,171 das colunas de shortwave seriam marcadas em PC2.
- **Médias interpoladas:** G3 falha nas quatro variáveis. Na nuvem, G2 também falha, pelo positivo verdadeiro de 17/10 em Mossoró (12,375 %).
  - Shortwave: PC2 cai de 0,171 para 0,029.
  - Vento: PC1 cai de 0,457 para 0,029, e PC2 de 0,514 para 0,086.
  - Temperatura: PC1 cai de 0,829 para 0,686, abaixo de 0,95 ×.
  - Nuvem: PC2 cai de 0,771 para 0,486.
- **Semana e manhã (`WEEK_EXTRA_TOL`):** sem replay, G3 não se mede, e pela regra não há proposta. São os únicos limites medidos que bloqueiam, então são justamente os que mais precisariam de controle positivo.

**Risco de falso negativo, explícito:**

- **Afrouxar as médias interpoladas de vento, temperatura e nuvem não deixou passar nenhuma das duas falhas simuladas.** Com o candidato, a guarda inteira ainda pega PC1 e PC2 em 1,000 das colunas dessas variáveis, porque a checagem exata dos passos nativos (que não muda) já marca a hora deslocada e a rodada trocada. Isso vale para qualquer afrouxamento das médias, porque a checagem exata não depende delas. É descritivo e fora do portão, que mede cada limite sozinho. A amostra é pequena: 0 perdas em 35 colunas por variável, 15 casos e 5 dias de outubro. O limite superior de 95 % (regra do três) fica perto de 9 % por coluna e de 20 % por caso, não em zero. Os avisos não bloqueiam hoje; afrouxá-los só tira ruído do resumo.
- **Afrouxar o shortwave (nativo ou médio) tem risco, mas não nas duas falhas simuladas.** As falhas simuladas trocam a rodada (ou a hora) de todas as variáveis ao mesmo tempo. Por caso (dia × caso), a checagem exata dos passos nativos de vento, temperatura e nuvem pega PC1 e PC2 em 15 de 15, qualquer que seja o limite do shortwave. O risco que sobra é um skew **só do shortwave**: por exemplo, uma rodada antiga entrando só numa coluna com buraco, ou um erro na convenção da média horária. Esse caso não foi simulado, e nele o limite do shortwave é a única checagem. Por coluna de shortwave, o candidato nativo marcaria só 0,171 das rodadas trocadas, e o candidato da média 0,743.
- Os controles são só dois tipos de falha (uma hora deslocada e uma rodada anterior). Um skew de código diferente, como outra unidade, outro sítio ou outro arredondamento, não foi simulado.

**A regra de positivo verdadeiro não separa um skew real de uma mudança de regra.** Os dois "positivos verdadeiros" do histórico são **as mesmas medições, das mesmas datas de emissão**, que em outras execuções entraram como falso alarme:

- O shortwave de Caetité (76 W/m², emissão de 10-18) bloqueou nas execuções de 10-25 da manhã. As execuções de 10-25 da tarde mediram o mesmo valor depois que a regra virou aviso.
- A nuvem de Mossoró (12,375 %, emissão de 10-17) bloqueou na D−7 das execuções de 10-24 e reapareceu na fase D−8 das execuções de 10-25: 2 vezes bloqueada, 5 vezes avisada.

A mesma medição vira positivo verdadeiro ou falso alarme conforme a versão do código que rodou. Como o pior falso alarme de SON contém o próprio valor do positivo verdadeiro, G2 falha por construção nesses dois limites.

Além disso, nos dois casos quem confirmou na D−8 foi **outra coluna**, porque a guarda bloqueia com qualquer divergência na D−8:

- Para a emissão de 10-17, a D−8 (10-16) falhou na checagem exata do GFS, um glitch de arquivo conhecido daquele dia, e no shortwave de Caetité (73).
- Para a de 10-18, a D−8 (10-17) falhou na nuvem de Mossoró.

Pela regra pré-registrada, os dois contam como positivos verdadeiros. Uma leitura menos literal os chamaria de falsos alarmes. Mesmo assim, G3 falha nos cinco limites, e o veredito não muda: a revisão independente testou quatro variantes de classificação, e G3 falhou em todas.

**O que faria a pergunta ter resposta:**

1. **A guarda gravar a própria distribuição.** Hoje o log só mostra o que passa do limite, e o cache local do previous-runs termina em 25 a 27/10, o que limitou o replay a 5 dias. Se cada execução gravasse, por coluna, o máximo nativo, o excesso relativo e a média interpolada (as mesmas três estatísticas de `column_stats`), num arquivo versionado como os snapshots, um ano daria as quatro estações com dezenas de dias cada.
2. **Controles positivos da semana e da manhã.** Exigiriam snapshots de entrada desses produtos ou um replay no runner. A segunda opção pede rede e o OK do autor.
3. Com isso, este mesmo portão poderia ser refeito por estação, num registro novo.

### Verificações

- O replay reproduz a guarda: GFS e ICON idênticos ao arquivo (≤ 1e−6) em 15 de 15 casos. As funções que montam a comparação são as do próprio teste (`_with_live_holes`, `_nwp_features`), importadas sem mudança. O script confere que os limites atuais que ele usa são os do teste (asserções em `run`).
- **Desvio do pré-registro, declarado:** a checagem `_ifs_skew` não é chamada; foi reimplementada em `column_stats` e `flagged`, porque o portão precisa das estatísticas e não só do veredicto. A revisão comparou as duas em 3000 quadros aleatórios: 0 divergências. O PC2 usa a versão k+1 do próprio ao vivo, e não a do arquivo como o texto diz; o efeito é o mesmo (uma rodada anterior servida como a atual).
- **Revisão independente (Opus, só leitura):** sem bug que mude o veredito. Corrigiu quatro frases desta Leitura: a cobertura dos controles por caso, "os mesmos valores em outros dias", a coluna que confirmou na D−8 e o "risco zero".
- Três execuções (a última com o script limpo em `9d7a70e`) deram o documento idêntico, a menos da linha da carga.
- 7 testes com valores à mão (`tests/experiments/test_skew_season_tolerance.py`).
- 5 mutantes ficam vermelhos: a regra de D−8, a rodada anterior, o fator 1,5, a média só das horas interpoladas e o filtro de segredos. A mensagem do commit `0379dc1` diz 6 por engano; são 5.
- O arquivo de eventos não guarda nenhuma linha com chave, token ou URL com `apikey`: o filtro tira a linha inteira, e um teste cobre isso.
- O histórico é o que o `gh` devolveu em 2026-11-06. Uma execução (de 10-19) não tinha mais log.

### Limitações

- **Uma estação só, e curta:** 23 datas de emissão nos logs e 5 dias de replay, todos de outubro de 2026, no auge da estação seca no interior.
- **Logs censurados:** só aparece o que passou do limite. O pior valor de SON é o máximo visto, não o da distribuição.
- **Valor desconhecido nos logs:** um aviso do shortwave nativo traz só a diferença, sem o valor naquele passo. A diferença entrou inteira como excesso, o que é conservador e faz o candidato subir.
- **Data de emissão de cada etapa:** é a data da execução em BRT menos 7 dias (D−8 na reconferência). Execuções repetidas no mesmo dia contam uma vez por data de emissão no volume, mas os seus avisos entram todos na contagem de falsos alarmes.
- **O replay compara outra hora de busca:** o ao vivo das 13:00 do dia, do snapshot, contra o arquivo do previous-runs. A guarda real busca o ao vivo 7 dias depois. As duas fontes dão o mesmo valor, e GFS e ICON idênticos em 15 de 15 casos são a evidência disso.

### Decisões em aberto para o autor

- **Tirar os avisos de média interpolada de vento, temperatura e nuvem** (só avisam). Nas duas falhas simuladas, a checagem exata nativa pegou tudo: 0 perdas em 35 colunas, 15 casos e 5 dias, com limite superior de 95 % perto de 9 % por coluna. Exigiria um registro novo, porque o portão deste mediu cada limite sozinho.
- **Gravar as estatísticas da guarda por execução** (item 1 acima): toca a guarda e o workflow.

### Proposta (texto para o autor)

Nenhum diff de tolerância. A proposta é **não mudar nenhuma tolerância agora**. Se o autor aprovar, o que pode vir é a gravação das estatísticas, para que esta pergunta tenha resposta daqui a um ano:

```diff
--- a/tests/data/test_train_serve_skew.py
+++ b/tests/data/test_train_serve_skew.py
@@ def test_live_single_runs_match_backtest_previous_runs_for_extra_models(
     blocking, warned = _ifs_skew(expected, diff)
+    _record_stats(model, sites, day, expected, diff)  # max nativo, excesso, média
     if warned:
```

`_record_stats` escreveria uma linha por coluna (dia, modelo, sítio, as três estatísticas) num arquivo que o workflow guardaria como os snapshots. Para isso, o passo da guarda no workflow teria de salvar esse arquivo, e isso pede o OK do autor.
