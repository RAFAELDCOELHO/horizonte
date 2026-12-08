# Semana da eólica do NE (D+2..D+6) com os 18 pontos eólicos da H50 (H139)

## Pré-registro

Escrito em 2026-11-06 (BRT) **antes** de qualquer código deste estudo, de qualquer dado novo e de qualquer número do braço novo. Os dados de que o braço novo precisa **ainda não existem no Mac** (abaixo); a busca depende do OK do autor e de minutos do GitHub-hosted, que acabaram em 2026-11-04. Antes do congelamento leu-se só código e documentos: `docs/results/ne_week.md` (H125, **com o resultado**), `scripts/experiments/ne_week.py`, `docs/results/ne_week_strong.md` (H132, com o resultado), `scripts/experiments/ne_nwp_points.py` (H50: `POINTS`, `regional_index`, `index_specs`), `scripts/plants_week.py`, `scripts/experiments/ne_solar_points.py` (a fórmula de custo das buscas), `scripts/experiments/ne_solar_dni_temp.py` e `.github/workflows/fetch-solar-points.yml` (a busca única da H127). A única execução foi uma checagem de dados, sem modelo nem métrica:

- os caches dos pontos do NE (`data/raw/open_meteo_points/{gfs_global,ecmwf_ifs025,icon_global}/wp01..wp18`, os 18 pontos da H50, e `data/raw/open_meteo/<modelo>/<12 sítios>`) só têm `wind_speed_100m_previous_day1..2`;
- o cache semanal da Cacimbas (`data/raw/open_meteo/<modelo>_week/cacimbas`) cobre 2024-03-01 00:00 .. 2026-10-12 23:00 (22 944 horas). O GFS não tem buraco em nenhuma das versões 1..7. O IFS tem buracos crescentes na versão (0,59 % na 1 a 1,24 % na 7), e a versão 7 do ICON é toda nula;
- os caches do braço W da H125 na eólica existem (`data/processed/operational_d1_preds_ne_week_eol_d<k>_W.parquet`, k = 1..6).

**O que já se conhece, e por isso não é evidência nova:** todos os números da H125. Na eólica, W, com o tempo de um só ponto (Cacimbas), não vale em nenhum k: ganha de P1 por +10,7 % a +16,2 %, mas não de P7 (−0,4 % a +8,4 %, IC com 0) nem de C depois de D+2 (em D+2, +7,60 % [+0,52; +15,38], p Holm 0,452). Também se conhece a H50 na D+1: os 9 índices regionais de vento a 100 m dos 18 pontos entram na receita servida (`ne_points`).

### Pergunta

A H125 declarou o seu limite: um ponto no norte do Ceará não representa o vento da Bahia nem do Rio Grande do Norte. A r3 do juiz deixou o resíduo "a semana da eólica com os sítios do NE nas versões 3..7, baixadas num runner". A pergunta é se os índices regionais da H50, com as versões que a semana exige, dão à eólica do NE a semana que o ponto único não deu.

### Hipótese

**H139:** na eólica do NE agregado, para cada k = 2..6, emitida em D às 13:00 BRT, a energia diária de D+k prevista por **WP** (W da H125 mais os índices regionais da H50, de GFS e IFS) erra menos (RMSE da energia diária) do que as três referências da H125: P1, P7 e C.

### Dados: a busca (especificação exata, fixada aqui)

- **Variável:** `wind_speed_100m` (a única dos índices da H50), versões `_previous_day1..7` (7 colunas). As versões 1 e 2 já estão no cache e vêm só para conferência (abaixo). A 8 não existe no arquivo.
- **Pontos:** os 18 de `ne_nwp_points.POINTS` (wp01..wp18, coordenadas e pesos de capacidade SIGA 2026-10-01 como estão no código), na versão do arquivo `efb408b`.
- **Modelos:** `gfs_global` e `ecmwf_ifs025`. O ICON fica de fora pela mesma regra da H125 (versão 7 nula), que é de disponibilidade, não de ajuste.
- **Período:** horas válidas de 2024-03-01 00:00 a 2026-10-12 23:00 (UTC−3). É o `NWP_TRAIN_START` e o fim do ONS local; o quadro da semana não usa nada fora disso.
- **Pedidos:** um por (modelo, ponto, ano civil), ou seja, 2 × 18 × 3 = **108 pedidos**.
- **Custo pela fórmula publicada** (`ne_solar_points`: max(1, colunas/10) × max(1, dias/14)), com 7 colunas (fator 1) e 306 + 365 + 285 = 956 dias por par: 68,29 por par × 36 pares = **≈ 2 458 chamadas ponderadas**, um limite de 3 000 no script. Fica abaixo de 5 000 por hora e 10 000 por dia do plano gratuito.
- **Tempo, por estimativa:** cerca de 31 s por pedido, como na H127 (2026-11-04), dá 56 min, dentro de um timeout de 120 min.
- **Tamanho, por estimativa (não medido):** 36 pares × 22 944 horas = 825 984 linhas × 7 colunas, cerca de 23 MB por modelo em float64 na memória. Em parquet, deve dar de 10 a 25 MB por modelo.
- **Onde:** `data/operational/wind_week_points_h139/<modelo>.parquet` mais `manifest.json` (sha256, linhas, parte nula por coluna, custo, id do run), commitado pelo job. O Mac só lê esse arquivo, offline.
- **Guardas, as da H127, sem mudança:**
  - só GitHub-hosted, nunca `vars.RUNS_ON` (o IP do Mac é a cota de produção);
  - sem chave;
  - só entre 09:30 e 10:29 BRT;
  - grupo de concorrência próprio, nunca `data-writer`;
  - uma sondagem de 2 pedidos antes (um por modelo, 14 dias), que para se alguma coluna vier vazia;
  - nunca roda de novo se o manifest já estiver na árvore;
  - os dados ficam num diretório temporário até todos os pares chegarem.
- **Conferência, antes de qualquer modelo:** as versões 1 e 2 baixadas contra o cache atual dos mesmos pontos. Se mais de 0,1 % das horas com os dois valores finitos diferirem por mais de 0,05 km/h, o estudo para e isso é relatado, sem modelo: o arquivo mudou, e seria outro registro. Se algum par (modelo, ponto) tiver mais de 3 % de nulos em alguma versão 3..7, o mesmo.

### Braços

| braço | o que é |
|---|---|
| **WP** (candidato) | o mesmo LightGBM quantílico de produção e o mesmo quadro da H125 (`ne_week.frames`, `build_d1_frame(..., lead_days=k)`, `BASE_FEATURES` mais GFS e IFS do ponto `cacimbas`), mais os **6 índices regionais** da H50 (n, c e s, cada um × GFS e IFS): média dos 18 pontos ponderada pela capacidade, região por região e versão por versão. O índice é NaN se faltar qualquer ponto, sem renormalizar (`ne_nwp_points.regional_index`). A versão de cada hora vem da regra da H125 (`select_version(lead_days=k)`, `(k, k+1)`, regra de 8 h). Num buraco da versão escolhida vale a seguinte, e um buraco nas duas tira a linha. Parâmetros da D+1 sem ajuste; treino desde 2024-03-01; refit mensal com o corte do primeiro dia de emissão do mês (`operational_d1.walk_forward`); aquecimento como na H125. Energia do dia = soma das 24 horas do q0.5 cru. |
| **W** (descritivo) | o braço W da H125, lido do cache gravado, sem re-treino; o script confere que as chaves `(issue_date, hour)` e o `y` batem com o quadro reconstruído. Mede o que os 18 pontos acrescentam ao ponto único. |
| **B0** (descritivo) | o braço B0 da H125, lido do cache (sem NWP). |
| **P1, P7, C** (referências) | as da H125, sem mudança: a energia de D−1, a média de D−7..D−1 (só com os 7 dias completos) e `ClimatologyD1` ajustada nos alvos anteriores a 2025-01-01. |

As linhas com buraco de NWP em WP saem de **todos** os braços, então as comparações usam as mesmas linhas. Se a parte das horas observadas que sai passar de 3 % (`MAX_DROPPED_SHARE`), o script falha. Se WP tiver uma linha que o cache de W não tem, o script também falha. O k = 1 fica fora: a D+1 com os pontos já é a H50.

### Período pontuado e métricas

Os da H125: dias de emissão de 2025-01-01 até o último com o dia-alvo D+k completo até 2026-10-12 23:00. Por k:

- skill = 1 − RMSE(WP)/RMSE(ref) da energia diária contra P1, P7 e C, com IC 95 % de bloco móvel de 7 dias (`models.d1.block_bootstrap_skill`, 1000 sorteios, semente 0);
- p-valor de Diebold-Mariano com HLN (`evaluation.significance.dm_test`) sobre o erro quadrático diário, `horizon = k`;
- descritivos: MAE, RMSE e viés em MWh e em % da energia média; WP contra W e WP contra B0 (skill, IC e p de DM, fora do portão); a faixa diária de 80 % pelo método da semana das usinas (`plants_week.band_coverage`) e a sua cobertura.

### Portão G139 (fixado aqui)

Família de Holm: 1 série × 5 antecedências (k = 2..6) × 3 referências = **m = 15**, p-valores bilaterais de DM-HLN, `evaluation.significance.holm_adjust`. Uma célula k **vale** quando WP, contra P1, P7 **e** C ao mesmo tempo, tem skill pontual > 0 e p ajustado < 0,05. O produto cobre D+2..D+K, com K o maior k tal que todas as células de 2 a K valem, sem buracos. Se a célula k = 2 não valer, a eólica não ganha semana. A faixa diária só sai nas células com cobertura entre 0,75 e 0,85.

### Leitura (fixada antes)

- **vale:** o retrospectivo autoriza escrever o código de emissão da eólica de D+2..D+K, como produto separado, sem tocar na D+1 nem em `config/serving.toml`, e com placar prospectivo próprio. Agendar a emissão continua dependendo do autor e exige uma busca diária ao vivo das versões 3..7 nos 18 pontos, um custo de cota que a decisão tem de pesar.
- **não vale:** nada é emitido. Com os 18 pontos, a semana da eólica do NE não supera o que o usuário já tem, e o limite da H125 deixa de ser a explicação.
- **WP contra W** se descreve como está: é a medida do que os 18 pontos acrescentam ao ponto único. Se WP valer e o IC de WP contra W incluir 0, isso é dito.

### O que NÃO conta como evidência

Qualquer variante escolhida depois de ver o resultado: outros pontos, outro peso, o ICON, outras variáveis, as versões escolhidas de outro jeito, outra janela da faixa, outro conjunto de features, outro modelo, outra referência (como a R da H132). É outro nome e outro registro.

### O que esta hipótese nunca faz

Não muda `src/`, `config/`, a D+1, a sombra nem o site. A busca é o único acesso à rede, num job único no GitHub-hosted, e só existe se o autor der o OK. A avaliação roda só offline (`NEML_NWP_OFFLINE=1`; o script recusa rodar sem ele). Nada é reajustado depois de ver o resultado.

### Decisões em aberto para o autor

- **A busca única** (o workflow, como o da H127): OK do autor e minutos do GitHub-hosted. Sem os dois, a H139 fica pendente.
- **Onde guardar os dados:** commitados em `data/operational/` como o desenho da H127, de 20 a 50 MB no total pela estimativa, ou só como artefato do run (90 dias).

### Como rodar (a criar depois do commit deste registro)

```
python scripts/experiments/ne_week_points.py --stage fetch  # só no job do GitHub-hosted
NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments nice -n 15 \
    .venv/bin/python scripts/experiments/ne_week_points.py --stage evaluate
```

## Desvio do pré-registro

Escrito em 2026-11-06, junto com o código e **antes de qualquer dado** (a busca ainda não rodou). Nenhum dos dois pontos muda um braço, uma referência ou o portão.

1. **A cadeia de versões.** O texto do braço WP diz que, "num buraco da versão escolhida vale a seguinte, e um buraco nas duas tira a linha". A mesma frase manda seguir "a regra da H125", e o construtor compartilhado que a H125 usou (`data.operational._add_nwp`, chamado por `ne_week.frames`) ainda tenta a versão k+2 quando ela existe no quadro. Com as versões 1..7, ela existe para k = 2..5. Vale o código da H125, sem mudança, para W e WP igualmente; a linha só sai quando todas as versões da cadeia têm buraco.
2. **O último pedido termina em 2026-10-13 (GMT), não em 2026-10-12.** As datas dos pedidos são GMT, e as horas 21 a 23 de 2026-10-12 (UTC−3) caem em 2026-10-13 GMT. É um dia a mais por par: 957 dias em vez de 956, e **2 460,86** chamadas ponderadas em vez de ≈ 2 458 (`--stage count`), mais 2 da sondagem. O script corta tudo fora de 2024-03-01 00:00 .. 2026-10-12 23:00 (UTC−3) antes de gravar.
3. **Os dados ficam em memória, não num diretório temporário,** até os 108 pedidos voltarem (o pré-registro diz "diretório temporário"). O efeito é o mesmo: nada é gravado nem commitado com a busca pela metade.
4. **A conferência das versões 1 e 2 junta os 18 pontos de cada modelo numa só conta** ("das horas", como está escrito). Um ponto sozinho com pouco mais de 0,1 % das horas fora pode passar diluído. Por isso o resultado também mostra a pior parte por ponto (`worst_point_share_off`), só como descrição: a regra de parada continua a do texto. **Decisão em aberto para o autor:** se a regra deveria ser por ponto.
5. **A C é ajustada no quadro de WP**, que já não tem as linhas com buraco nos índices (no máximo 3 % das horas observadas, pela regra do script). Isso cumpre "as linhas saem de todos os braços", mas não é literalmente a C da H125 "sem mudança".

Depois da revisão independente (Opus, só leitura, 2026-11-06), entraram três coisas:
- uma checagem de que os 6 índices estão mesmo entre as features de WP (sem ela, WP poderia virar um re-treino de W sem ninguém notar);
- duas guardas no job: ele recusa rodar de novo um run que falhou (`run_attempt` > 1) e recusa rodar antes de os dados da H127 estarem na árvore, para que as duas buscas nunca dividam uma hora da cota;
- o resultado passa a mostrar os erros em % da energia média, as datas, os buracos descartados e a regra da faixa por k.

As retentativas (até 4 por pedido, cada uma com até 3 tentativas internas do cliente) não entram na conta de custo do manifest, como na H127.

O código: `scripts/experiments/ne_week_points.py` (`--stage count`, `fetch` e `evaluate`), os testes em `tests/experiments/test_ne_week_points.py` (18, com 15 mutantes que os testes pegam) e o job `.github/workflows/fetch-wind-week-points.yml` (o da H127 com só os nomes, os caminhos e o comando trocados). A busca foi aprovada uma vez pelo autor (2026-11-06, "Sim, uma vez (Recommended)", repassado pela sessão b7). O disparo é da b7, depois da H127 e quando os minutos do GitHub-hosted voltarem.
