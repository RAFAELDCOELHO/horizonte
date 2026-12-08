# Prever a geração possível e o corte separados melhora o realizado?

Experimento: `scripts/experiments/potential_target.py` (somente leitura do pipeline; testes em
`tests/scripts/test_potential_target.py`). Por usina eólica (Cacimbas 86,1 MW e Malhadinha 1 23,1 MW,
CE), 650 dias de emissão (2025-01-01 a 2026-10-12), 15 600 horas por usina.

## Veredito

- **Prever o possível e o corte em separado e combinar não ganha** do modelo atual (variantes b e c):
  Cacimbas −1,8 % (c) a −10,4 % (b) de RMSE, Malhadinha −7,6 % (c) a −14,8 % (b). O modelo do possível
  é bom no que mede (contra o possível, RMSE 17,3 MW contra 20,8 MW do atual em Cacimbas), mas o corte
  que sobra por prever estraga o realizado: nas horas com corte o erro sobe de 19,4 para 21,8 MW em
  Cacimbas (c).
- **A variante (d), o modelo atual com colunas de estado do corte, passa o critério declarado**: ganho
  de RMSE de +1,9 % (IC 95 % +0,9 a +2,9) em Cacimbas e +2,7 % (+1,5 a +3,8) em Malhadinha, cobertura de
  80 % de 0,803 e 0,802, e ganho sobre o placebo com IC acima de 0 nas duas.
- **Mas o ganho é pequeno e não está firme.** São 0,4 MW (Cacimbas) e 0,15 MW (Malhadinha) de RMSE; em
  2025 o ganho é claro (+2,5 % e +4,0 %), em 2026 o IC cobre 0 nas duas usinas (+1,0 % e +0,3 %); em
  Cacimbas o placebo (as mesmas colunas com dias embaralhados) já dá +0,8 % e o piso do ganho de (d) sobre
  ele é +0,1 %. A janela é a mesma em que todas as escolhas foram feitas: não é holdout.
- **Recomendação ao Tier 1:** não trocar a produção agora. Rodar (d) com defasagem de 2 dias
  (`d_lag2`, mesmo ganho, sem depender do arquivo de corte das 12:07) como desafiante em sombra e
  promover pelo placar ao vivo. Plano na seção "Plano de integração". O experimento usa o GFS sozinho; a
  produção passou a ser GFS + IFS + ICON em 2026-10-14, então o teste precisa ser refeito nesse quadro
  antes de qualquer promoção.

> **Atualização 2026-10-14:** o teste acima é GFS-only. A seção final, "Refeito sobre o quadro multi-NWP", repete (a) e (d) no quadro de produção (GFS + IFS + ICON) e **substitui a recomendação sobre a defasagem 2**: ela não se sustenta no multi-NWP.

## Protocolo e critério (fixados antes de ver o teste)

Mesmo protocolo de `scripts/plants_d1.py`: emissão em D 13:00 BRT, alvo D+1 00 a 23 h, observações até
D-1 23:00, LightGBM quantílico com refit mensal (parâmetros de `models.d1._PARAMS`, sem ajuste), GFS
previous-runs na coordenada da usina, ENSO defasado, calibrador de produção (`mondrian_median_aci`,
janela de 60 por hora, ACI γ = 0,005), pontuado de 2025-01-01. A variante (a) é recalculada no próprio
script com o mesmo quadro e reproduz a produção (RMSE 19,43 e 5,67 MW, skill 0,251 e 0,190 contra a
persistência, de acordo com `ons_compare.md` e `backtest.json`).

**Critério:** promover a melhor variante se o ganho de RMSE sobre (a) tiver IC 95 % (bootstrap por blocos
de dias, 1000 sorteios, `models.d1.block_bootstrap_skill`) inteiro acima de 0 nas duas usinas e a
cobertura do intervalo calibrado de 80 % ficar entre 0,75 e 0,85. Regra extra, também declarada antes,
para (d): o ganho sobre o placebo precisa ter IC acima de 0. Nenhum hiperparâmetro foi ajustado.

| variante | alvo e modelo |
|---|---|
| (a) atual | realizado; quadro de produção (GFS) |
| (b) possível | possível = clip(realizado + corte, 0, capacidade); colunas autorregressivas calculadas sobre o possível; 9 quantis (0,05 a 0,95) |
| (c) possível × retenção | (b) + modelo quantílico da retenção r = realizado / possível (peso = possível, só horas com possível ≥ 2 % da capacidade; colunas: calendário, estado do corte, NWP), combinados por Monte Carlo (1000 sorteios, hipercubo latino, independentes, cauda plana); q10/q50/q90 do produto calibrados como as demais |
| (d) atual + corte | (a) + 7 colunas de estado do corte (ver abaixo) + calendário `is_sat`, `is_sun`, `hol_eve`, `hol_after`, `hol_bridge`, `hol_uf` (feriados nacionais e do CE) |
| (d) placebo | as colunas de (d) com os dias embaralhados (semente 0) |
| (d) defasagem 2 | (d) com todo o estado do corte atrasado um dia (mais novo: D-2 23:00) |
| (c) caudas até os limites | (c) com as caudas dos extremos esticadas até 0 e capacidade (sensibilidade) |

Colunas de corte de (d), todas em fração da capacidade e lidas só até D-1 23:00: `cut_last`
(última hora), `cut_mean_24h`, `cut_mean_7d`, `cut_hot_7d` (parcela das últimas 168 h com corte > 1 % da
capacidade), `cut_d1_hour` e `cut_d7_hour` (corte na mesma hora do relógio em D-1 e D-7) e
`cut_hour_mean7` (média dessa hora em D-7 a D-1).

Não usei a saída do modelo de risco de corte (`curtailment_risk`) como coluna: o walk-forward dele só
existe a partir de 2025-01, então as linhas de treino anteriores ficariam sem a coluna. Usei as colunas
de entrada dele (estado do corte e calendário), que existem para todo o histórico.

### Sem vazamento

O CSV mensal de corte do ONS é reescrito por volta de 12:07 BRT com D-1 completo
(`ons_curtailment.PUBLICATION_LAG_DAYS = 1`). Conferi hoje (2026-10-14): `Last-Modified` do arquivo de
outubro = 15:07 GMT (12:07 BRT) e a última linha é 2026-10-13 23:30; a cópia local baixada em 13/10 às
21:39 terminava em 2026-10-12 23:30, de acordo. É uma amostra de um dia, não um acompanhamento. Por isso
rodei também a defasagem 2 (`d_lag2`), que dá o mesmo ganho. O teste `test_cut_features_ignore_everything_after_the_cutoff`
envenena toda hora posterior ao corte e exige colunas idênticas (para defasagem 1 e 2). O treino
mensal só usa alvos com `target_time <= D-1 23:00` do primeiro dia do mês, igual ao pipeline; o quadro
do possível passa pelo `assert_point_in_time` de `plant_frame`.

## Alvo: geração possível

| métrica | Cacimbas | Malhadinha |
|---|---|---|
| horas com realizado na janela do CSV de corte (2024-02-01 em diante) | 23 664 | 23 664 |
| horas com corte conhecido / sem corte (fim da série, 2026-10-13) | 23 640 / 24 | 23 640 / 24 |
| buracos na grade horária do corte | 0 | 0 |
| horas com corte > 1 % da capacidade | 6 925 (29,3 %) | 5 577 (23,6 %) |
| corte médio / realizado médio (MW) | 5,46 / 33,75 | 1,54 / 9,19 |
| horas com realizado + corte acima da capacidade | 197 (0,8 %) | 3 |
| dessas, acima de 105 % da capacidade (máx. 114,0 MW) | 2 | 0 |
| horas com corte maior que a própria capacidade | 9 | 0 |
| viés da `val_previsao` do ONS contra o realizado / contra o possível (MW) | +2,40 / −3,58 | −0,34 / −2,31 |

Leitura: a soma é por construção, e o limite de capacidade corta 197 horas de Cacimbas (o apurado de
"geração não realizada" às vezes passa do que a usina poderia gerar). A `val_previsao` do ONS fica entre
o realizado e o possível, então o alvo é plausível, mas não há verdade independente do possível. As 24
horas sem corte ficam fora do treino do possível e das tabelas por tipo de hora.

## Resultados contra o REALIZADO

RMSE em MW; skill contra a persistência (mesma hora de D-1); ganho = 1 − RMSE / RMSE(a), IC 95 % por
blocos de dias; pinball em MW sobre os quantis brutos; cobertura do intervalo calibrado (bruta entre
parênteses). Corte = hora com corte > 1 % da capacidade.

| usina | variante | RMSE | skill vs persist. (IC 95 %) | ganho vs (a) (IC 95 %) | pinball q10 / q50 / q90 | cobertura 80 % (bruta) | viés com corte | viés sem corte |
|---|---|---|---|---|---|---|---|---|
| Cacimbas | (a) atual | 19,43 | +0,251 (+0,229; +0,273) | — | 3,19 / 7,58 / 3,29 | 0,803 (0,671) | +4,89 | −3,28 |
| Cacimbas | (b) possível | 21,46 | +0,173 (+0,144; +0,200) | −0,104 (−0,129; −0,081) | 4,76 / 8,26 / 3,28 | 0,803 (0,581) | +16,94 | −0,08 |
| Cacimbas | (c) possível × retenção | 19,77 | +0,238 (+0,212; +0,261) | −0,018 (−0,035; −0,001) | 3,21 / 7,67 / 3,27 | 0,803 (0,679) | +10,53 | −1,98 |
| Cacimbas | (d) atual + corte | 19,06 | +0,266 (+0,244; +0,286) | **+0,019 (+0,009; +0,029)** | 3,10 / 7,44 / 3,30 | 0,803 (0,675) | +4,52 | −3,32 |
| Cacimbas | (d) placebo | 19,28 | +0,257 (+0,235; +0,278) | +0,008 (+0,000; +0,016) | 3,20 / 7,51 / 3,28 | 0,803 (0,667) | +4,75 | −3,49 |
| Cacimbas | (d) defasagem 2 d | 19,10 | +0,264 (+0,242; +0,285) | +0,017 (+0,008; +0,026) | 3,07 / 7,44 / 3,29 | 0,801 (0,680) | +4,57 | −3,52 |
| Cacimbas | (c) caudas aos limites | 19,79 | +0,238 (+0,212; +0,260) | −0,018 (−0,035; −0,001) | 3,08 / 7,67 / 3,28 | 0,802 (0,703) | +10,52 | −2,48 |
| Malhadinha | (a) atual | 5,67 | +0,190 (+0,163; +0,214) | — | 1,00 / 2,23 / 0,90 | 0,804 (0,608) | +3,13 | −0,94 |
| Malhadinha | (b) possível | 6,51 | +0,070 (+0,034; +0,103) | −0,148 (−0,177; −0,123) | 1,61 / 2,54 / 0,92 | 0,802 (0,533) | +6,38 | +0,23 |
| Malhadinha | (c) possível × retenção | 6,10 | +0,129 (+0,095; +0,157) | −0,076 (−0,101; −0,053) | 0,97 / 2,40 / 0,92 | 0,802 (0,623) | +5,15 | −0,28 |
| Malhadinha | (d) atual + corte | 5,52 | +0,212 (+0,186; +0,236) | **+0,027 (+0,015; +0,038)** | 0,96 / 2,15 / 0,90 | 0,802 (0,605) | +2,73 | −0,77 |
| Malhadinha | (d) placebo | 5,67 | +0,190 (+0,163; +0,214) | +0,000 (−0,008; +0,008) | 1,00 / 2,23 / 0,91 | 0,803 (0,604) | +3,13 | −0,93 |
| Malhadinha | (d) defasagem 2 d | 5,52 | +0,212 (+0,185; +0,236) | +0,027 (+0,015; +0,039) | 0,97 / 2,14 / 0,90 | 0,805 (0,616) | +2,59 | −0,79 |
| Malhadinha | (c) caudas aos limites | 6,09 | +0,130 (+0,096; +0,158) | −0,075 (−0,100; −0,052) | 0,91 / 2,40 / 0,92 | 0,803 (0,649) | +5,14 | −0,41 |

RMSE por tipo de hora (MW; n entre parênteses):

| usina | variante | com corte | sem corte |
|---|---|---|---|
| Cacimbas | (a) atual | 19,43 (5 363) | 19,44 (10 213) |
| Cacimbas | (b) possível | 26,17 | 18,53 |
| Cacimbas | (c) possível × retenção | 21,75 | 18,67 |
| Cacimbas | (d) atual + corte | 18,78 | 19,21 |
| Malhadinha | (a) atual | 5,85 (5 046) | 5,59 (10 530) |
| Malhadinha | (b) possível | 8,45 | 5,34 |
| Malhadinha | (c) possível × retenção | 7,44 | 5,35 |
| Malhadinha | (d) atual + corte | 5,52 | 5,52 |

### (b) contra o POSSÍVEL (alvo = realizado + corte, 15 576 horas com corte conhecido)

| usina | modelo | RMSE | pinball q10 / q50 / q90 | cobertura 80 % |
|---|---|---|---|---|
| Cacimbas | (b) possível (calibrado no possível) | 17,33 | 2,87 / 6,76 / 3,03 | 0,803 |
| Cacimbas | (a) atual, usado como previsão do possível | 20,80 | 3,17 / 8,08 / 3,82 | — |
| Malhadinha | (b) possível (calibrado no possível) | 4,93 | 0,90 / 1,93 / 0,78 | 0,800 |
| Malhadinha | (a) atual, usado como previsão do possível | 5,84 | 0,96 / 2,30 / 1,06 | — |

### Robustez: ganho de RMSE vs (a) por ano do dia de emissão

| usina | ano | (b) | (c) | (d) |
|---|---|---|---|---|
| Cacimbas | 2025 | −0,120 (−0,151; −0,091) | −0,031 (−0,054; −0,009) | +0,025 (+0,012; +0,038) |
| Cacimbas | 2026 | −0,077 (−0,112; −0,041) | +0,006 (−0,017; +0,028) | +0,010 (−0,005; +0,025) |
| Malhadinha | 2025 | −0,209 (−0,241; −0,178) | −0,126 (−0,157; −0,099) | +0,040 (+0,024; +0,054) |
| Malhadinha | 2026 | −0,029 (−0,066; +0,009) | +0,022 (−0,008; +0,053) | +0,003 (−0,012; +0,020) |

Ganho de (d) sobre o placebo: Cacimbas +0,011 (+0,001; +0,021), Malhadinha +0,026 (+0,015; +0,038).

### Critério declarado

| variante | IC > 0 nas duas | cobertura 0,75–0,85 nas duas | bate o placebo | promover |
|---|---|---|---|---|
| (b) possível | não | sim | — | **não** |
| (c) possível × retenção | não | sim | — | **não** |
| (d) atual + corte | sim | sim | sim | **sim (pelo critério)** |

## Leitura

1. **O possível é previsível, o corte não.** Sem corte, (b) e (c) erram menos que (a) nas horas sem
   corte (Cacimbas 18,5 e 18,7 contra 19,4 MW) e o viés dessas horas some (−0,08 e −1,98 contra −3,28 MW).
   É o efeito que o `ons_compare.md` apontou. Só que quando há corte o erro explode (26,2 e 21,8 contra
   19,4 MW), porque a retenção prevista não sabe quando o corte acontece. Hora com corte pesa 1/3 do
   teste e o erro é quadrático.
2. **Combinar não resolve.** (c) corrige o viés sem corte à custa de elevar o viés com corte (+10,5 contra
   +4,9 MW em Cacimbas). A forma da cauda do Monte Carlo não mudou nada (19,77 contra 19,79 MW).
3. **(d) ganha pouco onde dói:** o RMSE cai mais nas horas com corte (Cacimbas 19,43 para 18,78 MW;
   Malhadinha 5,85 para 5,52 MW) do que nas sem corte; o viés sem corte não melhora (−3,32 contra −3,28
   MW). O estado do corte ajuda a saber *em que regime* o dia está, não a corrigir o nível.
4. **A defasagem não importa:** (d) com o corte de D-2 dá o mesmo ganho (+1,7 % e +2,7 %). O sinal está
   no regime de vários dias, não no corte de ontem.
5. **Cautela:** efeito de 2 % de RMSE; em 2026 o IC cobre 0 nas duas usinas; em Cacimbas o placebo ganha
   +0,8 %, ou seja, parte do ganho aparente é variação do modelo ao receber colunas extras; nada foi
   corrigido por comparações múltiplas (3 variantes × 2 usinas, IC de 95 % cada). O resultado de
   `curtailment_d1.py` (NE agregado, não promovido porque o placebo reproduzia o ganho) vai na mesma
   direção de cautela.

## Plano de integração (não executado; para o Tier 1 decidir depois da frente multi-NWP)

Sugestão: **(d) com `lag_days=2`**, como desafiante em sombra primeiro.

1. **Dado.** Novo cache horário de corte por usina, `data/operational/plants/cut_hourly_<id>.parquet`
   (`timestamp`, `cut_mw`), no mesmo molde de `curtailment_daily_<id>.parquet` (upsert, histórico mantido,
   versionável porque o CI não tem `data/raw`). Função: `load_cut_hourly(plant, root)` do experimento
   (usa `ons_curtailment.load_plant_halfhourly`, soma `cut_*`, média das duas meias horas). Atualizada
   pelo mesmo passo que baixa o CSV de corte antes de `forecast_plants.py`.
2. **Colunas.** Mover `cut_state_features` e `calendar_features` para `src/data/` (por exemplo
   `cut_features.py`, para não mexer em `operational.py`). Colunas novas, 13: `cut_last`,
   `cut_mean_24h`, `cut_mean_7d`, `cut_hot_7d`, `cut_d1_hour`, `cut_d7_hour`, `cut_hour_mean7`, `is_sat`,
   `is_sun`, `hol_eve`, `hol_after`, `hol_bridge`, `hol_uf`. Nenhuma está em `SCALED_FEATURES` (já são
   fração da capacidade).
3. **Quadro.** `plants_d1.plant_frame(..., cut=None)`: com `cut`, junta as colunas por
   `(issue_date, hour)` e as acrescenta à lista devolvida (`[*BASE_FEATURES, *nwp, *CUT, *CAL]`).
   Acrescentar ao `prov` uma coluna por `cut_*` com o carimbo da hora mais nova lida (fica
   `<= D-1 23:00`, ou D-2 23:00 com defasagem 2); `assert_point_in_time` já trata toda coluna que não
   começa com `nwp_` como observação e passa a fechar o portão para o corte sem mudança.
4. **Emissão.** `forecast_plants.issue_plant` (hoje chama `plant_frame` nas linhas 136 e 153) passa
   o mesmo `cut`; o modelo guarda `features` no artefato, então treino e emissão precisam montar as
   mesmas colunas. `plants_d1.stage_refit` e o `<id>_gfs.json.gz` de reserva precisam do mesmo `cut`.
   Registrar `meta["model"]` com a variante e bumpar o `model_sha256` que o log já guarda.
5. **Calibração.** Regenerar `calib_seed_<id>.parquet` (`stage_evaluate`) com o novo conjunto de colunas:
   a semente do calibrador conforme precisa dos resíduos do modelo novo, não do atual.
6. **Placar justo.** Não reescrever `data/forecasts/**`. Primeiro, desafiante em sombra: gravar q10/q50/q90
   de (d) em um diretório novo (por exemplo `data/forecasts/plants_shadow/D+1_<D>.parquet`), mesma hora de
   emissão e mesmo calibrador, e comparar com o log travado de produção com o mesmo critério (ganho de
   RMSE com IC por blocos de dias, ao menos 60 dias, cobertura 0,75 a 0,85). Só então trocar o modelo
   oficial numa data de corte registrada; o log já tem `model_sha256`, então `score_realized`/`ons_compare`
   podem separar os dias antes e depois, e o placar ao vivo mostra as duas séries em vez de misturá-las.
7. **Antes de tudo:** refazer este experimento sobre o quadro de produção multi-NWP (`plant_frame(...,
   extra_nwp=...)`); um NWP melhor pode absorver parte do ganho (ou não). O script chama `plant_frame`
   sem `extra_nwp`, então a troca é de uma linha em `run_plant`.
8. **Testes a portar:** o envenenamento de `cut_state_features` (já em
   `tests/scripts/test_potential_target.py`), `assert_point_in_time` com as colunas `cut_*` e a igualdade
   das colunas comuns do quadro com e sem `cut`.

## Como rodar

```
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/potential_target.py [--plant ID] [--recompute]
PYTHONPATH=src:scripts .venv/bin/python -m pytest tests/scripts/test_potential_target.py --no-cov
```

Lê `data/raw/ons_curtailment/` e os caches de NWP e ONS; escreve apenas em `data/processed/`
(`potential_target_<usina>_*.parquet`, `potential_target_tables.md`, `potential_target_results.json`).
Frio, cerca de 11 min por usina (os walk-forwards dominam); com cache, cerca de 50 s.

## Limites

- Backtest numa só janela (2025-01 a 2026-10), não holdout; o placar ao vivo ainda não tem dias.
- Só GFS; a produção hoje é multi-NWP.
- O possível é construído com o corte apurado pelo ONS, que passa da capacidade em 0,8 % das horas de
  Cacimbas; foi cortado, não corrigido.
- No (c) os erros do possível e da retenção são sorteados como independentes; a calibração conforme
  absorve a diferença na cobertura, mas não na nitidez.
- Primeira versão do (c): as caudas iam até 0 e capacidade. Um teste do caso degenerado (retenção = 1) mostrou
  que isso deslocava a mediana; troquei para cauda plana (o `c_bounds` fica como sensibilidade). Eu já
  tinha visto o resultado de Malhadinha antes dessa troca (−0,075 contra −0,076 depois); a conclusão
  de (c) não depende dela.

## Refeito sobre o quadro multi-NWP (produção desde 2026-10-14)

Pedido do Tier 1: refazer só (a), (d), (d) com defasagem 2 e o placebo sobre o quadro de produção,
`plant_frame(..., extra_nwp=...)` com GFS + ECMWF IFS 0,25° + ICON global, com o mesmo critério declarado
antes (ganho de RMSE sobre (a) com IC 95 % > 0 nas duas usinas, cobertura 0,75 a 0,85, e ganho sobre o
placebo com IC > 0; a regra do placebo vale também para a defasagem 2). Nada foi ajustado: mesmos
parâmetros, colunas de corte e placebo (semente 0). As linhas com lacuna de arquivo de NWP saem como na
produção (`plants_d1.complete_rows`, 289 linhas), então 647 dias e 15 438 horas por usina. (a) reproduz o
`multi_nwp.md`: RMSE 18,46 e 5,23 MW, skill 0,289 e 0,252, cobertura 0,800 e 0,801. Comando:
`PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/potential_target.py --multi-nwp`
(cerca de 3,5 min por usina; refatorei a montagem das variantes de (d) em `cut_variant_frames`, e o
rerun do teste GFS-only a partir do cache dá tabelas idênticas às de antes).

| usina | variante | RMSE (MW) | skill vs persist. (IC 95 %) | ganho vs (a) (IC 95 %) | pinball q10 / q50 / q90 | cobertura 80 % | viés com / sem corte (MW) |
|---|---|---|---|---|---|---|---|
| Cacimbas | (a) produção GFS+IFS+ICON | 18,46 | +0,289 (+0,264; +0,311) | — | 3,03 / 7,20 / 3,12 | 0,800 | +5,21 / −2,99 |
| Cacimbas | (d) + corte | 18,13 | +0,302 (+0,278; +0,322) | **+0,018 (+0,008; +0,029)** | 2,93 / 7,04 / 3,12 | 0,802 | +4,05 / −3,55 |
| Cacimbas | (d) placebo | 18,41 | +0,291 (+0,267; +0,312) | +0,003 (−0,004; +0,010) | 3,04 / 7,16 / 3,13 | 0,802 | +5,29 / −3,17 |
| Cacimbas | (d) defasagem 2 d | 18,19 | +0,300 (+0,275; +0,322) | +0,015 (+0,006; +0,025) | 2,95 / 7,07 / 3,17 | 0,802 | +4,47 / −3,52 |
| Malhadinha | (a) produção GFS+IFS+ICON | 5,23 | +0,252 (+0,224; +0,277) | — | 0,92 / 2,05 / 0,84 | 0,801 | +2,96 / −0,91 |
| Malhadinha | (d) + corte | 5,15 | +0,265 (+0,239; +0,290) | **+0,017 (+0,005; +0,029)** | 0,86 / 1,99 / 0,85 | 0,804 | +2,44 / −0,90 |
| Malhadinha | (d) placebo | 5,24 | +0,252 (+0,224; +0,276) | −0,001 (−0,007; +0,006) | 0,91 / 2,05 / 0,85 | 0,802 | +3,04 / −0,87 |
| Malhadinha | (d) defasagem 2 d | 5,19 | +0,258 (+0,230; +0,284) | +0,008 (−0,004; +0,021) | 0,87 / 2,01 / 0,84 | 0,802 | +2,52 / −0,91 |

Ganho de RMSE sobre (a) por ano do dia de emissão:

| usina | ano | (d) | placebo | (d) defasagem 2 |
|---|---|---|---|---|
| Cacimbas | 2025 | +0,021 (+0,006; +0,035) | +0,004 (−0,005; +0,014) | +0,015 (+0,002; +0,028) |
| Cacimbas | 2026 | +0,014 (+0,003; +0,026) | +0,001 (−0,009; +0,010) | +0,014 (+0,003; +0,026) |
| Malhadinha | 2025 | +0,027 (+0,008; +0,043) | −0,003 (−0,013; +0,006) | +0,017 (−0,000; +0,037) |
| Malhadinha | 2026 | −0,001 (−0,015; +0,013) | +0,004 (−0,004; +0,012) | −0,009 (−0,022; +0,003) |

Ganho sobre o placebo: (d) Cacimbas +0,015 (+0,005; +0,026), Malhadinha +0,018 (+0,005; +0,030); (d)
defasagem 2 Cacimbas +0,012 (+0,002; +0,022), Malhadinha +0,009 (−0,003; +0,023).

| variante | IC > 0 nas duas | cobertura 0,75–0,85 | bate o placebo | promover |
|---|---|---|---|---|
| (d) + corte | sim | sim | sim | **sim** |
| (d) defasagem 2 d | não (Malhadinha) | sim | não (Malhadinha) | **não** |

### Veredito multi-NWP

- **(d) com defasagem 1 passa o critério declarado no quadro de produção:** +1,8 % (IC +0,8 a +2,9) em
  Cacimbas e +1,7 % (+0,5 a +2,9) em Malhadinha, cobertura 0,802 e 0,804, e o placebo agora não ganha nada
  (+0,3 % e −0,1 %), melhor que no teste GFS-only. O ganho absoluto é 0,33 MW e 0,08 MW.
- **A defasagem 2 deixa de valer:** não passa em Malhadinha (+0,8 %, IC −0,4 a +2,1). A recomendação
  anterior de usar `lag_days=2` fica retirada; o desafiante é (d) com defasagem 1, que depende do arquivo
  de corte das 12:07 BRT (conferido em um dia só).
- **Divisão por ano:** em Cacimbas o ganho aparece nos dois anos (2025 +2,1 %, 2026 +1,4 %, os dois com IC
  acima de 0). Em Malhadinha o ganho é todo de 2025 (+2,7 %); em 2026 é −0,1 % (IC −1,5 a +1,3). Há um
  contra-sinal para a usina menor: ela passa no critério pelos dados de 2025.
- Efeito pequeno (menos de 2 % de RMSE), mesma janela de todas as escolhas, sem holdout, sem correção
  de comparações múltiplas. Por isso a recomendação é desafiante em sombra, não troca.

### Plano de integração como desafiante em sombra (confirmado, com a correção da defasagem)

Escolha: **(d) com `lag_days=1`**, sobre o modelo de produção (GFS + IFS + ICON).

1. `src/data/cut_features.py` (novo): `cut_state_features(cut, capacity, issue_dates, lag_days=1)`,
   `calendar_features(target_time, uf)`, `CUT_COLS`, `CAL_COLS` (13 colunas), `load_cut_hourly`.
2. Cache `data/operational/plants/cut_hourly_<id>.parquet`, atualizado (upsert) no mesmo passo que baixa o
   CSV de corte, antes de `forecast_plants.py`.
3. `plants_d1.plant_frame(..., cut=None)`: junta as colunas e as devolve na lista de features; `prov`
   recebe uma coluna por `cut_*` com o carimbo da hora mais nova lida (`assert_point_in_time` já cobre).
4. `plants_d1.stage_refit`: segundo artefato `<id>_cut.json.gz` (mesmo quadro de produção + as 13 colunas);
   `stage_evaluate` gera a semente de calibração própria `calib_seed_<id>_cut.parquet` e o backtest em
   cache `plant_<id>_b_mnwp_cut`.
5. `forecast_plants.issue_plant`: depois de emitir a produção, se o cache de corte tem D-1 23:00, emite o
   desafiante e grava `data/forecasts/plants_shadow/D+1_<D>.parquet` (colunas do log de produção mais
   `model_sha256` do artefato `_cut`). Se o corte de D-1 não saiu, pula o dia do desafiante (não usa
   defasagem 2). O log travado de produção não muda de formato nem é reescrito.
6. Placar: `score_realized.py`/`ons_compare.py` ganham a leitura de `plants_shadow/` e comparam com o log
   de produção nos mesmos dias, com o mesmo critério (ganho de RMSE com IC por blocos de dias, cobertura
   0,75 a 0,85). Promover só com pelo menos 60 dias emitidos, IC acima de 0 nas duas usinas e o
   ganho de 2026 não negativo em Malhadinha. A troca do modelo oficial vira uma data de corte registrada
   (o `model_sha256` separa os períodos), sem reescrever o histórico.
7. Testes: envenenamento de `cut_state_features` (já existe), gate de `plant_frame` com `cut`, igualdade
   das colunas comuns com e sem `cut`, desafiante não grava se o corte de D-1 falta.

**Esforço estimado:** cerca de 2,5 a 3 dias de desenvolvimento (dado e módulo 0,5 d; `plant_frame`, gate e
testes 0,5 d; refit, backtest e semente do desafiante 0,5 d; emissão em sombra e fallback 0,5 d; leitura no
placar e relatório 0,5 a 1 d), mais pelo menos 60 dias de calendário de operação em sombra antes de decidir.
O risco principal é a janela de 12:07 a 13:00: um dia de arquivo atrasado só custa um dia do desafiante.
