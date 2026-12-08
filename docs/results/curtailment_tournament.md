# Torneio de previsões cientes do corte contra a produção multi-NWP

Experimento: `scripts/experiments/curtailment_tournament.py` (testes em
`tests/scripts/test_curtailment_tournament.py`). Por usina eólica (Cacimbas 86,1 MW e Malhadinha 1
23,1 MW, CE), quadro de produção GFS + ECMWF IFS + ICON, emissão em D 13:00 BRT, alvo D+1 00 a 23 h,
observações (geração e corte) só até D-1 23:00, LightGBM quantílico com refit mensal e
`models.d1._PARAMS` sem ajuste, calibrador de produção (`mondrian_median_aci`), pontuado de
2025-01-01 até o último dia com dado. Timestamps UTC-3. Nenhum hiperparâmetro foi ajustado.

## Competidores (fixos)

| id | modelo |
|---|---|
| A | produção multi-NWP (referência) |
| D | A + 13 colunas de estado do corte e calendário, defasagem 1 (vencedor do torneio anterior, `potential_target.md`) |
| E | hurdle/mistura: quantis do **possível** (como a variante b: realizado + corte, 9 quantis) × retenção em duas partes. P(corte > 1 % da capacidade) por classificador LightGBM (colunas: calendário, estado do corte, NWP) e retenção condicional ao corte (quantis ponderados pelo possível, só horas cortadas). Retenção = 1 exatamente quando não há corte. Monte Carlo com a mesma semente e o mesmo hipercubo latino de `potential_target.mc_product` (1000 sorteios): o quantil da mistura usa o mesmo uniforme `u2`, `R = F_cond⁻¹(u2 / p)` se `u2 < p`, senão `R = 1`. Difere de (c) pela massa pontual em retenção 1 em vez de retenção contínua independente. q10/q50/q90 do produto calibrados como os demais |
| F | stacking: D + a q50 walk-forward fora da amostra do modelo do possível (de E) como coluna de entrada. A coluna do mês M vem de um modelo treinado só com alvos até D-1 23:00 do primeiro dia de M, ou seja, só meses anteriores |
| placebo | as colunas novas com os dias embaralhados (`shuffle_days`, semente 0). Em D: as 13 colunas. Em F: as 13 colunas e a q50 do possível. Em E: as colunas de estado e calendário do classificador e da retenção (o modelo do possível e todos os rótulos ficam reais). Calculado para os três desafiantes |

## Critério de promoção (declarado antes de qualquer execução; não foi alterado)

Desafiantes: D, E e F (3), então o nível dos intervalos do portão 1 é 1 − 0,05/3 = 98,33 %
(Bonferroni). Bootstrap por blocos de dias de emissão, 1000 sorteios, mesma semente do restante do projeto.
Cada portão vale **nas duas usinas**; um desafiante só é promovido se passar nos cinco.

1. **Ganho de RMSE sobre A** com IC por bootstrap a 98,33 % inteiro acima de 0.
2. **Ganho pontual de RMSE sobre A > 0 em 2025 e em 2026**, separadamente (ano do dia de emissão).
3. **Cobertura do intervalo calibrado de 80 % entre 0,75 e 0,85.**
4. **Pinball médio (média de q10, q50 e q90, quantis brutos) não pior que o de A.**
5. **Ganho sobre o próprio placebo** com IC 95 % acima de 0. A brief pedia isso para E e F; apliquei
   também a D (mais rigoroso, é a regra do torneio anterior).

Entre os que passarem, vence o maior ganho médio de RMSE sobre A nas duas usinas. Se nenhum passar, o
veredito é **manter a produção**, e isso é um resultado válido.

Métricas secundárias (não são portão): RMSE nas horas com e sem corte, e contra o `val_previsao` do ONS
nas horas sem corte, no recorte de `ons_compare.md` (dias completos com todos os métodos, corte do
cache do ONS, sem corte = corte conhecido e <= 1 % da capacidade).

**A janela não é holdout.** As escolhas anteriores (as variantes b, c, d, a defasagem 2, a troca para o
multi-NWP) já viram exatamente estes mesmos dados de 2025-2026; os desafiantes novos (E, F) foram
desenhados depois de ler esses resultados. Um ganho aqui é evidência de que vale rodar em sombra, não prova.

Reprodução da referência: A deve repetir o RMSE do relatório anterior (Cacimbas 18,46 MW e Malhadinha
5,23 MW, `potential_target.md`) com diferença abaixo de 0,5 %.

## Veredito

**Nenhum desafiante passa. Manter a produção.** 648 dias de emissão e 15 462 horas por usina (2025-01-01
a 2026-10-13; um dia a mais que `potential_target.md`, que tinha 647 dias).

- **A reproduz o relatório anterior**: RMSE 18,459 MW em Cacimbas (referência 18,46, −0,01 %) e 5,232 MW
  em Malhadinha (referência 5,23, +0,03 %). D reproduz o ganho antigo (+1,8 % e +1,7 %).
- **D (o vencedor anterior) é o melhor dos três e quase passa**, mas falha o portão 2 em Malhadinha:
  em 2026 o ganho é −0,2 % (em 2025, +2,7 %). Nas outras quatro checagens passa nas duas usinas, incluindo
  o IC de 98,33 %: o piso é +0,6 % em Cacimbas e +0,2 % em Malhadinha, ou seja, a margem em Malhadinha é
  de 0,2 ponto percentual.
- **E (hurdle) não ganha**: +1,1 % em Cacimbas (IC 98,33 % −0,5 a +2,6) e −0,8 % em Malhadinha. Falha o
  portão 1 nas duas usinas e o 2 em Malhadinha.
- **F (stacking) não acrescenta nada a D**: Cacimbas idêntico (−0,01 % de F contra D), Malhadinha pior
  (−0,7 %, IC −1,3 a −0,0). Falha o portão 1 e o 5 em Malhadinha (IC do ganho sobre o placebo cobre 0).
- Nenhum vencedor, então não há seção de plano de sombra nova. Os números não derrubam a recomendação
  anterior de rodar D (defasagem 1) apenas como desafiante em sombra, mas também não a promovem; a decisão
  é do Tier 1.

## Resultados

Janela de pontuação: emissões de 2025-01-01 a 2026-10-13. RMSE em MW contra o realizado; ganho = 1 − RMSE
/ RMSE(A); pinball sobre os quantis brutos; cobertura do intervalo calibrado de 80 %. Corte = hora com
corte > 1 % da capacidade. IC por bootstrap em blocos de dias de emissão, 1000 sorteios (95 % e 98,33 %).

### Resultados por usina (contra o REALIZADO)

| usina | variante | RMSE (MW) | ganho vs A, IC 95 % | ganho vs A, IC 98,33 % | ganho 2025 | ganho 2026 | cobertura 80 % | pinball q10 / q50 / q90 (média) | viés com / sem corte |
|---|---|---|---|---|---|---|---|---|---|
| cacimbas | A produção | 18,46 | — | — | — | — | 0,800 | 3,03 / 7,20 / 3,12 (4,450) | 5,21 / -2,99 |
| cacimbas | D produção + corte | 18,12 | +0,018 (+0,008; +0,029) | +0,018 (+0,006; +0,032) | +0,021 | +0,014 | 0,802 | 2,93 / 7,04 / 3,12 (4,363) | 4,05 / -3,55 |
| cacimbas | E hurdle | 18,26 | +0,011 (-0,003; +0,024) | +0,011 (-0,005; +0,026) | +0,015 | +0,003 | 0,803 | 3,09 / 7,10 / 3,08 (4,421) | 3,70 / -2,13 |
| cacimbas | F stacking | 18,12 | +0,018 (+0,008; +0,029) | +0,018 (+0,004; +0,032) | +0,016 | +0,022 | 0,802 | 2,95 / 7,02 / 3,13 (4,369) | 4,58 / -3,12 |
| cacimbas | D placebo | 18,41 | +0,002 (-0,005; +0,010) | +0,002 (-0,006; +0,011) | +0,004 | -0,001 | 0,799 | 3,01 / 7,18 / 3,16 (4,452) | 5,14 / -3,21 |
| cacimbas | E placebo | 18,84 | -0,021 (-0,033; -0,009) | -0,021 (-0,036; -0,006) | -0,013 | -0,035 | 0,800 | 3,32 / 7,32 / 3,10 (4,582) | 5,92 / -2,09 |
| cacimbas | F placebo | 18,55 | -0,005 (-0,013; +0,003) | -0,005 (-0,015; +0,004) | -0,002 | -0,010 | 0,799 | 3,03 / 7,23 / 3,16 (4,475) | 5,10 / -3,37 |
| malhadinha | A produção | 5,23 | — | — | — | — | 0,801 | 0,92 / 2,04 / 0,84 (1,268) | 2,96 / -0,92 |
| malhadinha | D produção + corte | 5,15 | +0,017 (+0,005; +0,029) | +0,017 (+0,002; +0,032) | +0,027 | -0,002 | 0,804 | 0,86 / 1,99 / 0,85 (1,233) | 2,44 / -0,90 |
| malhadinha | E hurdle | 5,27 | -0,008 (-0,022; +0,006) | -0,008 (-0,025; +0,009) | -0,017 | +0,011 | 0,801 | 0,93 / 2,02 / 0,84 (1,261) | 2,44 / -0,57 |
| malhadinha | F stacking | 5,18 | +0,010 (-0,004; +0,022) | +0,010 (-0,006; +0,026) | +0,014 | +0,002 | 0,802 | 0,88 / 2,00 / 0,84 (1,239) | 2,47 / -0,74 |
| malhadinha | D placebo | 5,24 | -0,002 (-0,011; +0,006) | -0,002 (-0,013; +0,008) | -0,007 | +0,007 | 0,803 | 0,91 / 2,04 / 0,85 (1,268) | 2,90 / -0,90 |
| malhadinha | E placebo | 5,46 | -0,043 (-0,056; -0,030) | -0,043 (-0,058; -0,027) | -0,061 | -0,008 | 0,801 | 1,05 / 2,11 / 0,84 (1,335) | 3,86 / -0,46 |
| malhadinha | F placebo | 5,24 | -0,001 (-0,009; +0,006) | -0,001 (-0,011; +0,008) | -0,009 | +0,012 | 0,803 | 0,91 / 2,04 / 0,85 (1,267) | 2,92 / -0,92 |

### Ganho de cada desafiante sobre o próprio placebo (IC 95 %)

| usina | D | E | F | E vs D | F vs D |
|---|---|---|---|---|---|
| cacimbas | +0,016 (+0,005; +0,027) | +0,031 (+0,017; +0,043) | +0,023 (+0,012; +0,034) | -0,008 (-0,020; +0,005) | -0,000 (-0,006; +0,005) |
| malhadinha | +0,019 (+0,007; +0,032) | +0,034 (+0,021; +0,046) | +0,011 (-0,003; +0,025) | -0,025 (-0,042; -0,008) | -0,007 (-0,013; -0,000) |

### Ganho por ano do dia de emissão (IC 95 %)

| usina | ano | D | E | F |
|---|---|---|---|---|
| cacimbas | 2025 | +0,021 (+0,006; +0,035) | +0,015 (-0,004; +0,032) | +0,016 (+0,002; +0,031) |
| cacimbas | 2026 | +0,014 (+0,003; +0,025) | +0,003 (-0,013; +0,019) | +0,022 (+0,009; +0,034) |
| malhadinha | 2025 | +0,027 (+0,008; +0,043) | -0,017 (-0,034; -0,001) | +0,014 (-0,006; +0,035) |
| malhadinha | 2026 | -0,002 (-0,017; +0,012) | +0,011 (-0,015; +0,034) | +0,002 (-0,012; +0,015) |

### RMSE por tipo de hora (MW; corte = > 1 % da capacidade)

| usina | variante | com corte (n) | sem corte (n) |
|---|---|---|---|
| cacimbas | A produção | 18,80 (5290) | 18,28 (10124) |
| cacimbas | D produção + corte | 17,87 (5290) | 18,27 (10124) |
| cacimbas | E hurdle | 18,90 (5290) | 17,93 (10124) |
| cacimbas | F stacking | 18,24 (5290) | 18,08 (10124) |
| cacimbas | D placebo | 18,91 (5290) | 18,16 (10124) |
| cacimbas | E placebo | 20,29 (5290) | 18,05 (10124) |
| cacimbas | F placebo | 18,99 (5290) | 18,33 (10124) |
| malhadinha | A produção | 5,47 (4970) | 5,12 (10444) |
| malhadinha | D produção + corte | 5,16 (4970) | 5,14 (10444) |
| malhadinha | E hurdle | 5,63 (4970) | 5,09 (10444) |
| malhadinha | F stacking | 5,15 (4970) | 5,20 (10444) |
| malhadinha | D placebo | 5,41 (4970) | 5,17 (10444) |
| malhadinha | E placebo | 6,28 (4970) | 5,03 (10444) |
| malhadinha | F placebo | 5,46 (4970) | 5,14 (10444) |

### Contra o `val_previsao` do ONS (recorte `ons_compare.md`)

Dias completos com todos os métodos; skill = 1 − RMSE nossa / RMSE ONS, IC 95 % por blocos de dias. 'Sem corte' = corte conhecido e <= 1 % da capacidade (corte do cache do ONS).

| usina | recorte | dias / horas | RMSE ONS | skill A | skill D | skill E | skill F |
|---|---|---|---|---|---|---|---|
| cacimbas | todas | 638 / 15312 | 19,71 | +0,064 (+0,044; +0,083) | +0,080 (+0,060; +0,099) | +0,073 (+0,052; +0,097) | +0,080 (+0,060; +0,099) |
| cacimbas | sem_corte | 636 / 10075 | 17,86 | -0,023 (-0,046; -0,001) | -0,023 (-0,048; +0,002) | -0,004 (-0,027; +0,018) | -0,012 (-0,037; +0,012) |
| malhadinha | todas | 638 / 15312 | 5,77 | +0,095 (+0,073; +0,118) | +0,109 (+0,085; +0,134) | +0,088 (+0,064; +0,114) | +0,102 (+0,077; +0,128) |
| malhadinha | sem_corte | 636 / 10390 | 5,80 | +0,118 (+0,091; +0,145) | +0,114 (+0,087; +0,143) | +0,122 (+0,094; +0,150) | +0,104 (+0,076; +0,133) |

### Portões

| desafiante | 1 IC 98,33 % > 0 (C / M) | 2 ganho 2025 e 2026 > 0 (C / M) | 3 cobertura 0,75–0,85 (C / M) | 4 pinball <= A (C / M) | 5 vence o placebo, IC 95 % (C / M) | ganho médio | promove |
|---|---|---|---|---|---|---|---|
| D produção + corte | sim / sim | sim / não | sim / sim | sim / sim | sim / sim | +0,0174 | **não** |
| E hurdle | não / não | sim / não | sim / sim | sim / sim | sim / sim | +0,0014 | **não** |
| F stacking | sim / não | sim / sim | sim / sim | sim / sim | sim / não | +0,0140 | **não** |

Vencedor: **nenhum (manter a produção)**


## Leitura

1. **O hurdle acerta o regime e erra o nível dentro do corte.** Nas horas sem corte E é o melhor de todos
   (Cacimbas 17,93 contra 18,28 MW de A; Malhadinha 5,09 contra 5,12) e o viés sem corte cai de −2,99
   para −2,13 MW em Cacimbas, que é o efeito que `ons_compare.md` apontou. Nas horas com corte ele piora
   (Cacimbas 18,90 contra 18,80; Malhadinha 5,63 contra 5,47), e como essas horas pesam 1/3 do teste o
   saldo é +1,1 % / −0,8 %. Diagnóstico feito depois dos resultados, fora dos portões: o classificador
   discrimina bem (AUC 0,88 em Cacimbas e 0,84 em Malhadinha, contra 0,80 e 0,77 de "o corte da mesma hora
   de ontem") e tem Brier 0,132 / 0,157 contra 0,225 / 0,219 da frequência fixa, mas subestima a
   probabilidade em 2025-26 (média 0,29 contra 0,34 observado em Cacimbas; 0,22 contra 0,32 em Malhadinha),
   porque o corte cresce no tempo e o treino vê um passado com menos corte. A massa pontual em retenção 1
   ajuda em relação a (c) (que, no quadro só GFS de `potential_target.md`, perdia 1,8 % e 7,6 %; quadros
   diferentes, então a comparação é só indicativa), mas não basta.
2. **O placebo de E é o pior de todos** (−2,1 % / −4,3 % contra A): sem o estado do corte o hurdle vira
   pior que a produção. Por isso E ganha 3,1 % / 3,4 % sobre o próprio placebo e ainda assim não ganha de A.
   O estado do corte é informação real; o problema é converter essa informação num ponto, não encontrá-la.
3. **F ≈ D.** A q50 do modelo do possível, fora da amostra, não acrescenta informação além das 13 colunas
   de D: o ganho de F contra D é −0,0 % (Cacimbas) e −0,7 % (Malhadinha). Pela construção, a coluna só
   existe a partir de 2024-10 (início do walk-forward do possível), então F treina com ela em poucos meses
   no começo do teste; é uma limitação do desenho, não foi ajustada.
4. **O placebo de D e de F não ganha** (D +0,2 % / −0,2 %; F −0,5 % / −0,1 %): com o multi-NWP o custo de
   colunas extras ruidosas sumiu. Todos os ganhos sobre o próprio placebo têm IC 95 % acima de 0, exceto F em
   Malhadinha (+1,1 %, IC −0,3 a +2,5).
5. **Contra o ONS nas horas sem corte** (secundário; recorte de `ons_compare.md`, 636 dias): em Cacimbas
   A perde do `val_previsao` por −2,3 % (IC −4,6 a −0,1), D empata (−2,3 %, IC −4,8 a +0,2), F −1,2 % e E
   chega mais perto (−0,4 %, IC −2,7 a +1,8). Em Malhadinha todos ganham do ONS (+10,4 % a +12,2 %), sem
   diferença entre eles. Nenhum IC separa os modelos entre si.
6. **Cautela de sempre.** Efeitos abaixo de 2 % de RMSE, uma só janela que já viu todas as escolhas
   anteriores (a janela não é holdout), três desafiantes e dois recortes anuais por usina; o ganho mais
   firme (D em Cacimbas, +1,8 % com IC de 98,33 % de +0,6 a +3,2) é pequeno, e Malhadinha é a usina que
   segura todos os desafiantes.

## Notas de execução e desvios

- Tempo: 1 368 s a frio (Cacimbas 699 s, Malhadinha 659 s; 22,8 min no total, com a máquina dividida com
  outro processo pesado e carga média de 4 a 5 em 12 núcleos). Com os caches, 47 s.
- O cache fica em `data/processed/curtailment_tournament_*` (parquet e `.key`), como o script anterior
  (que não usa `data/experiments/`); é ignorado pelo git. O JSON de resultados está em
  `docs/results/curtailment_tournament.json`.
- O placebo foi calculado para os três desafiantes (a brief pedia o do melhor entre E e F), e o portão 5
  foi aplicado também a D. Isso só endurece o critério: o resultado não muda se o portão 5 valesse só
  para E e F.
- O pinball do portão 4 é a média simples de q10, q50 e q90 dos quantis brutos, comparada com a de A em
  cada usina, sem tolerância.
- `stage_nwp` do pipeline atualiza o cache de NWP do ano corrente (open-meteo); só arquivos ignorados pelo
  git mudam.
- Os placebos tomam colunas de outros dias, inclusive posteriores, por construção. São controles, não
  modelos implantáveis, e por isso ficam fora dos testes de ponto no tempo.

## Sem vazamento

`tests/scripts/test_curtailment_tournament.py` (23 testes) monta um conjunto sintético de 10 meses e
envenena toda geração, corte e possível posteriores a D-1 23:00 do primeiro dia de um mês (2024-11-01).
Exige previsões brutas **idênticas** (tolerância zero) de A, D, E e F em todos os dias de emissão até esse
dia, e confirma que o teste não é vazio (envenenar seis dias antes do corte muda as previsões). F é coberto
porque a coluna do possível de um mês vem de um modelo treinado só até o corte desse mês: um vazamento ali
mudaria F. Verificado em vermelho e verde: removi o filtro `target_time <= obs_cutoff(month)` do
classificador (falhou `test_predictions_ignore_everything_after_the_cutoff[e]`) e, em outra rodada,
troquei a coluna de F pelo possível realizado da hora alvo (falhou `[f]`); com o código restaurado, os 23
passam. Há também um controle em vermelho permanente (`test_a_hurdle_that_trains_past_the_cutoff_is_caught`).
O teste de `cut_state_features` continua em `test_potential_target.py`.

## Como rodar

```
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/curtailment_tournament.py [--plant ID] [--recompute]
PYTHONPATH=src:scripts .venv/bin/python -m pytest tests/scripts/test_curtailment_tournament.py tests/scripts/test_potential_target.py -q --no-cov
```

## Limites

- Uma só janela (2025-01 a 2026-10), não holdout; o placar ao vivo ainda não tem dias suficientes.
- O possível é realizado + corte do ONS, cortado na capacidade (0,8 % das horas de Cacimbas passam dela).
- Em E os erros do possível e da retenção são sorteados como independentes; a calibração conforme absorve
  a diferença na cobertura, não na nitidez. A probabilidade de corte não é recalibrada.
- F usa a coluna do possível só a partir de 2024-10; antes disso ela é ausente no treino.
