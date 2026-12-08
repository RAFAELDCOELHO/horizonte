# NE contra o ONS em condições iguais: o alvo é a geração potencial (H65)

## Pré-registro

Escrito e congelado em 2026-10-18 **antes** de qualquer número de "nossa q50 mais o corte" contra o `val_previsao`. O que já tinha sido visto antes do congelamento: tudo de `docs/results/ons_compare_ne.md` (H61: nossa q50 contra `val_previsao` e `val_programado` sobre o **realizado**, inclusive a janela "sem corte"), e a estrutura do arquivo de corte (`data/raw/ons_curtailment`, colunas `gen_mw`, `cut_mw`, `potential_mw`, `cut_frac` de `data.sources.ons_curtailment.hourly_curtailment`, NE, de 2024-02 eólica / 2024-04 solar a 2026-10-12 23:00). Nenhuma estatística de erro da nossa q50 mais corte foi vista. A hora e o sha256 do texto desta seção estão em "Processo". Hipótese H65 do `docs/results/hypothesis_ledger.md` (linha entregue ao Tier 1; este estudo não edita o ledger). Tudo vale como evidência de **desenvolvimento** (2025-01-01 a 2026-10-12, já visto por vários estudos; `usable_for_promotion = false`). Não promove nada.

### Pergunta

H61 mostrou que só ganhamos do `val_previsao` porque ele é a geração **potencial** (sem corte) e o realizado do ONS tem corte. Em igualdade de alvo, a nossa q50 de produção do NE, somada ao corte do ONS, erra menos que o `val_previsao`?

### Por que o par de comparações é este (identidade algébrica, declarada antes)

Seja `y` o realizado (`ons_hourly`), `cut` o corte do NE em MW (`cut_mw` do arquivo de corte), `T = y + cut` o **potencial realizado**, `ours` a q50 de produção e `prev` o `val_previsao`. Com `ours_pot = ours + cut`:

- erro de `ours_pot` contra `T` = `(ours + cut) - (y + cut)` = `ours - y`;
- erro de `prev` contra `T` = `prev - y - cut`.

Logo, comparar `ours_pot` e `prev` contra `T` é o mesmo que comparar `ours` e `prev - cut` contra `y`. O que muda em relação a H61 é só tirar o corte de `prev`; o erro da nossa q50 não se altera. O estudo existe para medir esse deslocamento com o protocolo de H61 e dizer se o ganho de H61 sobrevive. **Verificações que o código deve passar:** (i) RMSE de `ours_pot` contra `T` = RMSE de `ours` contra `y` (diferença < 1e-6 MW); (ii) na janela "sem corte" (`cut_frac <= 1 %`) os números reproduzem H61 (`T = y`, `ours_pot = ours`): eólica -0,249 e solar -0,152 de skill de RMSE contra `prev`, dentro de ±0,002.

### Quantidades

- **Dados:** os mesmos de H61, importados de `scripts/experiments/ons_compare_ne.py` (sem editá-lo): `read_days`, `ne_series` com o mapeamento já gerado (`data/processed/ons_compare_ne/mapping.csv`, cache `data/raw/ons_programacao`), `realized`, `backtest_frame`, `complete_days`, `compare`, `windows`, `ne_cut`. Backtest 2025-01-01 a 2026-10-12 23:00, emissão D 13:00 BRT, alvo D+1; só dias com 24 horas e todas as colunas, os mesmos para todos os métodos. Nada de Open-Meteo, nada de rede.
- **Corte:** `cut_mw` horário do NE por tecnologia (`data.sources.ons_curtailment.load_hourly`, meses 2024-02 a 2026-10). Horas sem dado de corte tiram o dia.
- **`ours`** = q50 de produção do `operational_d1_preds_{eol,sol}_b_mnwp.parquet`, coluna `q0.5`. **`prev`** = `val_previsao` somado aos pontos mapeados do NE (H61).
- **Variantes de "nossa" contra o alvo `T`:**
  - `ours_pot` = `ours + cut` (o corte do ONS **realizado**, ex post: dá à nossa ponta a informação do corte de graça, a mesma que `T` usa; **não é implantável**);
  - `ours_pot_lag2` = `ours + cut(h - 48 h)` (o corte da mesma hora do dia de D-1, que já está publicado às 13:00 de D: **implantável**, o corte previsto por persistência);
  - `ours` sem corte (referência descritiva do viés).

### Métricas, janelas e leitura (o protocolo de H61)

- RMSE e MAE horários em MW, viés de cada série contra `T`. **Skill de RMSE** = 1 - RMSE(variante) / RMSE(`prev`), IC 95 % por bootstrap de blocos móveis de **7 dias**, 1000 sorteios, semente 0 (`models.d1.block_bootstrap_skill`); skill de MAE idem (`evaluation.significance.block_bootstrap_skill`). **DM-HLN** bilateral (`evaluation.significance.dm_test_by_day`, lag 7 dias) sobre a diferença diária média dos erros quadráticos. Tudo isto é `compare()` de H61, com `y = T`, `ours = variante`.
- **Família DESCRITIVA de 4 testes**: (eólica, solar) x (`ours_pot` contra `prev`; `ours_pot_lag2` contra `prev`), janela "todo", correção de Holm com m = 4 (`evaluation.significance.holm_adjust`); o valor ajustado é só para leitura, nada é promovido. Os p-valores de `ours` sem corte e das demais janelas ficam **fora** da família.
- **Leitura fixada** (a de H61): "ganhamos" se o limite inferior do IC do skill de RMSE é > 0; "perdemos" se o superior é < 0; "empate" caso contrário. A leitura de cabeçalho é a de **RMSE de `ours_pot` contra `prev`, janela "todo"**, por tecnologia. As demais (lag 2, MAE, 2025, 2026, últimos 90 dias) são descritivas.
- **Janelas:** "todo", 2025, 2026, últimos 90 dias, "sem corte" (`cut_frac <= 1 %`, verificação (ii)) e "com corte" (`cut_frac > 1 %`).
- **Ao vivo:** o arquivo de corte baixado vai até 2026-10-12 23:00; as emissões travadas de 13 a 18/10 não têm corte, e não se baixa nada novo. A seção ao vivo é "não avaliável". 
- **Checagem de escopo:** razão entre a soma do `gen_mw` do arquivo de corte e a do `ne_eol`/`ne_sol` do `ons_hourly` nas horas comuns (se longe de 1, o `cut_mw` é de outro conjunto de usinas e `T` fica enviesado; o valor é reportado, não é critério).

### Limitações declaradas antes do resultado

- **O ONS sabe mais** (PDP ~19:47 BRT de D-1, ~7 h depois da nossa emissão), como em H61. Perder aqui não é perder em igualdade de informação.
- **`ours_pot` usa o corte realizado**: é uma cota de oráculo para a nossa ponta, e é também a base de "potencial realizado". O resultado implantável é `ours_pot_lag2`.
- **Nossa q50 já aprendeu parte do corte** (viés +586 contra +990 MW de `prev` na eólica, H61). Somar o corte a ela é, por isso, uma aproximação do potencial, não um modelo do potencial (esse é o `potential_target.md`, que não ganhou). Por isso a identidade acima: o estudo mede o deslocamento do `prev`, não um novo preditor.
- **`val_previsao` pode não ser exatamente a geração potencial** do arquivo de corte (a origem não é documentada); o escopo de usinas do arquivo de corte pode diferir do do `ons_hourly` e do PDP mapeado (checagem de escopo).
- **Mapeamento inferido e arquivo consolidado** (H61): valem as mesmas ressalvas.
- **Backtest, não prova**; seleção leve a favor do modelo de produção no mesmo período.

### Como rodar

```
PYTHONPATH=src:scripts .venv/bin/python scripts/experiments/ons_potential_ne.py
.venv/bin/python -m pytest -q --no-cov tests/experiments/test_ons_potential_ne.py
```

Saída: `data/processed/ons_potential_ne/results.json` (fora do git). O congelamento é a extração `awk '/^## Pré-registro/{f=1} /^## Resultado/{f=0} f' docs/results/ons_potential_ne.md | shasum -a 256` (da linha "## Pré-registro" até antes de "## Resultado").

## Resultado

Calculado depois do congelamento (ver "Processo"). Todos os números: `data/processed/ons_potential_ne/results.json` (fora do git), gerados por `scripts/experiments/ons_potential_ne.py`. Backtest 2025-01-01 a 2026-10-12, **637 dias** completos por tecnologia, os mesmos dias e horas para todas as séries. Skill = 1 - erro da variante / erro de `prev`, ambos contra `T = y + cut` (positivo = erramos menos), IC 95 % por blocos de 7 dias.

### Verificações pré-registradas

- **(i) Identidade:** |RMSE(`ours_pot` contra `T`) - RMSE(`ours` contra `y`)| = 4,5e-13 MW (eólica) e 0,0 (solar). Passa.
- **(ii) Reprodução de H61: passa na forma direta, falha no texto como foi escrito.** A comparação de H61 sobre `y` nas mesmas horas reproduz exatamente (`reproducao_h61_sobre_y`): todo eólica +0,191 e solar +0,511; sem corte eólica -0,249 e solar -0,152. Mas o pré-registro pedia que `ours_pot` contra `T` na janela "sem corte" desse os mesmos números (±0,002), e isso só vale na eólica (-0,249); na solar dá **-0,142** (desvio de 0,010). Causa: a janela "sem corte" aceita corte até 1 % do potencial, então `T` não é exatamente `y` (o corte médio ali é pequeno, mas não zero), e a solar, com `prev` mais próximo de `T`, é sensível. O texto de (ii) estava impreciso (`T = y` só com corte zero); o resultado não muda de leitura (perdemos nas duas).
- **Escopo:** soma de `gen_mw` do arquivo de corte sobre a soma do `ons_hourly` nas horas comuns: **0,957** (eólica) e **0,969** (solar). O `cut_mw` é de um conjunto de usinas ~3-4 % menor que o do `ons_hourly`; `T` pode subestimar o potencial em ~3-4 % do corte. Reportado, não é critério.

### Tabela principal (janela "todo", 637 dias; alvo `T`)

| | RMSE nossa | RMSE `prev` | skill de RMSE (IC 95 %) | skill de MAE (IC 95 %) | viés vs `T` nossa / `prev` (MW) | DM-HLN p (Holm, m = 4) | dias vencidos | leitura |
|---|---|---|---|---|---|---|---|---|
| Eólica, `ours_pot` (corte ex post) | 2 110 | 3 440 | **+0,387** [+0,332; +0,438] | +0,367 [+0,306; +0,422] | +586 / -1 961 | 1,5e-13 (4,4e-13) | 73,2 % | **ganhamos** |
| Eólica, `ours_pot_lag2` (implantável) | 3 624 | 3 440 | -0,053 [-0,135; +0,019] | -0,059 [-0,145; +0,013] | +569 / -1 961 | 0,18 (0,18) | 48,4 % | empate |
| Solar, `ours_pot` (corte ex post) | 670 | 538 | **-0,244** [-0,308; -0,155] | -0,162 [-0,219; -0,080] | +24 / -216 | 5,2e-10 (1,0e-9) | 35,9 % | **perdemos** |
| Solar, `ours_pot_lag2` (implantável) | 990 | 538 | -0,838 [-0,971; -0,699] | -0,654 [-0,755; -0,536] | +19 / -216 | 1,7e-24 (6,8e-24) | 27,6 % | perdemos |

Médias horárias (MW), eólica: realizado `y` 11 975, corte 2 951, potencial `T` 14 926, nossa `ours` 12 562, `ours_pot` 15 513, `prev` 12 965. Solar: `y` 2 119, corte 730, `T` 2 849, `ours` 2 142, `ours_pot` 2 873, `prev` 2 633. Contra `T`, `ours` sem corte tem skill -0,274 (eólica) e -1,653 (solar): sem somar o corte, a nossa q50 não mede o potencial.

### Janelas (skill de RMSE de `ours_pot` contra `prev`, alvo `T`)

| Janela | Eólica | Solar |
|---|---|---|
| todo (637 d) | +0,387 [+0,332; +0,438] | -0,244 [-0,308; -0,155] |
| 2025 (363 d) | +0,384 [+0,292; +0,461] | -0,338 [-0,440; -0,225] |
| 2026 (274 d) | +0,390 [+0,323; +0,464] | -0,160 [-0,261; -0,049] |
| últimos 90 dias | +0,449 [+0,366; +0,510] | -0,369 [-0,505; -0,199] |
| sem corte (`cut_frac` <= 1 %) | **-0,249** [-0,362; -0,163] (438 d) | **-0,142** [-0,206; -0,068] (637 d) |
| com corte (> 1 %) | **+0,477** [+0,429; +0,524] (604 d) | **-0,260** [-0,334; -0,161] (622 d) |

### O que o número diz

1. **Solar: em igualdade o ONS ganha, com ou sem corte.** `prev` da solar está perto do potencial (viés contra `T` de -216 MW; contra `y`, +514 MW em H61) e `ours_pot` tem, por construção, o erro de `ours` contra `y` (RMSE 670), maior que o de `prev` contra `T` (538). Somar o corte ex post (o melhor caso da nossa ponta) não basta; a versão implantável (`lag2`) é muito pior (-0,838), porque a nossa q50 já embute corte aprendido e o corte defasado de dois dias é ruído somado a ela (viés +19 MW, RMSE sobe de 670 para 990). O resultado é o mesmo de H61 sem corte (-0,152/-0,142): a vantagem do ONS é de previsão do tempo (e de informação, ~7 h), não de corte.
2. **Eólica: o "ganho" de +0,387 não é uma vitória limpa.** A premissa "`val_previsao` é o potencial `y + cut`" não vale na eólica: `prev` fica **1 961 MW abaixo de `T`** (e só 990 MW acima de `y`); o corte do arquivo (média 2 951 MW) é três vezes o que `prev` tem a mais que o realizado. Ou `prev` já embute parte do corte (previsto pelo ONS), ou o `cut_mw` mede outra coisa (escopo 0,957, restrições por outras razões). Nas horas com corte, `T` é muito maior que `prev`, e `ours_pot` (viés +586) cai mais perto de `T` do que `prev`; nas horas **sem corte**, onde `T` ≈ `y` e `prev` e o alvo medem a mesma coisa, o ONS ganha de novo (-0,249). A versão implantável (corte de D-1) empata (-0,053 [-0,135; +0,019]) no período todo, piora em 2026 (-0,149 [-0,262; -0,044]) e nos últimos 90 dias (-0,233).
3. **Conclusão curta:** a igualdade de alvo reverte o resultado de H61 só em parte. Na solar, o `val_previsao` é um bom potencial e o ONS é melhor previsor do tempo que nós, em qualquer alvo. Na eólica, o ganho aparece só no alvo `T` e vem de `prev` não alcançar o potencial do arquivo de corte (viés -1 961 MW), não de prever melhor o vento; onde as duas séries medem o mesmo (sem corte), perdemos.

### Ao vivo

**Não avaliável.** O arquivo de corte baixado vai até 2026-10-12 23:00; as emissões travadas de 13 a 18/10 não têm corte, e não se baixou nada (a tarefa pede caches locais).

### Limitações que o resultado confirma ou acrescenta

- **A identidade algébrica tira do estudo qualquer ganho de preditor**: `ours_pot` contra `T` repete o erro de `ours` contra `y`. O que muda é só o erro de `prev` contra o alvo.
- **`T` mede o potencial do arquivo de corte**, não necessariamente o de `val_previsao`. O viés de `prev` contra `T` (-1 961 MW na eólica) mostra que os dois não coincidem; uma leitura de "equal conditions" exige que coincidam.
- **`ours_pot` é oráculo de corte** (ex post); só `lag2` é implantável, e ele não chega a `prev`.
- Valem as limitações de H61 (o ONS sabe mais, mapeamento inferido, arquivo consolidado, backtest de desenvolvimento).

### Para o ledger (H65)

Linha pronta no relatório do sonnet-lead (o ledger não foi editado neste estudo).

## Processo

| Etapa | Hora | Fato |
|---|---|---|
| congelamento | 2026-10-18 22:10:11 UTC | texto da seção "Pré-registro", sha256 `28599041680248140943d2c7dd6efd6333954c623026fa598274042eaa5c537d`, antes de qualquer número de "nossa q50 mais corte" contra `val_previsao` e antes de escrever o código |
| código e testes | depois das 22:10 UTC | `tests/experiments/test_ons_potential_ne.py` escrito antes do script (TDD); 7 testes |
| cálculo | 22:15 UTC e depois | `scripts/experiments/ons_potential_ne.py`; nenhum texto da seção "Pré-registro" mudou (reconferir com o `awk` de "Como rodar") |

Desvio de processo, o mesmo de H53 a H61: o ledger pede o commit do critério antes do resultado; esta tarefa não podia commitar. A evidência da ordem é o sha256 e a hora acima. Um desvio de conteúdo: a verificação (ii) do pré-registro estava imprecisa (ver "Verificações"); o texto congelado não foi alterado. O Tier 1 deve commitar o ledger, este doc, o script e o teste juntos.

Arquivos: `scripts/experiments/ons_potential_ne.py`, `tests/experiments/test_ons_potential_ne.py`, `docs/results/ons_potential_ne.md`. Importa (sem editar) `scripts/experiments/ons_compare_ne.py`. Saída fora do git: `data/processed/ons_potential_ne/results.json`.
