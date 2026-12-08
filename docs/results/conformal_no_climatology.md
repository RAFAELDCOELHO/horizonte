# Calibração do conformal sem os dias de último recurso (climatologia), H149

## Pré-registro

Escrito em 2026-11-23, **antes** de qualquer código deste estudo e antes de qualquer cobertura com o filtro. Vem do rascunho de 2026-11-08 (`docs/daily_ml/2026-11-08_rascunho_climatologia_fora_da_calibracao.md`, PR #27). O autor o aprovou em 2026-11-23 ("estou de acordo") com uma emenda: a cobertura dos dois braços é publicada antes de servir, por uma regra fixada aqui. **Não é uma hipótese de ganho de previsão.** É a correção de uma suposição quebrada do método: os resíduos da janela do conformal precisam vir do mesmo preditor. Não entra em família de Holm, não promove nada e não usa os placares como veredito. O sha256 é o de `algo_gate.prereg_sha` sobre este documento: da linha de título "Pré-registro" até a linha anterior ao título da seção de resultado.

### O problema

Quando a emissão normal não pode sair, o último recurso emite pela climatologia: hora × mês ± 1 dos últimos 365 dias, com `served_by = calibrator = "climatology"` nas linhas do log. Essas linhas entram na janela de 60 resíduos por hora como se fossem quantis fora de amostra do modelo, e não são. Os leitores das duas séries não filtram `served_by`:

- NE: `_calibration_history` em `scripts/forecast_daily.py`;
- usinas: `logged_history` e `_calibration_history` em `scripts/forecast_plants.py`.

O efeito não acaba quando a linha sai da janela. O α da ACI de cada hora é um integrador sem esquecimento, e `conformalize` (`src/models/d1.py`) refaz a história inteira a cada emissão.

### O que já foi visto (antes deste texto)

- **Os dias de climatologia nos logs travados**, pela varredura de `served_by`:

  | logs | dias |
  |---|---|
  | NE (`data/forecasts/D+1_*.parquet`) | 2026-10-25 e 2026-11-08 |
  | usinas (`data/forecasts/plants/D+1_*.parquet`) | 2026-10-25, 2026-11-08, **2026-11-14 e 2026-11-15** |

- **A largura com e sem esses dias**, sem nenhuma cobertura:
  - **emissão de 02/11** (relatório de 02/11): NE eólica +5,86 %;
  - **emissão de 07/11** (o revisor, em 08/11): NE solar +1,39 %, Malhadinha +0,85 %, Cacimbas −0,18 %, NE eólica P +3,90 %;
  - **emissão de 23/11** (resumo de decisão de 2026-11-23, um replay que reconstrói a faixa gravada com diferença de 0 MW): NE solar +6,45 % (1.760,33 contra 1.653,65 MW), Malhadinha +4,39 %, Cacimbas +2,44 % e NE eólica P +3,57 %.
- **A cobertura de q10–q90 das faixas servidas** (descritiva, braço atual apenas):
  - NE eólica 0,761 e NE solar 0,745, nas 38 emissões de 13/10 a 21/11 (`data/forecasts/scoreboard.csv`);
  - Cacimbas 0,784 (30 dias) e 0,767 (60 dias);
  - Malhadinha 0,748 (30 dias) e 0,777 (60 dias).
- **Não visto:** a cobertura do braço filtrado em qualquer emissão.

### Quem é afetado

- **Afetados:** a NE solar, a Cacimbas, a Malhadinha e a receita P da NE eólica. A P é a incumbente das células de promoção e é servida em todo dia de `production_fallback`.
- **Não afetada:** a NE eólica servida desde 04/11 (`ne_points`), que calibra na semente e nos próprios logs. Isso é a afirmação do rascunho, e a verificação abaixo a confere.

### A correção

1. Em `_calibration_history` (NE) e em `logged_history` (usinas), as linhas com `served_by == "climatology"` são descartadas.
2. **A janela não encolhe.** Os 60 resíduos por hora passam a ser os 60 últimos dias **do modelo**: a janela volta um dia no passado, como já faz num dia sem log (como 2026-10-24). Não se trata o dia como buraco.
3. **O α da ACI segue a mesma história filtrada.** Um acerto ou erro de cobertura da climatologia não é do modelo. Esperar a janela passar não substitui o filtro, porque o α guarda o efeito.
4. **Só daqui para frente.** O filtro vale para as emissões a partir de uma data de início gravada no código e neste documento (seção de resultado). O replay de toda emissão anterior continua lendo o que leu e segue bit a bit com o log travado.
5. **`gfs_twin` não muda.** É o mesmo modelo com menos entrada.

Nada mais muda: o modelo, a mediana, a receita servida, a noite (parada, H68) e as sombras.

### Verificação antes de servir (regras fixadas antes de qualquer número)

1. **Testes primeiro:**
   - um log sintético com um dia `climatology` não muda a história da emissão seguinte;
   - um log sem climatologia dá exatamente a história de hoje;
   - o replay de uma emissão anterior à data de início segue bit a bit;
   - o mutante que tira o filtro fica vermelho.
2. **Bit a bit no dado real:** toda emissão desde 13/10 cuja história não tem dia de climatologia sai igual com e sem o filtro, em q10, q50 e q90.
3. **Guarda de cobertura (a emenda do autor):**
   - **Quais emissões:** as afetadas, com dia de emissão de 2026-10-27 até a véspera da data de início, cuja história de calibração tem ao menos um dia de climatologia.
   - **Como se refaz:** a faixa q10–q90 de cada série nos dois braços:
     - **atual:** a história como está;
     - **filtrado:** a história sem os dias de climatologia.
     Cada faixa sai das entradas da própria emissão, como `shadow._emission_gap`: o ONS do snapshot e a história com o sha que o log gravou. Se o braço atual não reproduz a faixa gravada (diferença máxima > 0 MW), aquela série não é medida e vai ao autor.
   - **O que se publica:** por série, começando pela Cacimbas e depois a Malhadinha, a NE solar e a NE eólica P:
     - a cobertura de q10–q90 dos dois braços sobre todos os pares (emissão, hora) com realizado disponível no dia da medida;
     - a largura média dos dois braços;
     - o número de emissões e de horas.
   - **A regra:** se, na Cacimbas **ou** na Malhadinha, a cobertura do braço filtrado ficar **mais de 0,03 abaixo** da do braço atual (cobertura filtrada < cobertura atual − 0,03), nada é servido e a decisão volta ao autor com os números.
   - **Também vai ao autor:** se a largura média da Malhadinha subir com o filtro.
   - **As séries do NE** são publicadas sem regra própria.
   - Nenhum IC decide: é uma guarda, não um teste.
4. **A `ne_points`:** confirmar que nenhuma linha dela vem de um dia de climatologia. Se vier, o filtro vale para ela também, e isso é informado ao autor antes de servir.
5. Passadas as verificações 1 a 4, a data de início é a primeira emissão depois do aviso ao autor com os números da guarda.

### O que isto não é

- **Nunca:** reescrever logs travados, reemitir 25/10, 08/11, 14/11 ou 15/11, nem preencher qualquer valor.
- **Site:** nada novo. A faixa publicada muda só porque a calibração muda.
- **Fora do escopo:**
  - a escolha do último recurso (climatologia hora × mês);
  - o que fazer quando o ONS atrasa;
  - as janelas das sombras;
  - a semente do backtest;
  - o portão do refit.

### Limitações declaradas antes

- **Poucas emissões afetadas.** São da ordem de 27 por usina (de 27/10 a 22/11), então a guarda de cobertura é de amostra pequena: protege de uma piora grande e não detecta uma pequena.
- **O braço filtrado é contrafactual nas emissões passadas.** A ACI teria seguido outro caminho, e a medida o reconstrói a partir das entradas de cada emissão, sem reescrever nada.
- **A frequência de dias de último recurso.** Foram 2 em outubro e 4 nas usinas em novembro. O efeito sobre as emissões futuras depende dela.

## Resultado

Ainda não rodado.
