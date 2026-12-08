# Sombra prospectiva `ne_chronos_c9`: Chronos-2 zero-shot com os índices de NWP na eólica do NE (H126, pré-registro)

## Pré-registro (2026-11-03), escrito antes do código da sombra e de qualquer emissão

**Autorização.** Pedido do usuário, repassado pela sessão coordenadora (b7) em 2026-11-03: "Pré-registrar a sombra" do braço C9 da H123. Este texto vai num commit só de texto, antes do código, do registro em `config/shadow.toml` e de qualquer emissão. Os números retrospectivos citados vêm da H123 (`ne_tsfm_chronos2.md`, período de desenvolvimento, já visto); nada daqui tem poder de veredito.

**Origem.** A H123 mediu, no período de desenvolvimento, o Chronos-2 zero-shot com os 9 índices regionais de vento a 100 m da H50 como covariáveis conhecidas no futuro (braço C9). Contra a `ne_points` (A, a receita servida da eólica do NE desde 2026-11-04, `config/serving.toml`), o C9 deu CRPS completo de +5,70 % [+0,07; +11,96] e RMSE do q50 de +11,92 % [+5,37; +18,92] na janela inteira.

### A checagem do item 6 e a família

O item 6 da Política (`hypothesis_ledger.md`) diz: "Nenhuma sombra nova entra na família de promoção (Holm) se não vencer a sombra incumbente equivalente, no seu recorte fora da seleção, com IC > 0 (CRPS completo e RMSE do q50, IC de bloco de 7 dias)".

- **Incumbente equivalente:** a `ne_points`, a mesma informação de NWP (os 9 índices) num modelo treinado.
- **Recorte fora da seleção:** 2026-01-01..2026-10-11, o recorte que H60, H76b, H91 e H103 usaram. Por ano, na H123 (`data/processed/ne_tsfm_chronos2/results.json`, `by_year.C9_A`), C9 contra A em 2026 dá:
  - CRPS completo: **+2,79 % [−3,20; +8,11]**, o IC inclui 0;
  - RMSE do q50: +9,35 % [+2,22; +15,45].
- **Resultado:** a checagem **não vale**, porque o CRPS não tem IC > 0. Pela regra, a sombra é registrada **descritiva**: `family = false`, fora da família de Holm, e **m continua 12**. Este é o registro pela regra, sem desvio.
- **O argumento contrário, que fica para o autor** (ver "Decisões em aberto"): o Chronos-2 é zero-shot, nenhum parâmetro foi ajustado nos dados do NE, então a janela inteira estaria "fora da seleção" do modelo. Nela, a checagem vale (CRPS +5,70 % [+0,07; +11,96], RMSE +11,92 % [+5,37; +18,92]). A escolha das covariáveis e do contexto, porém, foi feita sabendo que a H50 funciona nesta janela, e o limite inferior de +0,07 % é fino. Pelo precedente da H90, a família só pode mudar por decisão do usuário, por commit, **antes do primeiro dia prospectivo**.

### Registro prospectivo (H126)

- **`config/shadow.toml`** (entra no commit do código, não neste): `name = "ne_chronos_c9"`, `scope = "ne"`, `techs = ["eol"]`, `primary = "crps"`, **`family = false`**, **`versus = "ne_points"`**, `status = "active"`, **`start = "2026-11-05"`**.
- **Regra do `start`:** é o dia seguinte ao merge na `main` do commit que registra a variante. O `start` escrito é 2026-11-05, para um merge em 2026-11-04. Se o merge for depois, o `start` passa, por commit e antes do primeiro dia, para o dia seguinte ao merge.
- **Células (as duas descritivas, fora do Holm):**
  1. a variante contra P, o log de produção, pela regra do placar de que "o incumbente de toda célula continua sendo P";
  2. a variante contra o log da sombra `ne_points` (`versus`), que é a pergunta de fato: a receita servida.

  As duas usam a mesma medida: CRPS completo de 99 níveis em todas as horas, DM-HLN sobre a perda diária e n ≥ 90 dias de emissão prospectivos (`config/eval_protocol.toml`, `[promotion]`). O placar mostra as duas como "descritiva, fora do Holm". Nada é promovido por este registro: uma promoção exigiria um registro novo, com a checagem do item 6, ou uma decisão do usuário antes do primeiro dia.
- **Leitura:** no primeiro placar com n ≥ 90 dias nas duas células, descreve-se o sinal e o IC do ganho de CRPS e de RMSE, sem veredito.

### Receita ao vivo (fixada aqui; mudar qualquer item é outro nome e outro registro)

- **Modelo:**
  - `amazon/chronos-2`, revisão `29ec3766d36d6f73f0696f85560a422f50e8498c` (Apache-2.0).
  - sha256 dos arquivos lidos:
    - `model.safetensors` = `ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42` (478 MB). Bate com o sha256 do LFS publicado pelo Hub nessa revisão.
    - `config.json` = `ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031`. O blob do git, `f3207394965100a2aa18820b87da3d2bbad3b1f0`, bate com o do Hub.
  - Pacotes: `chronos-forecasting==2.3.2` sobre o torch de produção (`requirements-torch.txt`, 2.14.1, CPU).
  - Execução: 2 threads, uma série por chamada, sem `cross_learning`, quantis 0,1, 0,5 e 0,9, horizonte de 48 h (D 00:00..D+1 23:00; a D+1 são os passos 25 a 48) e contexto de 8192 h. São os parâmetros da H123, sem mudança.
- **Pesos:**
  - Baixados do Hugging Face Hub na revisão fixada, para o cache do runner. O workflow guarda o cache entre execuções, com a chave pela revisão; o patch do workflow é proposto à parte.
  - O sha256 dos dois arquivos é conferido **antes** de carregar, e o modelo é carregado da pasta conferida.
  - Faltou o arquivo, falhou o download ou o sha256 não bateu: a variante **não é emitida** naquele dia, com aviso. Nunca se usa outra revisão.
- **Isolamento:**
  - A inferência roda num **processo filho**, com tempo-limite de 900 s, porque um segfault de biblioteca nativa (visto no macOS com LightGBM e torch no mesmo processo, H123) não é exceção e derrubaria a emissão inteira.
  - Se o filho cair, estourar o tempo ou devolver algo fora do formato, a variante não é emitida. A produção já está gravada antes do estágio das sombras, e as outras sombras seguem.
- **Alvo:**
  - A geração eólica do NE do snapshot da emissão (`inputs.series["ne_eol"]`, cortada em D-1 23:00), as últimas 8192 h numa grade horária.
  - As horas sem valor ficam NaN, que o modelo mascara; o número delas vai para o log (`context_nan_hours`).
  - Faltando a hora D-1 23:00, não emite.
- **Covariáveis:** as 9 colunas `nwp{,_ifs,_icon}_wind_speed_100m_idx_{n,c,s}`. A série c(t) de cada coluna é o valor da emissão cuja D+1 contém t, como na H123.
  - **As horas de D+1 (emissão D):** calculadas na emissão a partir do snapshot, pelo mesmo caminho da `ne_points` (`point_indices` sobre os `points:<modelo>` e o `issue_frame` com `index_specs`). Sem os pontos de algum modelo, ou com buraco em alguma das 24 horas, não emite, como a `ne_points`.
  - **As horas até D 23:00 (emissões até D-1):** vêm de uma tabela de histórico das covariáveis, gravada no git como `data/operational/models/shadow/eol_chronos_c9_cov.parquet`, mais os logs próprios da sombra, cada um com os 9 valores das suas 24 linhas.
    - A tabela cobre as emissões de 2024-03-01 até a véspera do `start`.
    - Até a emissão de 2026-10-17, os valores vêm do arquivo de NWP do git (`data/operational/nwp_cache/<modelo>/idx_<r>/`, o quadro da H50).
    - Da emissão de 2026-10-18 em diante, vêm da reexecução dos snapshots travados (`data/forecasts/inputs/<D>_ne.parquet`, o mesmo cálculo da emissão).
    - Emissão sem snapshot, sem pontos ou sem log próprio fica NaN (mascarada). Nunca é preenchida depois.
    - Já se sabe que faltam as emissões de 2026-10-24 (sem snapshot) e 2026-10-25 (sem pontos).
- **Calibrador:** o de produção (`CALIBRATOR["eol"]`, `mondrian_median_aci`) sobre o histórico próprio da variante, com o corte em [0, capacidade SIGA]. O histórico tem duas partes:
  - a semente, `eol_chronos_c9_seed.parquet`: os quantis crus do C9 da H123, dias de emissão de 2024-10-01 a 2026-10-11, do cache `C9_8920ba36bed4.parquet`, sha256 `cf0742105ea222ebb16473239a1a65a4e22032addc6a509920e2ba072f7ff10a`, 17.712 linhas;
  - os logs próprios.

  As emissões de 2026-10-12 até a véspera do `start` não têm resíduo na semente (declarado).
- **Log:** write-once em `data/forecasts/shadow/ne_chronos_c9/D+1_<D>.parquet`, com as colunas das outras sombras e mais:
  - `model_sha256` = o sha256 do `model.safetensors`;
  - `model_trained_through` = `"zero-shot"`;
  - as 9 covariáveis da emissão e `context_nan_hours`.
- **Sem refit.** O modelo é congelado. Não há artefato mensal nem passo no `refit-monthly.yml`.

### Conferências já feitas (H123) e custo declarado

- **Conferências da H123:**
  - sonda de vazamento no caminho real: 0,0 MW, contra pelo menos 15.303 MW do controle positivo;
  - determinismo contra a execução anterior: 0,0 MW;
  - teste das entradas, com dois mutantes que ele mata;
  - revisão independente.
- **Medição de 1 dia de emissão** (Mac, CPU, 2 threads, carga média de ~4 a 6), num processo novo, com importações, carga do modelo e uma chamada:
  - tempo total de 4,3 a 6,1 s, dos quais 1,4 a 2,2 s são a previsão;
  - pico de memória residente de 1,36 a 1,39 GB.
  - Cabe no orçamento do `forecast-daily` (job de 70 min, emissão medida em 43 min).
- **No runner:** o primeiro download dos pesos é de 478 MB; depois, o cache do workflow. Faltam `chronos-forecasting` e as dependências dele, que não estão no `pyproject.toml` nem no `constraints.txt` do serviço: o patch do workflow traz um arquivo de requisitos próprio da sombra, como o `requirements-ens-shadow.txt`.

### Decisões em aberto para o autor

- **Família.**
  - `family = false` (registrado, pela regra do item 6 com o recorte de 2026): m continua 12.
  - `family = true`: só por decisão do usuário antes do primeiro dia, com o argumento do zero-shot acima. m passaria a 13 e o menor limiar de Holm, de 0,05/12 para 0,05/13.
- **O patch do workflow** (`forecast-daily.yml`): instalar `requirements-chronos-shadow.txt` e guardar em cache os pesos da revisão. Ele vem à parte, sem commit do `.yml`. Sem o patch, a variante falha todo dia sem afetar nada e não acumula dias.

## Implementação e conferências antes do `start` (2026-11-03)

Código no commit `b7db5eb`, depois do pré-registro `f11f76b`. Nenhum dia prospectivo foi emitido. O que segue confere a implementação, não a acurácia.

- **Arquivos:**
  - `scripts/shadow_chronos.py`: o issuer, com as entradas, a conferência dos pesos e o processo filho;
  - `scripts/chronos_infer.py`: o processo filho, que importa o torch antes de tudo;
  - `issue_ne_chronos` e as tabelas em `scripts/shadow.py`;
  - a variante em `config/shadow.toml`;
  - `scripts/experiments/ne_chronos_shadow_seed.py`: escreve as duas tabelas, uma vez;
  - `requirements-chronos-shadow.txt`: a lista fechada, instalada com `--no-deps`;
  - `tests/scripts/test_shadow_chronos.py`.
- **As duas tabelas** (`data/operational/models/shadow/`):
  - **Semente**, `eol_chronos_c9_seed.parquet`: sha256 `dbb43ed62b9a016eea1ea51640e76f23e00614e24b2d5cfdc6d31dde57fa7b6c`, 17.712 linhas, emissões de 2024-10-01 a 2026-10-11, o cache do C9 conferido pelo sha256 do pré-registro.
  - **Covariáveis**, `eol_chronos_c9_cov.parquet`: sha256 `1d3e830915c22edd88f7533752505cc900aab107857911c10839201397c90317`.
    - **Arquivo:** 22.775 linhas, emissões de 2024-03-06 a 2026-10-17. O quadro da H50 foi montado com a geração do snapshot de 2026-11-03, para que as emissões de 2026-10-12 a 10-17, posteriores ao ONS local, também tenham linha. Nas 22.631 linhas em comum, é igual ao quadro em que a H123 rodou: |Δ| máx. 0,0, NaN iguais.
    - **Snapshots:** as emissões de 2026-10-18 a 11-03, menos três:
      - 10-24, sem snapshot;
      - 10-25, sem as rodadas de IFS e ICON no snapshot;
      - 11-04, ainda sem snapshot quando a tabela foi escrita.
      
      Essas três ficam NaN no contexto, como manda a regra (sem log próprio, sem preenchimento).
      O primeiro dia, 11-05, vê as horas de D (11-05) sem covariáveis, porque elas viriam da emissão de 11-04.
  - **Refeitas em 2026-11-04, depois da emissão de 11-04** (mesmo comando, `--force`), antes do start:
    - **Covariáveis:** sha256 `a420adc2390dfde8c49e3b5f8d00bdd2d39f01745cff0c6c61abad3a075d1b5f`, 23.159 linhas. Entraram as 24 linhas da emissão de 11-04 (alvos de 11-05 00:00 a 23:00), todas finitas. As 23.135 linhas anteriores são iguais às da versão de 11-03 (`DataFrame.equals`). O arquivo continua igual ao quadro da H123 (|Δ| máx. 0,0 em 22.631 linhas), agora com a geração do snapshot de 11-04. Com isso, o primeiro dia já vê as horas de D com covariáveis.
    - **Semente:** sha256 `30d55cc6b84fda789393168c61420d26bca27be56839165c4ffb7b838794dbe8`, conteúdo idêntico ao da versão de 11-03 (`DataFrame.equals`, 17.712 linhas). Só os bytes mudaram: a versão de 11-03 foi escrita com pandas 3.1.0 e pyarrow 26.0.1, que estavam no `.venv` compartilhado por engano naquela noite. Esta foi escrita com as versões fixadas (pandas 3.0.6, pyarrow 26.0.0).
- **De ponta a ponta contra a H123:**
  - Nas emissões de 2025-02-14 e 2026-10-10, a sombra reproduz o C9 cru da H123 com |Δ| máx. de **0,0 MW**. O caminho inteiro foi exercitado: tabela de covariáveis, entrada, processo filho e pesos conferidos.
  - O resultado é o mesmo com o processo filho rodando num ambiente limpo, montado como o do runner: `pip install -c constraints.txt -e ".[models,dev]"`, o torch de `requirements-torch.txt` e `--no-deps -r requirements-chronos-shadow.txt`, com o `uv pip check` limpo. Esse ambiente tem numpy 2.5.4 e pandas 3.0.6.
- **A emissão de verdade.** O `shadow.emit` sobre o snapshot travado de 2026-11-03, gravando numa pasta temporária, escreveu as 24 linhas em 4,9 s, com `context_nan_hours` = 0, as 9 covariáveis e o sha256 dos pesos no log. A q50 tem correlação de 0,989 com a da `ne_points` no mesmo dia. Nada disso foi gravado em `data/forecasts/`.
- **Testes** (`test_shadow_chronos.py`, 18 testes):
  - o registro é o pré-registrado;
  - as covariáveis são as 9 da H123, na ordem dela;
  - a entrada é a do `day_input` da H123;
  - um buraco no contexto é mascarado e a hora D-1 23:00 é exigida;
  - o histórico das covariáveis põe o log próprio acima da tabela e não lê nada da própria emissão;
  - os pesos são conferidos por sha256: o arquivo adulterado e o ausente recusam;
  - a pasta do cache é a da revisão;
  - o processo filho que dá segfault, trava, devolve forma errada ou NaN levanta erro;
  - na emissão real (`forecast_daily.run`), com segfault de verdade no filho, sem pesos e sem pontos, a produção fica bit a bit igual à de uma execução em que a variante falha por exceção limpa (com o `inputs_sha256`). Contra uma execução sem a variante, só o `inputs_sha256` muda, porque o snapshot carrega os pontos que ela pede, como na `ne_points`. A `ne_bias` é emitida nos dois casos, e a variante só avisa.

  - o caminho de sucesso, com um filho falso determinístico: o log calibrado, finito e ordenado, com as covariáveis, o sha256 e float64; a reemissão bit a bit; sem os pesos, a reemissão registra False e não levanta erro;
  - a reemissão só da produção (`forecast_daily.replay(..., shadows=False)`) não chega às sombras, e o passo tardio da `ne_ens` (`emit_ens`) a usa.

  Cinco mutantes foram vistos vermelhos: o código de saída do filho ignorado, o contexto terminando em D 00:00, o sha256 não conferido, o `shadows` ignorado no `replay` e o `emit_ens` sem `shadows=False`. A suíte das sombras, da emissão, do serviço e do replay dos logs reais deu 604 passed.
- **Placar:** passa de 20 para 22 células. A família fica com **m = 12**, conferido pelos testes do placar.
- **Workflow:** fica fora deste commit (patch à parte). Até ele entrar, a variante falha todo dia com "weights not downloaded", sem efeito em nada.

### Revisão independente (Opus, depois do `b7db5eb`) e o que mudou

- **Sem achado bloqueante:** nenhum vazamento, a produção fica isolada, a reemissão funciona sem os pesos e o pré-registro confere, exceto pelos pontos abaixo.
- **Corrigido** antes do primeiro log, sem mudar nenhum número que a sombra emitiria:
  - O `shadow.emit_ens` e o backfill chamavam `forecast_daily.replay`, que reemitia todas as sombras com log e descartava os vereditos. Com a `ne_chronos_c9`, isso rodaria o modelo de novo dentro do passo da `ne_ens`, que tem limite de 10 min. Agora eles pedem `shadows=False`.
  - Os quantis do modelo vão para o log em float64, como nas outras sombras (o torch devolve float32; a conversão é exata).
- **Lacunas da tabela de covariáveis**, que ficam NaN pela regra e passam a ser declaradas aqui:
  - as emissões de 2026-04-09 a 04-11;
  - 9 dias parciais, que são os buracos do arquivo de NWP que o `drop_nwp_gaps` tira, como no quadro da H50;
  - 10-24, 10-25 e 11-04.
- **Operação, antes do primeiro dia:**
  1. A emissão de 2026-11-04 não está na tabela. O pré-registro diz "até a véspera do `start`". Depois da emissão de 11-04, e antes das 13:00 de 11-05, rodar de novo
     `NEML_NWP_OFFLINE=1 PYTHONPATH=src:scripts:scripts/experiments python scripts/experiments/ne_chronos_shadow_seed.py --force`
     e fazer o commit das duas tabelas (a semente não muda). Sem isso, as horas de D do primeiro dia ficam sem covariáveis.
  2. O patch do workflow tem de entrar junto com o `start`, ou antes. Sem ele, o watchdog (`SHADOW_STREAK_FAIL = 2`) acusa a sombra sem log a partir do segundo dia.
- **Para o autor:** o tempo-limite de 900 s do processo filho foi fixado no pré-registro. Um travamento atrasaria em até 15 min o resto do passo de emissão e o commit da D+1 (job de 70 min, 43 min medidos). Com o tempo medido de 4 a 6 s, 300 s bastariam. Mudar exige um commit antes do primeiro dia; isso não muda nenhum número emitido.
- **Emenda (2026-11-04, antes do primeiro dia), decisão do autor:** o tempo-limite do processo filho passa de 900 s para **300 s** (`TIMEOUT_S` em `scripts/shadow_chronos.py`). A pergunta foi feita pela sessão coordenadora (b7) e a resposta do autor foi "Sim, 300 s". O texto do pré-registro (o item da receita ao vivo, 900 s) fica como foi escrito; esta linha o emenda. Com a inferência medida entre 4 e 6 s, nenhum número emitido muda. O único efeito declarado é este: uma inferência que levasse entre 300 e 900 s passa a ficar NaN (mascarada, com aviso), em vez de emitida. Um travamento atrasa o passo da D+1 em até 5 min, e não mais 15.
- **Nota:** a reemissão manual pela linha de comando (`forecast_daily.py --date D`) sai com código 2 numa máquina sem os pesos, nos dias com log da sombra. O CI não é afetado, porque o teste dos logs reais não lê os vereditos das sombras.
