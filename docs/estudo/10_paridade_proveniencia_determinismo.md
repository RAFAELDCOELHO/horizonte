# Sessão 10: Paridade, proveniência e determinismo

> Referências de código: `main` em `741103bc`. As linhas andam com o tempo; se uma não bater, procure pelo nome entre parênteses.

**Você vai entender:** como o projeto prova que uma previsão gravada pode ser refeita bit a bit, como prova que o arquivo gravado não mudou depois, e por que "determinístico" só vale quando comparado com uma execução anterior. **Antes:** sessão 9 (sombras e placar).

## 1. A ideia em uma frase

Um resultado só merece confiança se qualquer pessoa puder refazê-lo com os mesmos insumos e obter os mesmos bits, e se cada arquivo tiver um selo (hash) guardado num lugar que quem altera o arquivo não consegue reescrever sem ser notado.

## 2. Onde isso mora no código

- `scripts/forecast_daily.py:883` (`replay`): refaz a emissão de um dia passado a partir do snapshot de insumos e do artefato cujos hashes o log gravou.
- `scripts/replay_inputs.py:371` (`compare_exact`): compara a emissão refeita com a gravada, coluna a coluna, bit a bit, ignorando só `code_sha`.
- `scripts/replay_inputs.py:339` (`load`): lê um snapshot e recusa o arquivo cujo sha256 difere do que o log registrou.
- `src/data/io.py:114` (`write_parquet_once`): grava o log uma única vez; se o arquivo existe, não toca nele.
- `scripts/ops/update_manifest.py:99` (`verify`): confere o `MANIFEST.sha256` contra os arquivos (alterado, sumido ou não listado).
- `scripts/ops_watchdog.py:232` (`_manifest_problems`): o vigia diário que chama o `verify` e acusa inconsistência.

## 3. A intuição

**Paridade** (*parity*) é a igualdade entre duas coisas que deveriam ser iguais. Aqui são duas: a previsão **refeita** com os insumos gravados contra a **gravada**; e o plano do ONS lido de duas formas (o arquivo consolidado do treino contra a cópia ao vivo da emissão).

**O snapshot.** Os logs guardam o que foi emitido, não de onde. O ONS reescreve dados, a previsão do tempo ao vivo some e o cache do ONI é atualizado. Por isso cada emissão grava um snapshot dos insumos que consumiu, e as linhas do log carregam `inputs_sha256` (hash do arquivo do snapshot) e `code_sha` (commit do código) (`scripts/replay_inputs.py:13` (`inputs_sha256`)). A emissão roda a partir do snapshot decodificado, nunca dos objetos ao vivo, então o que ficou gravado é, por construção, o que foi consumido.

**O replay.** `replay` acha o artefato do modelo pelo sha256 gravado, localiza o snapshot cujo hash é o gravado (`scripts/replay_inputs.py:329` (`locate`)) e refaz a emissão sem rede. Se o log promete insumos exatos e nenhum arquivo tem aquele hash, ele para com erro em vez de fingir (`scripts/forecast_daily.py:934-945` (`SnapshotError`)). A saída vai para fora da pasta dos logs (`scripts/forecast_daily.py:1097-1102` (`inside_log_tree`)), porque "uma previsão escrita depois da hora da emissão não é evidência prospectiva". Se algo difere, o comando sai com código 2 (`scripts/forecast_daily.py:1120` (`return 2`)). Um log antigo sem snapshot só pode ser refeito de forma **aproximada**, e o aviso diz isso.

**"0 MW de diferença" quer dizer bits iguais.** `compare_exact` compara os números de ponto flutuante pelos 64 bits, não por uma tolerância. Uma diferença de 0,0000000000001 MW apareceria como "0,000" numa tabela, mas aqui reprova. O placar das sombras tem uma régua a mais, mais frouxa: ao refazer a faixa conformal com o ONS **de hoje**, tolera até 3 % da capacidade (`scripts/shadow.py:3538` (`REPLAY_TOL_CAP`)), porque o ONS revisa dados depois da emissão. Por isso ele também refaz com as entradas da própria emissão e, aí, exige o gravado até 10⁻⁶ MW (`scripts/shadow.py:3542` (`EXACT_TOL_MW`)): é quase bit a bit, mas não é o `compare_exact`.

**Proveniência** (*provenance*) é de onde um número veio: que código, que dados, que versão. O projeto a registra e a verifica em camadas:

- O log é gravado uma vez (`write_parquet_once`: cria um arquivo temporário e o liga ao nome final; se o nome já existe, a ligação falha). A única exceção é o log por usina, que aceita acrescentar uma usina depois da emissão, sem mudar nenhuma linha antiga; o manifesto confere isso (`scripts/ops/update_manifest.py:27-30` (`per-plant log`)).
- O `MANIFEST.sha256` lista o sha256 de cada arquivo de log (`scripts/ops/update_manifest.py:47` (`LOG_GLOBS`)); `verify` acusa arquivo alterado, sumido ou não listado. O formato é o do `sha256sum`, então qualquer pessoa confere com `shasum -a 256 -c`.
- Um vigia independente roda o `verify` todo dia. O motivo está no próprio texto dele: os workflows só imprimem erro se a atualização do manifesto falha, e um commit feito com o token do workflow não dispara o CI (`scripts/ops_watchdog.py:8-13` (`MANIFEST.sha256`)).
- O hash do próprio manifesto é carimbado em calendários OpenTimestamps e ancorado no Bitcoin: isso prova, sem confiar no repositório, que aqueles bytes já existiam até a hora de um bloco do Bitcoin (um limite de "no máximo até", não a data em que foram escritos) (`scripts/ops/ots_stamp.py:1-5` (`OpenTimestamps`)).
- Cada artefato de modelo leva `git_sha` (commit do código que treinou), `libs` e o hash dos dados de treino, e o cartão do modelo se recusa a ser escrito com um campo faltando (`src/evaluation/promotion.py:760-769` (`render_card`)).

**Por que uma afirmação falsa é pior que nenhuma.** Quem lê "não sei" confere por conta própria. Quem lê um hash que parece certo confia, constrói em cima, e quando descobre que um campo mentia passa a desconfiar de todos os outros. O código segue isso: se não há repositório, `git_sha` devolve `"unknown"` e não um chute (`src/models/d1.py:83` (`git_sha`)), e uma checagem que não rodou fica como `not_run`, para que "um artefato nunca pareça verificado quando não foi" (`src/models/d1.py:114` (`not_run`)).

**Determinismo** é rodar duas vezes e obter o mesmo resultado. As partes sorteadas recebem uma **semente** (*seed*: o número que fixa a sequência "aleatória"), por exemplo `seed: int = 0` no intervalo de confiança do portão (`src/evaluation/promotion.py:145` (`seed`)) e `random_state = 0` no LightGBM, que também roda com `deterministic = True` para dar as mesmas árvores com qualquer número de threads (`src/models/d1.py:57-62` (`deterministic`)). Semente sozinha não basta: a ordem das contas em paralelo também muda os últimos bits. Mas a prova tem uma regra: compara-se com uma execução **anterior**, nunca com o que acabou de ser gravado. Comparar com o arquivo que o próprio código escreveu um segundo atrás só testa se o arquivo foi salvo e relido. O replay é a forma certa: o log travado foi escrito dias antes, por outra execução.

## 4. Exemplo resolvido à mão

**Números de brinquedo.** O SHA-256 não se faz no papel, então o exemplo começa com um selo de brinquedo: **soma dos bytes** (cada letra vale seu número ASCII; soma módulo 256).

1. O arquivo é o texto `Oi!`: O = 79, i = 105, ! = 33. Soma = 79 + 105 + 33 = **217**.
2. Vira-se um bit do `i` (105 passa a 104): `Oh!`. Soma = 216. Diferente de 217: a alteração é **detectada**.
3. Troca-se a ordem de duas letras: `iO!`. Soma = 105 + 79 + 33 = 217. Igual: a alteração **passa batida**. O selo de brinquedo não enxerga a posição de cada byte.
4. Moral: um selo bom precisa misturar o valor e a posição de cada byte. No SHA-256, mudar um único bit da entrada muda, em média, metade dos 256 bits do selo, e ninguém conhece um jeito de achar dois arquivos diferentes com o mesmo selo (eles existem, porque há mais arquivos possíveis que selos, mas achá-los é inviável na prática). O selo prova só que os bytes são os mesmos de quando ele foi calculado. Não prova quando isso foi (para isso serve o carimbo do OpenTimestamps), nem que o conteúdo está certo, nem quem o escreveu; e quem pode mudar o arquivo e a linha do manifesto juntos não é pego pelo manifesto sozinho. O código abaixo confere com a função real.
5. Paridade. Gravado: 100; 120,5; 90,25 MW (3 horas). Refeito: 100; 120,5000000000001; 90,25. Diferença na hora 2: 0,0000000000001 MW, que numa tabela com 3 casas é 0,000. A comparação por bits vê 1 hora diferente de 3: **o replay reprova**.

Resultado: o selo de brinquedo pega 1 das 2 alterações; a comparação bit a bit pega a diferença de 10⁻¹³ MW.

## 5. Confira com o código do projeto

```python
import hashlib, importlib.util, shutil, tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location("um", "scripts/ops/update_manifest.py")
um = importlib.util.module_from_spec(spec)
spec.loader.exec_module(um)
name = "D+1_2026-10-13.parquet"
src = Path("data/forecasts") / name
listed = um.read_manifest(Path("data/forecasts") / um.MANIFEST_NAME)[name]
mine = hashlib.sha256(src.read_bytes()).hexdigest()
assert mine == listed == um.sha256_file(src)
assert hashlib.sha256(b"abc").hexdigest().startswith("ba7816bf8f01cfea414140de")
assert sum(b"iO!") == sum(b"Oi!") == 217 and hashlib.sha256(b"iO!").digest() != hashlib.sha256(b"Oi!").digest()
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    shutil.copy(src, root / name)
    (root / um.MANIFEST_NAME).write_text(f"{listed}  {name}\n")
    assert um.verify(root) == []
    raw = bytearray((root / name).read_bytes())
    raw[100] ^= 1  # vira um bit de um byte da CÓPIA
    (root / name).write_bytes(bytes(raw))
    assert hashlib.sha256(bytes(raw)).hexdigest() != listed
    assert um.verify(root) == [f"{name}: bytes changed since they were listed"]
assert hashlib.sha256(src.read_bytes()).hexdigest() == listed  # o original não mudou
print("ok")
```

Isso prova três coisas: o hash que o `hashlib` calcula é o da linha do manifesto (lida pelo leitor do projeto); o SHA-256 enxerga a troca de ordem que o selo de brinquedo não via (o valor de `abc` é o vetor de teste público do padrão); e virar um bit de uma **cópia** em pasta temporária faz o `verify` real acusar "bytes changed". O arquivo do repositório não é tocado.

Agora a paridade, com a função real `compare_exact` e um log real que registra `inputs_sha256`:

```python
from pathlib import Path
import pandas as pd
import replay_inputs as ri

log = pd.read_parquet("data/forecasts/D+1_2026-10-20.parquet")
(sha,) = log["inputs_sha256"].dropna().unique()
found = ri.locate(Path("data/forecasts/inputs"), pd.Timestamp("2026-10-20"), sha)
assert found is not None and found.name == "2026-10-20_ne.parquet"

logged = pd.DataFrame({"tech": ["eol"] * 3, "hour": [0, 1, 2],
                       "q50": [100.0, 120.5, 90.25], "code_sha": ["a" * 40] * 3})
replay = logged.assign(code_sha="b" * 40)  # outro commit rodou: permitido
assert ri.compare_exact(replay, logged, ["tech", "hour"]) == []
off = replay.copy()
off.loc[1, "q50"] = 120.5 + 1e-13  # um grão de poeira
assert ri.compare_exact(off, logged, ["tech", "hour"]) == ["q50"]
print("ok")
```

Isso prova que o snapshot do dia 2026-10-20 é achado pelo hash que o log gravou, que só `code_sha` pode mudar num replay, e que `compare_exact` pega a diferença de 10⁻¹³ que a tabela de 3 casas esconderia.

## 6. No projeto de verdade

- A **paridade do plano do ONS (H81)**: 37 dias de sobreposição, de 2026-10-18 a 2026-11-23, nas 4 séries e 4 colunas do plano, com desvio máximo 0 e 0 % dos dias com diferença; no plano horário das usinas, 864 horas por usina e plano, também com diferença 0 (`docs/results/plan_cut_state_parity.json:2` (`days`); `docs/results/plan_cut_state.md`, seção "Paridade: consolidado contra cópia ao vivo"). Sem os 3 dias de 2026-11-14 a 16 (realizado parcial do ONS), são 34 dias e o resultado é o mesmo. A medida é descritiva, sem limiar (`docs/results/plan_cut_state.md:262` (`Descritiva, sem limiar`)), e o JSON guarda o sha256 de cada insumo.
- O placar das sombras refaz, desde 2026-10-22, toda emissão da produção que tem snapshot (118 na data do placar) com as próprias entradas, e reprova se não voltar ao gravado (`docs/results/shadow_scoreboard.md`, seção "Verificações"). Nas 11 emissões que divergiam acima de 3 % com o ONS de hoje, refeitas com as entradas da emissão a diferença é 0,000 MW na tabela (abaixo de 10⁻⁶ MW, a régua `EXACT_TOL_MW`): o que mudou foi o dado do ONS, revisado depois, não o código.
- O `MANIFEST.sha256` tem 778 linhas neste commit (`wc -l data/forecasts/MANIFEST.sha256`). O log `data/forecasts/D+1_2026-10-13.parquet` aparece em 1 commit só no git (`git log --oneline -- data/forecasts/D+1_2026-10-13.parquet`).
- O vigia já pegou uma falha real: o commit `4f06befe` (mensagem do commit) conta que um arquivo estava no manifesto mas o `git add` o ignorava em silêncio, e "the watchdog went red"; o teste ficou vermelho antes e verde depois.
- Na H123 do Chronos-2, a sonda de vazamento deu 0,0 MW contra pelo menos 15.303 MW do controle positivo (o controle positivo: o mesmo ruído posto nas linhas da própria emissão, que o modelo deve usar, move a previsão em pelo menos 15.303 MW; isso prova que a sonda enxergaria uma dependência se ela existisse), e o determinismo contra a execução anterior deu diferença máxima de 0,0 MW (com 1 casa decimal) (`docs/results/ne_chronos_shadow.md`, seção "Conferências já feitas (H123) e custo declarado").

## 7. Perguntas de entrevista

**P1.** O que significa dizer que o replay de uma emissão tem diferença de 0 MW, e por que a comparação não usa tolerância?
**Resposta curta:** Significa que, com os insumos gravados (cujo hash o log registrou), o código refaz exatamente os mesmos bits. Com tolerância, uma mudança pequena de código ou dado passaria despercebida; bit a bit, qualquer desvio aparece e tem de ser explicado.

**P2.** Como o projeto sabe que um log travado não foi alterado depois?
**Resposta curta:** O log do NE é gravado uma vez (o arquivo por usina só aceita acrescentar uma usina, sem mudar linha antiga), e o `MANIFEST.sha256` guarda o sha256 de cada arquivo. Um vigia diário recalcula os hashes e acusa arquivo alterado, sumido ou não listado. Como quem mexe no repositório poderia trocar o log e a linha do manifesto juntos, o hash do manifesto é carimbado no OpenTimestamps, que prova que aqueles bytes já existiam até a hora de um bloco do Bitcoin.

**P3.** Como se prova que um resultado é determinístico?
**Resposta curta:** Fixando as fontes de variação (as sementes e, no LightGBM, `deterministic = True`, para a árvore não depender do número de threads) e comparando a execução nova com uma anterior, gravada antes, não com o que o próprio código acabou de escrever. Comparar com o arquivo recém-gravado só prova que ele foi salvo e relido; o replay de um log travado dias antes é a comparação certa.

## 8. O que você decidiu aqui

1. O replay com as entradas da emissão exige bits iguais, e o placar tolera até 3 % da capacidade quando refaz com o ONS de hoje: você defenderia as duas réguas? O que mudaria com uma tolerância de 1 %? Onde está registrado: `scripts/replay_inputs.py:371` (`compare_exact`) e `scripts/shadow.py:3533-3538` (`REPLAY_TOL_CAP`).
2. Um campo de proveniência desconhecido vira `"unknown"` ou `not_run`, nunca um valor plausível: você defenderia isso mesmo quando deixa o cartão do modelo menos "completo"? Onde está registrado: `src/models/d1.py:83` (`git_sha`) e `src/models/d1.py:114` (`not_run`).
3. Um vigia separado confere o manifesto, e o hash dele é carimbado no Bitcoin: isso é exagero para um projeto solo? O que cada camada (gravar uma vez, manifesto, vigia, carimbo) impede que as outras não impedem? Onde está registrado: `scripts/ops_watchdog.py:8-13` (`MANIFEST.sha256`) e `scripts/ops/ots_stamp.py:1-5` (`OpenTimestamps`).
4. A paridade do plano do ONS é só descritiva, sem limiar que reprove: você defenderia medir sem decidir? O que mudaria com um limite? Onde está registrado: `docs/results/plan_cut_state.md:262` (`Descritiva, sem limiar`).
