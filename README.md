# ALoRa-FDI — Projeto Final RNAP (UnB, 2026)

Detecção de ataques de injeção de dados falsos (FDIA) e identificação das grandezas adulteradas em infraestruturas de medição inteligente (AMI). Implementação final V6.8X, com Transformer de regularização *low-rank*, previsão de cinco quantis e classificadores MLP (perceptrons multicamadas).

**Repositório:** [GitHub — ProjetoFinal](https://github.com/Victoreges/Projeto-Final---Redes-Neurais/tree/main/ProjetoFinal).

## 1. Instalação

Use Python 3.10 ou 3.11. Abra um terminal na pasta do projeto e execute:

```bash
python -m venv .venv
```

Ative o ambiente: no PowerShell, `.\.venv\Scripts\Activate.ps1`; no Linux/macOS, `source .venv/bin/activate`. Instale a versão do PyTorch apropriada ao seu hardware (CPU ou CUDA) seguindo [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/), depois:

```bash
python -m pip install -r requirements.txt
```

O experimento original utilizou Python 3.10.6, PyTorch 2.13.0+cu130, scikit-learn 1.7.2 e GPU RTX 3070 Laptop. O programa seleciona CUDA automaticamente quando disponível; também funciona em CPU. Os tempos e pequenas diferenças numéricas podem variar com o ambiente. `psutil` permite registrar a memória RAM.

## 2. Dataset

**A pasta `smart_measurement/` é indispensável para treinar e avaliar os modelos.** Baixe a pasta completa pelo [Google Drive — smart_measurement](https://drive.google.com/drive/folders/13bs0sD2-AMuX0SYHQhpZVZEvth5t9RNp?usp=drive_link). Se o Drive gerar um ZIP, extraia-o e coloque a pasta `smart_measurement/` no diretório `ProjetoFinal`, no mesmo nível do script principal `main_alora_fdi_v68x.py`. Evite criar uma pasta duplicada `smart_measurement/smart_measurement/`. A fonte original é a versão 1 do [Dataset on residential electricity load profiles in Switzerland (Kaiser et al., 2026)](https://zenodo.org/records/21398769). Não renomeie os arquivos: cada um deve ter o ID do medidor como nome (ex.: `167256.csv`). O código usa `timestamp_utc`, `kWh_to_installation`, `kvarh_to_installation` e `kvarh_to_grid`.

A lista `smart_meters_aprovados.txt` contém os **2.439 IDs únicos** resultantes da triagem prévia dos smart meters (SMs) quanto às medições nulas. Não é necessário repetir essa triagem. A presença na lista não significa que todas as medições individuais sejam não nulas. Para manter a separação em relação ao desenvolvimento, o código exclui os 11 IDs da lista que pertencem ao conjunto de exclusões históricas (12 IDs conhecidos, um ausente na lista), restando **2.428 medidores elegíveis**. A seleção determinística por SHA-256 com semente 20261202 preserva os 20 medidores originais das versões S–X como prefixo; quantidades maiores acrescentam medidores nessa mesma ordem. Os dados brutos não acompanham o pacote. A cópia integral está indicada no link do Google Drive acima. O programa considera somente os IDs elegíveis com CSV presente na pasta local, antes da seleção determinística. Com a pasta completa, o limite é 2.428; com uma pasta parcial, o limite é o número de elegíveis disponíveis. Se faltarem medidores da coorte original, a execução com outros IDs será identificada como personalizada. Os CSVs selecionados são verificados quanto às colunas exigidas; arquivos inválidos não são substituídos automaticamente.

```text
ProjetoFinal/
├── README.md
├── requirements.txt
├── main_alora_fdi_v68x.py     # entrada principal
├── smart_meters_aprovados.txt # lista completa da triagem
├── smart_measurement/         # CSVs baixados do dataset
│   ├── 167256.csv
│   └── ...
├── resumo_resultados.py       # apresentação dos resultados
├── demais módulos .py        # importados automaticamente
└── tests/                    # testes de regressão
```

## 3. Execução

**Avaliação padrão (reprodução da V6.8X, T0):**

```bash
python main_alora_fdi_v68x.py
```

A configuração padrão usa 20 medidores, janela total 16 (15 históricos + alvo), regularização λ=0,025, pesos iguais, 30% de históricos perturbados, **quatro magnitudes de ataque no teste (2%, 5%, 10%, 20%)**, cardinalidades 1–3, três sementes de ataque e duas políticas (original e não negativa). São 1.440 cenários e 4.320 avaliações de detecção entre G1, P1 e Q3. A semente de treinamento é T0 (offset zero). Não é necessário executar os outros módulos individualmente.

**Reprodução do experimento original (T0):**

```bash
python main_alora_fdi_v68x.py --magnitudes 0.02,0.05,0.10,0.20 --output_dir resultados_reproducao_T0
```

Este comando mantém os 20 medidores e as quatro magnitudes originais, totalizando 1.440 cenários e 4.320 avaliações de detecção. É o comando apropriado para comparar com os resultados históricos da V6.8X. O limite de 20% é uma decisão de escopo da versão de entrega, não um limite físico de FDIA. Os testes históricos de generalização de 30%, 40% e 50% permanecem registrados para discussão das limitações, mas não estão habilitados nesta configuração.

**Tempo de execução:** o treinamento e a avaliação de 20 SMs com as quatro magnitudes originais levaram aproximadamente **1 hora** (52 min : 53 seg, dos quais 31 min : 12 seg foram ajustes) na GPU RTX 3070 Laptop. Como há um modelo individual por medidor, quanto maior a quantidade de SMs, maior tende a ser o tempo de execução. O tempo depende também do hardware, dos dados e dos cenários escolhidos. Para usar CPU explicitamente, acrescente `--device cpu`. Em experimentos grandes, considere também o espaço em disco para modelos e CSVs e a RAM necessária para consolidar as métricas. A execução com todos os elegíveis não foi validada experimentalmente.

**Avaliação personalizada (mesma arquitetura e treinamento):**

```bash
python main_alora_fdi_v68x.py --interactive --output_dir resultados_personalizados
```

Cada pergunta é validada antes de exibir a próxima. Se houver erro, apenas a pergunta atual é repetida; as respostas anteriores são preservadas. Pressione Enter para manter o valor padrão mostrado (20 SMs, ou o total disponível se menor que 20). Sem `--interactive`, o padrão continua sendo 20 e uma solicitação superior à disponibilidade gera erro antes do treinamento.

| Pergunta | Formato aceito | Exemplos |
|---|---|---|
| Quantidade de smart meters | Um número inteiro de 1 ao limite de medidores elegíveis com CSV local (até 2.428) | `5`, `50` |
| Magnitudes de ataque | Números maiores que 0 e até 20, sem repetir, sem o símbolo `%`; use ponto decimal e separe por espaço ou vírgula | `2 5 10 20`, `2.5, 5, 10` |
| Grandezas atacadas simultaneamente | Um ou mais valores entre 1, 2 e 3, sem repetir; separe por espaço ou vírgula, sem parênteses | `1`, `1 2`, `1, 2, 3` |

Por exemplo, `(1,2,3)` não é uma entrada válida: informe `1,2,3`. Não use vírgula como separador decimal (`2.5` significa 2,5%). O treinamento só começa depois da validação das três respostas e das demais verificações do programa.

Também é possível configurar diretamente pelo terminal, sem perguntas. Exemplo com 50 SMs e os quatro níveis de ataque padrão:

```bash
python main_alora_fdi_v68x.py --n_meters 50 --output_dir resultados_50_sms
```

| Argumento | Significado | Padrão |
|---|---|---|
| `--n_meters` | Primeiros N medidores elegíveis disponíveis localmente, na ordem determinística (até 2.428) | 20 |
| `--magnitudes` | Magnitudes relativas de teste em fração (0,05 = 5%; use ponto no comando) | `0.02,0.05,0.10,0.20` |
| `--attacked_counts` | Número de grandezas adulteradas simultaneamente (1 a 3) | `1,2,3` |

As magnitudes de teste podem variar de mais de 0% até 20%; valores não usados no treinamento são exploratórios. A fração de alvos atacados permanece 10%, distinta da magnitude de adulteração. A seleção personalizada não modifica a arquitetura, as épocas, a perturbação robusta nem os ataques de treinamento e calibração (sempre 2%, 5%, 10%, 20%). São preservadas as três sementes de ataque e as duas políticas. O exemplo com 50 medidores e os cenários padrão gera 3.600 cenários (10.800 avaliações entre G1, P1 e Q3). Uma coorte ampliada ou a inclusão de magnitudes adicionais é uma avaliação personalizada, não uma reprodução exata do artigo. Os CSVs e o resumo identificam o protocolo personalizado e as magnitudes utilizadas. Não compare diretamente suas médias com as do experimento completo, pois a composição dos medidores e/ou dos cenários é diferente. Reduzir medidores economiza treinamento; reduzir magnitudes/cardinalidades economiza avaliação, não o ajuste dos modelos.

**Teste rápido de funcionamento (opcional):**

```bash
python main_alora_fdi_v68x.py --quick --n_meters 1 --magnitudes 0.02 --attacked_counts 1 --test_seed_offsets 0 --output_dir resultados_teste
```

O modo `--quick` reduz medidores, épocas e arquitetura. Não utilize seus resultados como reprodução do artigo. O diretório de saída deve estar vazio ou não existir; para repetir a avaliação completa, especifique outro com `--output_dir resultados_repeticao`.

## 4. Resultados

Ao final, o terminal exibe um resumo em seis blocos: destaques da Q3, comparação dos métodos (métricas nas linhas), desempenho da Q3 por intensidade, identificação por grandeza, custo computacional e tempo/arquivos. Os ataques não negativos são apresentados primeiro, sem misturá-los aos originais. O detalhamento por magnitude inclui F1 de detecção, recall, macro-F1 de identificação e FPR pós-ataque. Os valores são calculados dos resultados efetivos, com vírgula decimal na apresentação; os CSVs mantêm o formato numérico original. A comparação Q3–G1 usa diferenças em pontos percentuais, não percentuais relativos.

| Configuração | Descrição | F1 detecção | Macro-F1 localização | FPR |
|---|---|---:|---:|---:|
| G1 | Ensemble de referência | 59,46% | 52,31% | 4,68% |
| P1 | Ensemble com atributos de regime de consumo | 64,38% | 56,33% | 2,12% |
| Q3 | Proposta final, treinamento ponderado e calibração penalizada pós-ataque | 64,11% | 56,39% | 1,39% |

Valores históricos da V6.8X, em ataques não negativos, 20 medidores, quatro magnitudes originais e uma semente de treinamento (T0). As médias do artigo sobre três sementes de treinamento (V6.8T) são distintas: o comando de reprodução do experimento original reproduz a configuração T0, não o estudo completo de sensibilidade. A latência histórica otimizada da Q3 foi 6,196 ms por janela preparada. Latências dependem do hardware.

A pasta `resultados_alora_fdi_v68x/` contém:

| Arquivo | Conteúdo |
|---|---|
| `metrics_by_scenario.csv` | Métricas de detecção por cenário |
| `metrics_localizacao.csv` | Métricas de localização |
| `metrics_localizacao_por_variavel.csv` | Métricas de cada grandeza |
| `training_times.csv` | Tempos de treinamento e execução |
| `computational_cost.csv` | Parâmetros, memória, armazenamento e latência |
| `models/<ID>.joblib` | Transformer, classificadores P1/Q3, referências e limiares do medidor |

Para exibir novamente o resumo, sem treinar:

```bash
python resumo_resultados.py --output_dir resultados_alora_fdi_v68x
```

## 5. Arquivos e testes

O script principal coordena `alora_core.py` (Transformer), `pipeline.py` (dados e FDIA sintéticos), `features.py` (atributos), `classifiers.py`, `decision_stage.py`, `p_refinement.py`, `q_refinement.py` (classificação e calibração), `x_operational.py` (inferência e persistência) e `w_cost.py` (benchmark). Os demais módulos são dependências ou dão suporte aos testes; não exigem execução manual.

Os testes unitários são opcionais:

```bash
python -m unittest discover -s tests
```

O modo `train` salva modelos sem avaliação experimental; `infer` utiliza um modelo salvo para classificar CSVs de novas medições. Para a verificação do professor, basta o comando de reprodução do experimento original (T0) ou o de avaliação personalizada, conforme o objetivo. Carregue arquivos `.joblib` somente quando forem próprios ou de origem confiável.
