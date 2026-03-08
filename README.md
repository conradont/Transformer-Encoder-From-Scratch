# Transformer Encoder — From Scratch

Implementação do **Forward Pass** de um bloco Encoder completo do Transformer, conforme o artigo *"Attention Is All You Need"* (Vaswani et al., 2017). Desenvolvido apenas com **Python 3.x**, **NumPy** e **Pandas** (sem PyTorch, TensorFlow ou Keras).

---

## Requisitos

- **Python 3.x**
- **NumPy**
- **Pandas**

---

## Como rodar o código

### 1. Instalar as dependências

No terminal, na pasta do projeto:

```bash
pip install -r requirements.txt
```

Ou instalar manualmente:

```bash
pip install numpy pandas
```

### 2. Executar o script

```bash
python transformer_encoder.py
```

### 3. Saída esperada

O programa exibe:

- O vocabulário (tabela palavra → ID)
- A frase de entrada convertida em IDs (posição, palavra, ID)
- A tabela de embeddings (amostra) e o resumo do tensor **X**
- A **validação de sanidade**: entrada e saída **Z** com o mesmo shape `(Batch, Tokens, d_model)`
- A representação final **Z** (primeiros 8 dims por token)

Exemplo de saída ao rodar `python transformer_encoder.py`:

```
============================================================
  Transformer Encoder - From Scratch
============================================================

  [1] Vocabulario (palavra -> ID)
  +---------+----+
  | palavra | id |
  +---------+----+
  | qual    | 0  |
  | o       | 1  |
  | nome    | 2  |
  | da      | 3  |
  | sua     | 4  |
  | saudade | 5  |
  +---------+----+

  [2] Frase -> IDs
  +---------+---------+----+
  | Posicao | Palavra | ID |
  +---------+---------+----+
  | 1       | qual    | 0  |
  | 2       | o       | 1  |
  | 3       | nome    | 2  |
  | 4       | da      | 3  |
  | 5       | sua     | 4  |
  | 6       | saudade | 5  |
  +---------+---------+----+

  [3] Tabela de embeddings (amostra: dims 0-5) | shape (6, 64)
  +----+--------+---------+---------+--------+---------+---------+
  | ID | dim_0  | dim_1   | dim_2   | dim_3  | dim_4   | dim_5   |
  +----+--------+---------+---------+--------+---------+---------+
  | 0  | 0.4967 | -0.1383 | 0.6477  | 1.523  | -0.2342 | -0.2341 |
  | 1  | 0.8125 | 1.3562  | -0.072  | 1.0035 | 0.3616  | -0.6451 |
  | 2  | 0.0997 | -0.5035 | -1.5507 | 0.0686 | -1.0623 | 0.4736  |
  | 3  | 0.2141 | -1.2457 | 0.1732  | 0.3853 | -0.8839 | 0.1537  |
  | 4  | 1.2669 | -0.7077 | 0.4438  | 0.7746 | -0.9269 | -0.0595 |
  | 5  | 0.097  | 0.5952  | -0.8182 | 2.0924 | -1.006  | -1.2142 |
  +----+--------+---------+---------+--------+---------+---------+

  [4] Tensor de entrada X
  +--------------------------+------------+
  | Descricao                | Valor      |
  +--------------------------+------------+
  | Shape                    | (1, 6, 64) |
  | Batch size               | 1          |
  | Comprimento da sequencia | 6          |
  | d_model                  | 64         |
  +--------------------------+------------+

============================================================
  Validacao de sanidade
============================================================

  Dimensoes da entrada e saida
  +--------------------+------------+--------+
  | Estagio            | Shape      | Status |
  +--------------------+------------+--------+
  | Entrada (Camada 1) | (1, 6, 64) | OK     |
  | Saida Z (Camada 6) | (1, 6, 64) | OK     |
  +--------------------+------------+--------+

  Dimensoes preservadas: (Batch, Tokens, d_model) mantido.

  Representacao final Z (primeiros 8 dims por token)
  +-------+--------+---------+---------+--------+---------+---------+---------+---------+
  | Token | dim_0  | dim_1   | dim_2   | dim_3  | dim_4   | dim_5   | dim_6   | dim_7   |
  +-------+--------+---------+---------+--------+---------+---------+---------+---------+
  | 0     | 2.1802 | 0.424   | 0.2729  | 0.8688 | -2.0237 | 0.2713  | 0.0371  | 0.8385  |
  | 1     | 1.5356 | 0.7446  | -0.5004 | 0.9201 | -1.3916 | 0.9798  | -0.6444 | 0.2899  |
  | 2     | 2.0473 | 0.3995  | -0.9346 | 0.1001 | -0.7688 | -0.3108 | 0.4875  | 0.4986  |
  | 3     | 1.1014 | 1.231   | -0.695  | 0.7997 | -0.727  | 1.2344  | -1.7379 | -0.2566 |
  | 4     | 1.4321 | 0.4929  | -0.8546 | 1.0154 | -0.7899 | 0.8494  | -1.7977 | 0.0889  |
  | 5     | 1.9285 | -0.2936 | -0.4508 | 0.9602 | -1.9354 | 0.3548  | 0.1683  | 0.3924  |
  +-------+--------+---------+---------+--------+---------+---------+---------+---------+

  Fim do pipeline.
```

---

## Estrutura do projeto

| Arquivo | Descrição |
|--------|-----------|
| `transformer_encoder.py` | Código principal: preparação de dados, atenção, LayerNorm, FFN e 6 camadas do Encoder |
| `requirements.txt` | Dependências (numpy, pandas) |
| `README.md` | Este arquivo |

---

## Parâmetros (no código)

- **d_model**: 64 (dimensão do modelo; no artigo é 512)
- **d_ff**: 256 (dimensão interna da rede feed-forward)
- **N_LAYERS**: 6 (número de camadas do Encoder)
- **Frase de entrada**: `"qual o nome da sua saudade"` (e vocabulário correspondente)

Para usar outra frase, altere o dicionário em `criar_vocabulario()` e a variável `frase` em `main()`.
