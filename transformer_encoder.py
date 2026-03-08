"""
Construindo o Transformer Encoder "From Scratch"
Tópicos em Inteligência Artificial - 2026.1
Implementação usando apenas Python 3.x, numpy e pandas.
"""

import numpy as np
import pandas as pd


# ============== PARÂMETROS DO MODELO ==============
D_MODEL = 64      # Dimensão do modelo (512 no artigo; 64 para CPU)
D_K = 64          # Dimensão das chaves/queries (geralmente d_model)
D_FF = 256        # Dimensão interna da FFN (4 * d_model no artigo)
N_LAYERS = 6      # Número de camadas do Encoder
EPSILON = 1e-6    # Para estabilidade numérica no LayerNorm


def _tabela_texto(titulo: str, colunas: list, linhas: list):
    """Imprime uma tabela formatada com bordas no terminal."""
    if not linhas:
        return
    n = len(colunas)
    larguras = [
        max(len(str(colunas[i])), max(len(str(linhas[j][i])) for j in range(len(linhas))) + 0)
        for i in range(n)
    ]
    larguras = [max(larguras[i], len(str(colunas[i])), 2) for i in range(n)]
    sep = "+" + "+".join("-" * (w + 2) for w in larguras) + "+"

    def linha_cells(cells):
        parts = []
        for i, c in enumerate(cells):
            s = str(c)[: larguras[i]].ljust(larguras[i])
            parts.append(" " + s + " ")
        return "|" + "|".join(parts) + "|"

    print(f"\n  {titulo}")
    print("  " + sep)
    print("  " + linha_cells(colunas))
    print("  " + sep)
    for row in linhas:
        print("  " + linha_cells(row))
    print("  " + sep)


# ============== PASSO 1: PREPARAÇÃO DOS DADOS ==============

def criar_vocabulario():
    """Cria um DataFrame simulando o vocabulário (palavra -> ID)."""
    vocab_dict = {"qual": 0, "o": 1, "nome": 2, "da": 3, "sua": 4, "saudade": 5}
    vocab_df = pd.DataFrame(list(vocab_dict.items()), columns=["palavra", "id"])
    return vocab_df, vocab_dict


def frase_para_ids(frase: str, vocab: dict) -> list:
    """Converte uma frase em lista de IDs."""
    palavras = frase.lower().strip().split()
    return [vocab.get(p, -1) for p in palavras if p in vocab]


def criar_tabela_embeddings(vocab_size: int, d_model: int, seed: int = 42):
    """Inicializa a tabela de embeddings com vetores aleatórios."""
    np.random.seed(seed)
    return np.random.randn(vocab_size, d_model).astype(np.float64)


def obter_entrada_X(frase: str, vocab: dict, embeddings: np.ndarray, batch_size: int = 1):
    """
    Retorna o tensor de entrada X com formato (Batch_size, Sequence_Length, d_model).
    """
    ids = frase_para_ids(frase, vocab)
    if not ids:
        raise ValueError("Frase vazia ou sem palavras no vocabulário.")
    # Embedding lookup: cada ID vira um vetor de dimensão d_model
    seq = embeddings[np.array(ids)]  # (seq_len, d_model)
    # Adicionar dimensão de batch
    X = np.tile(seq[np.newaxis, ...], (batch_size, 1, 1))  # (batch, seq_len, d_model)
    return X


# ============== PASSO 2: MOTOR MATEMÁTICO ==============

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax estável (subtrai o máximo para evitar overflow)."""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def scaled_dot_product_attention(X: np.ndarray, Wq: np.ndarray, Wk: np.ndarray, Wv: np.ndarray, d_k: int) -> np.ndarray:
    """
    Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V
    X: (batch, seq_len, d_model)
    Wq, Wk, Wv: (d_model, d_k) - podemos usar d_k = d_model
    """
    Q = X @ Wq   # (batch, seq_len, d_k)
    K = X @ Wk   # (batch, seq_len, d_k)
    V = X @ Wv   # (batch, seq_len, d_k)
    # Q (batch, seq_len, d_k), K^T (batch, d_k, seq_len) -> scores (batch, seq_len, seq_len)
    scores = np.matmul(Q, K.transpose(0, 2, 1)) / np.sqrt(d_k)
    attn_weights = softmax(scores, axis=-1)
    out = attn_weights @ V  # (batch, seq_len, d_k)
    return out


def layer_norm(X: np.ndarray, epsilon: float = EPSILON) -> np.ndarray:
    """LayerNorm na última dimensão (features)."""
    mean = np.mean(X, axis=-1, keepdims=True)
    var = np.var(X, axis=-1, keepdims=True)
    return (X - mean) / np.sqrt(var + epsilon)


def feed_forward(X: np.ndarray, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """FFN(x) = max(0, x W1 + b1) W2 + b2"""
    linear1 = X @ W1 + b1   # (batch, seq_len, d_ff)
    relu = np.maximum(0, linear1)
    return relu @ W2 + b2   # (batch, seq_len, d_model)


# ============== UMA CAMADA DO ENCODER ==============

def encoder_layer_forward(
    X: np.ndarray,
    Wq: np.ndarray, Wk: np.ndarray, Wv: np.ndarray,
    W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray,
    d_k: int,
) -> np.ndarray:
    """
    Uma camada: X_att = SelfAttention(X); X_norm1 = LayerNorm(X + X_att);
               X_ffn = FFN(X_norm1); X_out = LayerNorm(X_norm1 + X_ffn).
    """
    X_att = scaled_dot_product_attention(X, Wq, Wk, Wv, d_k)
    X_res1 = X + X_att
    X_norm1 = layer_norm(X_res1)

    X_ffn = feed_forward(X_norm1, W1, b1, W2, b2)
    X_res2 = X_norm1 + X_ffn
    X_out = layer_norm(X_res2)
    return X_out


# ============== PASSO 3: EMPILHANDO AS 6 CAMADAS ==============

def inicializar_pesos_uma_camada(d_model: int, d_k: int, d_ff: int, seed: int):
    """Inicializa pesos para uma camada do encoder."""
    rng = np.random.default_rng(seed)
    Wq = rng.standard_normal((d_model, d_k)).astype(np.float64) * 0.1
    Wk = rng.standard_normal((d_model, d_k)).astype(np.float64) * 0.1
    Wv = rng.standard_normal((d_model, d_k)).astype(np.float64) * 0.1
    W1 = rng.standard_normal((d_model, d_ff)).astype(np.float64) * 0.1
    b1 = np.zeros((d_ff,), dtype=np.float64)
    W2 = rng.standard_normal((d_ff, d_model)).astype(np.float64) * 0.1
    b2 = np.zeros((d_model,), dtype=np.float64)
    return Wq, Wk, Wv, W1, b1, W2, b2


def encoder_forward(X: np.ndarray, pesos_camadas: list, d_k: int) -> np.ndarray:
    """Passa X por N=6 camadas idênticas do Encoder. Saída = representação Z."""
    for Wq, Wk, Wv, W1, b1, W2, b2 in pesos_camadas:
        X = encoder_layer_forward(X, Wq, Wk, Wv, W1, b1, W2, b2, d_k)
    return X


# ============== PIPELINE COMPLETO ==============

def main():
    print("=" * 60)
    print("  Transformer Encoder - From Scratch")
    print("=" * 60)

    # --- Passo 1: Dados ---
    vocab_df, vocab = criar_vocabulario()
    _tabela_texto(
        "[1] Vocabulario (palavra -> ID)",
        list(vocab_df.columns),
        [list(row) for _, row in vocab_df.iterrows()],
    )

    frase = "qual o nome da sua saudade"
    ids = frase_para_ids(frase, vocab)
    palavras = frase.lower().strip().split()
    _tabela_texto(
        "[2] Frase -> IDs",
        ["Posicao", "Palavra", "ID"],
        [[i + 1, p, ids[i]] for i, p in enumerate(palavras)],
    )

    vocab_size = len(vocab)
    embeddings = criar_tabela_embeddings(vocab_size, D_MODEL)
    # Tabela de embeddings (amostra: primeiras 6 dimensões)
    emb_amostra = np.round(embeddings[:, :6], 4)
    _tabela_texto(
        "[3] Tabela de embeddings (amostra: dims 0-5) | shape " + str(embeddings.shape),
        ["ID", "dim_0", "dim_1", "dim_2", "dim_3", "dim_4", "dim_5"],
        [[i] + list(emb_amostra[i]) for i in range(vocab_size)],
    )

    X = obter_entrada_X(frase, vocab, embeddings)
    batch, seq_len, d_model = X.shape
    _tabela_texto(
        "[4] Tensor de entrada X",
        ["Descricao", "Valor"],
        [
            ["Shape", str(X.shape)],
            ["Batch size", str(batch)],
            ["Comprimento da sequencia", str(seq_len)],
            ["d_model", str(d_model)],
        ],
    )

    # --- Passo 2 e 3: Pesos e Encoder ---
    pesos_camadas = [
        inicializar_pesos_uma_camada(D_MODEL, D_K, D_FF, seed=i)
        for i in range(N_LAYERS)
    ]

    Z = encoder_forward(X, pesos_camadas, D_K)

    # --- Validação de sanidade ---
    print("\n" + "=" * 60)
    print("  Validacao de sanidade")
    print("=" * 60)
    assert Z.shape == X.shape, f"Esperado {X.shape}, obtido {Z.shape}"
    _tabela_texto(
        "Dimensoes da entrada e saida",
        ["Estagio", "Shape", "Status"],
        [
            ["Entrada (Camada 1)", str(X.shape), "OK"],
            ["Saida Z (Camada 6)", str(Z.shape), "OK"],
        ],
    )
    print("\n  Dimensoes preservadas: (Batch, Tokens, d_model) mantido.")

    # Representação Z: um token por linha, primeiras 8 dimensões
    z_amostra = np.round(Z[0, :, :8], 4)
    _tabela_texto(
        "Representacao final Z (primeiros 8 dims por token)",
        ["Token"] + [f"dim_{i}" for i in range(8)],
        [[i] + list(z_amostra[i]) for i in range(seq_len)],
    )
    print("\n  Fim do pipeline.")


if __name__ == "__main__":
    main()
