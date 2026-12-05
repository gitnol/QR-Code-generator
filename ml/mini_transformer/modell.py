"""
Schritt 2: Tokenizer und Mini-Transformer.

Absichtlich klein und ausführlich kommentiert. Die Attention ist von Hand
geschrieben (statt torch.nn.MultiheadAttention), damit man jede Rechnung sieht.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from daten import MAX_VERSION, MAX_ZEICHEN, ZEICHENSATZ, MODUS_NAMEN


# ---------------------------------------------------------------------------
# Tokenizer: Text -> Liste von Zahlen (Token-IDs)
# ---------------------------------------------------------------------------
class ZeichenTokenizer:
    """Jedes Zeichen bekommt eine feste Nummer. Dazu drei Sonder-Tokens:
    <PAD> füllt kurze Texte auf gleiche Länge auf,
    <UNK> steht für unbekannte Zeichen,
    <CLS> steht vorne und sammelt die "Zusammenfassung" des ganzen Textes."""

    PAD, UNK, CLS = 0, 1, 2

    def __init__(self) -> None:
        self.zeichen_zu_id = {z: i + 3 for i, z in enumerate(ZEICHENSATZ)}
        self.vokabular_groesse = len(ZEICHENSATZ) + 3
        self.max_laenge = MAX_ZEICHEN + 1  # +1 für <CLS>

    def kodiere(self, text: str) -> list[int]:
        ids = [self.CLS] + [self.zeichen_zu_id.get(z, self.UNK) for z in text[:MAX_ZEICHEN]]
        return ids + [self.PAD] * (self.max_laenge - len(ids))

    def kodiere_stapel(self, texte: list[str]) -> torch.Tensor:
        return torch.tensor([self.kodiere(t) for t in texte], dtype=torch.long)


# ---------------------------------------------------------------------------
# Self-Attention: jedes Token schaut sich alle anderen Tokens an
# ---------------------------------------------------------------------------
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_koepfe: int) -> None:
        super().__init__()
        assert d_model % n_koepfe == 0
        self.n_koepfe = n_koepfe
        self.d_kopf = d_model // n_koepfe
        # Aus jedem Token-Vektor werden drei Vektoren: Query, Key, Value
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.ausgang = nn.Linear(d_model, d_model)
        self.letzte_gewichte: torch.Tensor | None = None  # zum Anschauen nach dem Training

    def forward(self, x: torch.Tensor, pad_maske: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape                                   # Batch, Tokens, Dimension
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # In Köpfe aufteilen: (B, Köpfe, T, d_kopf)
        q, k, v = (t.view(B, T, self.n_koepfe, self.d_kopf).transpose(1, 2) for t in (q, k, v))

        # 1) Wie gut passt jede Frage (Query) zu jedem Schlüssel (Key)?
        punkte = q @ k.transpose(-2, -1) / math.sqrt(self.d_kopf)   # (B, Köpfe, T, T)
        # 2) Auf <PAD>-Tokens darf niemand schauen
        punkte = punkte.masked_fill(pad_maske[:, None, None, :], float("-inf"))
        # 3) Softmax macht daraus Gewichte, die sich pro Zeile zu 1 addieren
        gewichte = F.softmax(punkte, dim=-1)
        self.letzte_gewichte = gewichte.detach()
        # 4) Gewichteter Mittelwert der Values
        aus = gewichte @ v                                   # (B, Köpfe, T, d_kopf)
        aus = aus.transpose(1, 2).reshape(B, T, D)           # Köpfe wieder zusammenkleben
        return self.ausgang(aus)


class TransformerBlock(nn.Module):
    """Attention + kleines Feed-Forward-Netz, jeweils mit Residual und LayerNorm."""

    def __init__(self, d_model: int, n_koepfe: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = MultiHeadSelfAttention(d_model, n_koepfe)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x: torch.Tensor, pad_maske: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x), pad_maske)   # "x +" ist die Residual-Verbindung
        x = x + self.ffn(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Das ganze Modell
# ---------------------------------------------------------------------------
class MiniQrTransformer(nn.Module):
    def __init__(self, vokabular_groesse: int, max_laenge: int,
                 d_model: int = 64, n_koepfe: int = 4, n_bloecke: int = 3) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vokabular_groesse, d_model)   # WAS steht da?
        self.positions_embedding = nn.Embedding(max_laenge, d_model)      # WO steht es?
        self.bloecke = nn.ModuleList(TransformerBlock(d_model, n_koepfe) for _ in range(n_bloecke))
        self.norm = nn.LayerNorm(d_model)
        # Zwei "Köpfe" für zwei Fragen, beide lesen den Vektor des <CLS>-Tokens
        self.modus_kopf = nn.Linear(d_model, len(MODUS_NAMEN))
        self.version_kopf = nn.Linear(d_model, MAX_VERSION)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pad_maske = ids == ZeichenTokenizer.PAD
        positionen = torch.arange(ids.shape[1], device=ids.device)
        x = self.token_embedding(ids) + self.positions_embedding(positionen)
        for block in self.bloecke:
            x = block(x, pad_maske)
        cls = self.norm(x[:, 0])          # nur der Vektor an Position 0 (<CLS>)
        return self.modus_kopf(cls), self.version_kopf(cls)
