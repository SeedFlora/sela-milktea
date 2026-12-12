"""Six conditioned aspect queries and a factorized polarity head for one review."""
import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import spaces
import math
import hashlib
from pathlib import Path
import gradio as gr
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

ASPECTS = ("rasa_produk", "harga_nilai", "pelayanan", "tempat_suasana",
           "akses_fasilitas", "kemasan_pengiriman")
LABELS = ("TIDAK_DISEBUT", "POSITIF", "NEGATIF", "NETRAL", "CAMPURAN")
PHRASES = ("rasa kualitas produk", "harga nilai promo", "pelayanan pesanan antrean",
           "tempat suasana", "akses fasilitas parkir", "kemasan pengiriman")
ROOT = Path(__file__).resolve().parent
BASE = ROOT / "checkpoint" if (ROOT / "checkpoint/head.safetensors").is_file() else ROOT
PROTOTYPES = BASE / "prototypes.safetensors"
with safe_open(str(BASE / "head.safetensors"),framework="pt",device="cpu") as f:
    VARIANT = (f.metadata() or {}).get("variant","H" if PROTOTYPES.is_file() else "C")
if VARIANT not in ("C","H","J") or (VARIANT=="H")!=PROTOTYPES.is_file():
    raise ValueError("Incompatible checkpoint.")
MODEL = f"M11 IndoBERT P2 + AspectGate ({VARIANT})"
ENC = next(folder for folder in (BASE / "encoder", ROOT / "checkpoint/encoder", ROOT / "encoder", BASE, ROOT)
           if (folder / "model.safetensors").is_file())


def read_centers(path, head_path):
    with safe_open(str(path), framework="pt", device="cpu") as data:
        digest = (data.metadata() or {}).get("head_sha256")
        if digest and digest != hashlib.sha256(head_path.read_bytes()).hexdigest():
            raise ValueError("Prototype centers and classifier belong to different checkpoints.")
        centers = data.get_tensor("centers").float()
    if centers.shape != (6, 4, 192) or not torch.isfinite(centers).all():
        raise ValueError("Invalid H prototype centers.")
    return centers


class AspectGate(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        nn = torch.nn
        self.proj = nn.Sequential(nn.Linear(dim, 192), nn.GELU(), nn.LayerNorm(192))
        self.q = nn.Parameter(torch.zeros(6, 192))
        self.gate = nn.Linear(576, 192)
        self.norm = nn.LayerNorm(192)
        self.present = nn.Linear(192, 1)
        self.polarity = nn.Linear(192, 4)
        self.bias = nn.Parameter(torch.zeros(6, 5))
        self.anchor = nn.Linear(dim, 192)
        self.register_buffer("offset", torch.zeros(4))
        self.register_buffer("pos_weight", torch.ones(6))
        self.register_buffer("pol_weight", torch.ones(4))
        self.register_buffer("centers", None, persistent=False)

    def forward(self, h, groups):
        values = self.proj(h)
        weights = (groups[:, None, :] == torch.arange(1, 7, device=h.device)[None, :, None]).float()
        anchors = (weights / weights.sum(-1, keepdim=True).clamp(min=1)) @ h
        queries = self.q.unsqueeze(0) + self.anchor(anchors)
        mask = groups == 0
        score = (queries @ values.transpose(1, 2)) / math.sqrt(192)
        attention = score.masked_fill(~mask[:, None, :], -float("inf")).softmax(-1)
        local = attention @ values
        m = mask.unsqueeze(-1).float()
        pooled = ((values * m).sum(1) / m.sum(1)).unsqueeze(1).expand_as(local)
        gate = self.gate(torch.cat([local, pooled, queries], -1)).sigmoid()
        fused = self.norm(gate * local + (1 - gate) * pooled + queries)
        present = self.present(fused).squeeze(-1) + self.bias[:, 0]
        polar = self.polarity(fused) + self.bias[:, 1:] - self.offset
        if self.centers is not None:
            x = torch.nn.functional.normalize(fused, dim=-1)
            cosine = torch.einsum("nad,acd->nac", x, self.centers)
            polar = polar + .35 * cosine / .12
        return (present >= 0).long() * (1 + polar.argmax(-1))


tokenizer = AutoTokenizer.from_pretrained(ENC, local_files_only=True)
encoder = AutoModel.from_pretrained(ENC, local_files_only=True, dtype=torch.float32).eval().to("cuda")
head = AspectGate(encoder.config.hidden_size)
head.load_state_dict(load_file(BASE / "head.safetensors", device="cpu"), strict=True)
if VARIANT == "H":
    head.centers = read_centers(PROTOTYPES, BASE / "head.safetensors")
head.eval().to("cuda")
suffix, group_ids = [], []
for i, phrase in enumerate(PHRASES, 1):
    ids = tokenizer.encode(phrase, add_special_tokens=False)
    suffix.extend(ids + [tokenizer.sep_token_id])
    group_ids.extend([i] * len(ids) + [-1])


@spaces.GPU(duration=10)
def predict(text: str) -> dict:
    """Klasifikasikan sentimen enam aspek dari satu ulasan teh susu."""
    if not isinstance(text, str) or not text.strip() or len(text) > 3000:
        raise gr.Error("Masukkan satu ulasan sepanjang 1 hingga 3.000 karakter.")
    with torch.inference_mode():
        source = tokenizer.encode(text.strip(), truncation=True, max_length=128)
        ids = torch.tensor([source + suffix], device="cuda")
        token_types = torch.tensor([[0] * len(source) + [1] * len(suffix)], device="cuda")
        groups = torch.tensor([[0] * len(source) + group_ids], device="cuda")
        states = encoder(input_ids=ids, attention_mask=torch.ones_like(ids),
                         token_type_ids=token_types).last_hidden_state
        codes = head(states, groups)[0].tolist()
    return {"model": MODEL, "predictions": {k: LABELS[v] for k, v in zip(ASPECTS, codes)}}


with gr.Blocks(analytics_enabled=False) as demo:
    gr.Markdown(f"# Sela AspectGate {VARIANT}\nAnalisis enam aspek ulasan teh susu. Hindari informasi pribadi.")
    text = gr.Textbox(label="Ulasan pelanggan", lines=4, placeholder="Teh susunya enak, tapi antreannya lama.")
    button = gr.Button("Analisis ulasan", variant="primary")
    result = gr.JSON(label="Hasil prediksi")
    button.click(predict, inputs=text, outputs=result, api_name="predict")

if __name__ == "__main__":
    demo.queue(max_size=20).launch(show_error=False, quiet=True, run_history=False, enable_monitoring=False)
