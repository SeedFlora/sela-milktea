"""Optional offline H or J refit. Build a separate local Gradio folder without uploading."""
import argparse
import hashlib
import os
from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "huggingface"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Original annotated CSV")
    parser.add_argument("--variant", choices=("H","J"), default="J")
    parser.add_argument("--fp16-storage", action="store_true", help="Store the encoder at half precision after training")
    parser.add_argument("--out", type=Path,
                        help="New local package directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    variant=args.variant
    dest = (args.out or ROOT / "private" / ("space_"+variant.lower())).resolve()
    if dest.exists():
        parser.error("Choose a new --out directory to preserve existing checkpoints.")
    if not args.csv.is_file():
        parser.error("CSV file not found.")
    for name in ("app.py", "requirements.txt", "README.md"):
        if not (TEMPLATE / name).is_file():
            parser.error(f"Missing Gradio template file: {name}")

    # Only the pinned, already cached base encoder is used. Keep model loading
    # and training imports out of the CLI help path.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    dest.parent.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch
    from safetensors.torch import save_file
    from dataset import ASPECTS, prepare
    from extend import Extended, extract, prototypes
    from net import DEVICE, REV, finetune, load

    torch.set_num_threads(4)
    frame, _ = prepare(args.csv)
    texts = frame.teks_ulasan_asli.to_numpy()
    targets = frame[ASPECTS].to_numpy()
    if not all((targets == c).any() for c in range(1, 5)):
        parser.error("Each polarity must have at least one observed example.")
    pair = load(11)
    tokenizer, encoder = pair
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    head = Extended(encoder.config.hidden_size, con=True, asl=False).to(DEVICE)
    checkpoint_bytes = sum(t.numel() * (2 if args.fp16_storage and m is encoder and t.is_floating_point()
                           else t.element_size()) for m in (encoder, head)
                           for t in m.state_dict().values())
    if shutil.disk_usage(dest.parent).free < checkpoint_bytes + 64 * 2**20:
        parser.error("Not enough disk space for the new encoder, head and tokenizer.")

    # The full-data refit is for inference only. It writes no fold predictions.
    print(f"{variant} refit on {DEVICE}, seed {args.seed}, {len(texts)} reviews, "
          f"{int((targets >= 0).sum())} observed cells", flush=True)
    if variant=="J":
        from augment import augment
        texts,targets=augment(texts,targets,args.seed)
        print("Training-only variations",len(texts)-len(frame),flush=True)
    head = finetune(11, pair, texts, targets, model=head)
    if variant=="H":
        _, _, x = extract(pair, head, texts)
        centers = prototypes(x, targets).contiguous()
        if centers.shape != (6, 4, 192) or not torch.isfinite(centers).all():
            raise ValueError("Invalid H prototype centers.")
    if shutil.disk_usage(dest.parent).free < checkpoint_bytes + 64 * 2**20:
        parser.error("Insufficient free space after training.")
    if args.fp16_storage:
        checks=[a+b for a in ("Bobanya enak. ", "Tehnya pahit. ", "Biasa saja. ", "Parkir luas. ","Sedotannya bocor. ")
                for b in ("Mahal banget.", "Pelayanannya cepat.", "Tapi terlalu manis.", "Antre lama.", "Murah.", "")]
        def decide():
            a,z,x=extract(pair,head,checks)
            corr=.35*torch.einsum("nad,acd->nac",x,centers)/.12 if variant=="H" else 0
            return (a>=0).long()*(1+(z-head.offset.detach().cpu()+corr).argmax(-1))
        before=decide()
        encoder.half().float()
        after=decide()
        print("FP16 storage parity on synthetic inputs",int((before==after).sum()),"of",before.numel(),flush=True)
        encoder.half()

    # Save a single copy of the fitted encoder directly in the new package.
    # Writing the entry point last keeps incomplete packages from launching.
    dest.mkdir()
    checkpoint = dest / "checkpoint"
    checkpoint.mkdir()
    encoder.save_pretrained(checkpoint / "encoder", safe_serialization=True)
    tokenizer.save_pretrained(checkpoint / "encoder")
    if not (checkpoint / "encoder" / "model.safetensors").is_file():
        raise RuntimeError("A single model.safetensors encoder is required.")
    head_path = checkpoint / "head.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()},
              str(head_path),metadata={"variant":variant,"seed":str(args.seed),"revision":REV[9]})
    if variant=="H":
        save_file({"centers": centers}, str(checkpoint / "prototypes.safetensors"),
                  metadata={"variant": "H", "seed": str(args.seed), "revision": REV[9],
                            "head_sha256": hashlib.sha256(head_path.read_bytes()).hexdigest()})
    card = (TEMPLATE / "README.md").read_text(encoding="utf-8")
    (dest / "README.md").write_text(card.replace("Sela AspectGate C", "Sela AspectGate "+variant),
                                    encoding="utf-8")
    shutil.copyfile(TEMPLATE / "requirements.txt", dest / "requirements.txt")
    shutil.copyfile(TEMPLATE / "app.py", dest / "app.py")
    print(f"Local {variant} package saved in {dest}")


if __name__ == "__main__":
    main()
