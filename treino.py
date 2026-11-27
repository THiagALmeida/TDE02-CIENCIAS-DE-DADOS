"""Uma função de fine-tuning usada por todos os experimentos.

Cada experimento salva em resultados/exp/<nome>.json o histórico e os logits de
validação e de teste. A escolha entre experimentos usa só a validação.
"""
import comum  # noqa: F401  (define HF_HOME antes do transformers)
import gc
import json
import shutil
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

from comum import RAIZ, RESULTADOS, carregar_divisoes

BASE = "neuralmind/bert-base-portuguese-cased"
LARGE = "neuralmind/bert-large-portuguese-cased"
EXP = RESULTADOS / "exp"
EXP.mkdir(exist_ok=True)


class Tweets(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, tok):
        self.enc = tok(list(df["text"]), truncation=True, max_length=128)
        self.y = df["toxic"].tolist()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.y[i]
        return item


def _metricas(ev):
    pred = np.argmax(ev.predictions, axis=-1)
    return {"f1_macro": f1_score(ev.label_ids, pred, average="macro")}


def treinar(nome: str, modelo_base: str = BASE, lr: float = 2e-5, epocas: int = 3,
            semente: int = 42, fracao: float = 1.0, lote: int = 16, salvar_em=None) -> dict:
    """Treina, escolhe a melhor época pela validação e devolve os logits."""
    arquivo = EXP / f"{nome}.json"
    if arquivo.exists():
        return json.loads(arquivo.read_text(encoding="utf-8"))
    set_seed(semente)
    div = carregar_divisoes()
    treino = div["treino"]
    if fracao < 1:  # amostra estratificada para a curva de aprendizado
        treino = treino.groupby("toxic", group_keys=False).sample(frac=fracao, random_state=semente)
    tok = AutoTokenizer.from_pretrained(modelo_base)
    ds_treino, ds_val = Tweets(treino, tok), Tweets(div["validacao"], tok)  # antes do modelo: pico de RAM menor
    modelo = AutoModelForSequenceClassification.from_pretrained(modelo_base, num_labels=2)
    saida = RAIZ / "saida_treino" / nome
    args = TrainingArguments(
        output_dir=str(saida), learning_rate=lr, per_device_train_batch_size=lote,
        per_device_eval_batch_size=64, num_train_epochs=epocas, weight_decay=0.01,
        warmup_steps=0.1, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="f1_macro",
        fp16=torch.cuda.is_available(), logging_steps=50, dataloader_num_workers=0,
        report_to="none", seed=semente, disable_tqdm=True,
    )
    trainer = Trainer(model=modelo, args=args, train_dataset=ds_treino,
                      eval_dataset=ds_val, processing_class=tok,
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=_metricas)
    t0 = time.time()
    trainer.train()
    dur = time.time() - t0
    val = trainer.predict(ds_val).predictions
    te = trainer.predict(Tweets(div["teste"], tok)).predictions
    if salvar_em is not None:
        trainer.save_model(str(salvar_em))
    res = {
        "nome": nome, "modelo": modelo_base, "lr": lr, "epocas": epocas, "semente": semente,
        "fracao": fracao, "n_treino": len(treino), "segundos": dur,
        "f1_val": f1_score(div["validacao"]["toxic"], val.argmax(1), average="macro"),
        "historico": trainer.state.log_history,
        "logits_val": np.asarray(val, dtype=float).round(5).tolist(),
        "logits_teste": np.asarray(te, dtype=float).round(5).tolist(),
    }
    arquivo.write_text(json.dumps(res), encoding="utf-8")
    del trainer, modelo
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(saida, ignore_errors=True)
    print(f"[{nome}] F1 val = {res['f1_val']:.4f} em {dur:.0f} s", flush=True)
    return res
