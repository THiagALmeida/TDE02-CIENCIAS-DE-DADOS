"""Etapa 3: fine-tuning do BERTimbau (Transformer pré-treinado em português).

Hiperparâmetros: lr 2e-5, lote 16, 3 épocas, max_length 128 (cobre 99,8% dos
tweets do treino, ver exploracao.json), fp16 na GPU. A melhor época é escolhida
pelo F1 macro da validação; o teste é avaliado uma única vez no fim.
"""
import comum  # noqa: F401  (define HF_HOME antes do transformers)
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

from comum import MODELO, RAIZ, RESULTADOS, SEMENTE, carregar_divisoes, salvar_json

BASE = "neuralmind/bert-base-portuguese-cased"
set_seed(SEMENTE)
div = carregar_divisoes()
tok = AutoTokenizer.from_pretrained(BASE)


class Tweets(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame):
        self.enc = tok(list(df["text"]), truncation=True, max_length=128)
        self.y = df["toxic"].tolist()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.y[i]
        return item


def metricas(ev):
    pred = np.argmax(ev.predictions, axis=-1)
    return {"f1_macro": f1_score(ev.label_ids, pred, average="macro"),
            "acuracia": float((pred == ev.label_ids).mean())}


modelo = AutoModelForSequenceClassification.from_pretrained(
    BASE, num_labels=2, id2label={0: "nao_toxico", 1: "toxico"},
    label2id={"nao_toxico": 0, "toxico": 1})

args = TrainingArguments(
    output_dir=str(RAIZ / "saida_treino"),
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,
    num_train_epochs=3,
    weight_decay=0.01,
    warmup_steps=0.1,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=1,
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    fp16=torch.cuda.is_available(),
    logging_steps=50,
    dataloader_num_workers=0,
    report_to="none",
    seed=SEMENTE,
)
trainer = Trainer(model=modelo, args=args, train_dataset=Tweets(div["treino"]),
                  eval_dataset=Tweets(div["validacao"]), processing_class=tok,
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=metricas)
trainer.train()
trainer.save_model(str(MODELO))

saida = trainer.predict(Tweets(div["teste"]))
prob = torch.softmax(torch.tensor(saida.predictions, dtype=torch.float32), dim=-1)[:, 1].numpy()
te = div["teste"]
pd.DataFrame({"text": te["text"], "y": te["toxic"], "prob": prob, "pred": (prob >= 0.5).astype(int)}) \
    .to_csv(RESULTADOS / "pred_bertimbau.csv", index=False)
salvar_json({"base": BASE, "historico": trainer.state.log_history,
             "melhor_checkpoint": trainer.state.best_model_checkpoint,
             "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
            "bertimbau.json")
print("F1 macro teste =", round(f1_score(te["toxic"], (prob >= 0.5).astype(int), average="macro"), 4))
